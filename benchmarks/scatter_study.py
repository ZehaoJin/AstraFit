"""Paired Monte Carlo errors and scale sensitivity for the intrinsic scatter study."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtri

from benchmarks import linear_reference as ref
from benchmarks.simulate import Case, attempt, summarize, trial


def compare(before, after, truth):
    """Reported Monte Carlo SEs use paired datasets, not independent binomials."""

    def change(x, y):
        d = np.asarray(y, float) - np.asarray(x, float)
        return dict(delta=float(d.mean()), mcse=float(d.std(ddof=1) / np.sqrt(len(d))))

    def stats(x):
        error = x.mode - truth
        radius = ndtri(0.975) * x.local_se
        return dict(
            bias=error,
            mse=error**2,
            local_coverage=abs(error) <= radius,
            local_length=2 * radius,
            median_mse=(x.median - truth) ** 2,
            posterior_coverage=(x.lower <= truth) & (truth <= x.upper),
            posterior_length=x.upper - x.lower,
        )

    base, candidate = stats(before), stats(after)
    return {k: change(base[k], candidate[k]) for k in base}


def paired(n, scatter, seeds):
    chosen = ("legacy", "half_cauchy_0.4", "half_cauchy_tau", "lognormal_0.4_wide")
    priors = {name: ref.candidates()[name] for name in chosen}
    values = ref.reference(*ref.simulate(seeds, scatter, n=n), priors)
    result = {}
    for name, x in values.items():
        radii = ndtri(0.975) * x.local_se
        result[name] = dict(
            map=ref.summary(x.mode, scatter, x.mode - radii, x.mode + radii),
            posterior=ref.summary(x.median, scatter, x.lower, x.upper),
            change_from_legacy=compare(values["legacy"], x, scatter),
        )
    return dict(n=n, scatter=scatter, seed_range=[seeds.start, seeds.stop - 1], estimates=result)


def predictor_noise(seeds):
    """Stress test automatic scaling to the response error with noisy predictors."""
    options = {
        "legacy": {},
        "half_cauchy_0.4": {"scatter_prior": "half_cauchy"},
        "half_cauchy_y_error": {"scatter_prior": "half_cauchy", "scatter_median": 0.01},
        "lognormal_0.4_wide": {"scatter_log_sd": 2.0},
    }
    records = {k: {} for k in options}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=40)
        y = 0.4 + 1.2 * x + rng.normal(0, 0.2, 40)
        data = dict(
            x=x + rng.normal(0, 0.3, 40), y=y + rng.normal(0, 0.01, 40), x_std=0.3, y_std=0.01
        )
        for name, opts in options.items():
            records[name][seed] = attempt(trial, Case(data, 0.2), **opts)
    return dict(seed_range=[seeds.start, seeds.stop - 1], results=summarize(records))


def run(full=False):
    sizes = [12, 40, 200] if full else [40]
    seeds = range(3000, 4000 if full else 3010)
    experiments = [paired(n, s, seeds) for n in sizes for s in (0.02, 0.1, 0.2)]
    return dict(
        full=full, exact=experiments, noisy=predictor_noise(range(5000, 5100 if full else 5002))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = run(args.full)
    text = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")
    if any(r["failures"] for r in results["noisy"]["results"].values()):
        raise SystemExit("Check numerical failures in noisy predictor results")
