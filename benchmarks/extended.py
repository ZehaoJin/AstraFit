"""Run python -m benchmarks.extended [--full] [--output extended.json] from the source tree."""

import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import scipy
import torch

import astrafit as af
from benchmarks.simulate import attempt, linear, summarize


TAIL = (0.08, 6.0)
TRUTH = {"a": 0.4, "b": 1.2, "intrinsic_scatter": 0.2}
LEVEL = 0.90
FUTURE = 50


def contaminated(seed, n):
    frame = linear(seed, n=n).data
    rng = np.random.default_rng([seed, 1234])
    p, ratio = TAIL
    tail = rng.random(n) < p
    frame["y"] += tail * rng.normal(0, 0.2 * np.sqrt(ratio**2 - 1), n)
    return frame


def scenarios(seed):
    future = seed + 10000
    dirty = contaminated(seed, 80)
    dirty_test = contaminated(future, 200)
    yield "contaminated_gaussian", dirty, dirty_test, {}
    yield "contaminated_robust", dirty, dirty_test, dict(robust=TAIL)

    observed = linear(seed).data
    test = linear(future, n=200).data
    labels = np.where(observed.y < -0.7, "upper", np.where(observed.y > 1.5, "lower", "detected"))
    clipped = observed.assign(y=observed.y.clip(-0.7, 1.5))
    yield "uncensored", observed, test, {}
    yield "clipped_naive", clipped, test, {}
    yield "censored", clipped, test, dict(censoring=labels)

    mix = af.GaussianMixture(["x"], [0.5, 0.5], [[-0.98], [0.98]], [[[0.04]], [[0.04]]])
    frame = linear(seed, kind="bimodal").data
    test = linear(future, n=200, kind="bimodal").data
    yield "bimodal_gaussian", frame, test, {}
    yield "bimodal_known", frame, test, dict(population=mix)


def fit(frame, options):
    result = af.fit("a+b*x", frame, statistics=False, **options)
    if not result.converged:
        raise RuntimeError(result.diagnostics["message"])
    return result


def recovery(frame, test, options):
    result = fit(frame, options)
    forecast = result.predict(test)
    if not np.isfinite(forecast.nll).all():
        raise ValueError("Nonfinite test score")
    row = dict(nll=float(forecast.nll.mean()), boundary=result.diagnostics["boundary"])
    for name, truth in TRUTH.items():
        key = "s" if name == "intrinsic_scatter" else name
        row[key] = result.intrinsic_scatter if key == "s" else result.coefficients[key]
        row[key + "_error"] = row[key] - truth
        se = result.standard_errors[name]
        if np.isfinite(se):
            row[key + "_cover"] = abs(row[key + "_error"]) <= 1.96 * se
    return row


def intervals(seed, draw_options, resamples, scatter_prior=None):
    result = fit(linear(seed).data, dict(scatter_prior=scatter_prior))
    future = linear(20000 + seed, n=FUTURE).data
    if resamples:
        draws = result.bootstrap(resamples, seed=30000 + seed)
        info = draws.diagnostics
        row = dict(
            passed=not info["warnings"],
            failures=len(info["failures"]),
            boundaries=len(info["boundaries"]),
        )
    else:
        draws = result.sample_posterior(seed=40000 + seed, **draw_options)
        info = draws.diagnostics
        worst = max(info["rhat"].values())
        row = dict(
            passed=info["converged"],
            max_rhat=worst if np.isfinite(worst) else None,
            min_bulk=min(info["ess_bulk"].values()),
            min_tail=min(info["ess_tail"].values()),
            acceptance=[min(info["acceptance"]), max(info["acceptance"])],
        )
    bounds = draws.intervals(level=LEVEL)
    row["covered"] = {
        name: bool(bounds.loc[name, "lower"] <= truth <= bounds.loc[name, "upper"])
        for name, truth in TRUTH.items()
    }
    pred = draws.predictive_interval(
        future.drop(columns="y"),
        level=LEVEL,
        kind="measured",
        seed=50000 + seed,
    )
    row["predictive_hits"] = int(future.y.between(pred.lower, pred.upper).sum())
    row["warnings"] = info["warnings"]
    return row


def interval_summary(records):
    def aggregate(rows):
        if not rows:
            return dict(datasets=0)
        fractions = np.array([r["predictive_hits"] / FUTURE for r in rows])
        return dict(
            datasets=len(rows),
            covered={k: sum(r["covered"][k] for r in rows) for k in TRUTH},
            predictive_hits=sum(r["predictive_hits"] for r in rows),
            predictive_total=len(rows) * FUTURE,
            predictive_mcse=(
                float(fractions.std(ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else None
            ),
        )

    completed = [v for v in records.values() if "failure" not in v]
    return dict(
        attempts=len(records),
        all_completed=aggregate(completed),
        passed=aggregate([row for row in completed if row["passed"]]),
        seeds=records,
    )


def run(full=False, *, progress=False, scatter_prior=None, sampler="blocked"):
    count = 20 if full else 2
    options = dict(chains=4, draws=3000 if full else 100, warmup=1000 if full else 50, sampler=sampler)
    resamples = 200 if full else 10
    recovery_rows, posterior, bootstrap = {}, {}, {}
    statuses = {"upper": 0, "lower": 0, "detected": 0}
    for seed in range(count):
        for name, frame, test, settings in scenarios(seed):
            if scatter_prior:
                settings = dict(settings, scatter_prior=scatter_prior)
            recovery_rows.setdefault(name, {})[seed] = attempt(recovery, frame, test, settings)
            if "censoring" in settings:
                for key in statuses:
                    statuses[key] += int((settings["censoring"] == key).sum())
        posterior[seed] = attempt(intervals, seed, options, 0, scatter_prior)
        bootstrap[seed] = attempt(intervals, seed, options, resamples, scatter_prior)
        if progress:
            print(f"Finished seed {seed} of 0–{count - 1}", file=sys.stderr, flush=True)
    scores = summarize(recovery_rows)
    for name, records in recovery_rows.items():
        losses = [r["nll"] for r in records.values() if "failure" not in r]
        scores[name]["test_nll"] = float(np.mean(losses)) if losses else None
    return dict(
        environment=dict(
            astrafit=af.__version__,
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            pandas=pd.__version__,
            torch=torch.__version__,
            threads=torch.get_num_threads(),
        ),
        settings=dict(
            **({"scatter_prior": scatter_prior} if scatter_prior else {}),
            full=full,
            level=LEVEL,
            future=FUTURE,
            posterior=options,
            bootstrap_resamples=resamples,
        ),
        statuses=statuses,
        recovery=scores,
        posterior=interval_summary(posterior),
        bootstrap=interval_summary(bootstrap),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--sampler", choices=("blocked", "mixed", "random_walk"), default="blocked")
    parser.add_argument("--require-diagnostics", action="store_true",
                        help="Fail when any posterior dataset has a diagnostic warning.")
    parser.add_argument("--scatter-prior", choices=("half_cauchy", "lognormal"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.full, progress=True, scatter_prior=args.scatter_prior, sampler=args.sampler)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")
    if any(summary["failures"] for summary in report["recovery"].values()) or any(
        report[k]["all_completed"]["datasets"] < report[k]["attempts"]
        for k in ("posterior", "bootstrap")
    ):
        raise SystemExit("Some trials failed. Inspect the report for affected seeds.")
    if args.require_diagnostics and report["posterior"]["passed"]["datasets"] < report["posterior"]["attempts"]:
        raise SystemExit("Posterior diagnostics failed. Inspect the report for affected seeds.")
