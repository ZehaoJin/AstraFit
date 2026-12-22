"""Run from the source root with python -m benchmarks.simulate [--full]."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.stats import truncnorm
import torch

import astrafit as af
from astrafit.inference import ScatterInterpolationError


@dataclass
class Case:
    data: pd.DataFrame
    scatter: float
    equation: str = "a+b*x"
    x_unit: float = 1
    y_unit: float = 1


def linear(seed, *, n=80, scatter=0.2, kind="exact"):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    if kind == "bimodal":
        x = rng.choice([-1, 1], n) * 0.98 + 0.2 * x
    y = 0.4 + 1.2 * x + rng.normal(0, scatter, n)
    ey = rng.normal(size=n)
    frame = pd.DataFrame(dict(x=x, y=y + 0.1 * ey, y_std=0.1))
    if kind in ("normal", "bimodal", "correlated"):
        rho = 0.65 if kind == "correlated" else 0
        ex = rho * ey + np.sqrt(1 - rho**2) * rng.normal(size=n)
        frame["x"] = x + 0.35 * ex
        frame["x_std"] = 0.35
    elif kind == "mixed":
        for key, true in (("x", x), ("y", y)):
            # Sample true-minus-observed, drawing the side in proportion to width.
            lo = rng.choice([0, 0.05, 0.1], n)
            hi = np.where(lo == 0.05, 0.11, lo)
            left = rng.uniform(size=n) * (lo + hi) < lo
            frame[key] = true - np.where(left, -lo, hi) * abs(rng.normal(size=n))
            frame[key + "_std_minus"] = lo
            frame[key + "_std_plus"] = hi
    elif kind != "exact":
        raise ValueError(kind)
    return Case(frame, scatter)


def bounded(seed, n=64):
    rng = np.random.default_rng(seed)
    x = truncnorm.rvs(-2, 2, loc=0.5, scale=0.25, size=n, random_state=rng)
    y = 0.4 + 1.2 * x**2 + rng.normal(0, 0.12, n)
    frame = pd.DataFrame(
        dict(
            x=x + rng.normal(0, 0.09, n),
            y=y + rng.normal(0, 0.08, n),
            x_std=0.09,
            y_std=0.08,
        )
    )
    return Case(frame, 0.12, "a+b*x**2")


def experiments(seed, repeats):
    small = linear(seed, n=40, scatter=0.02)
    for label, options in (
        ("default", {}),
        ("median_0.1", dict(scatter_median=0.1)),
        ("median_0.02", dict(scatter_median=0.02)),
        ("ml", dict(estimator="ml")),
    ):
        yield "weak_" + label, small, options
    if seed >= repeats:
        return
    base = linear(seed)
    yield "exact", base, {}
    scaled = base.data * pd.Series(dict(x=10, y=100, y_std=100))
    yield "units", Case(scaled, base.scatter, x_unit=10, y_unit=100), dict(
        priors={"a": (0, 1000), "b": (0, 100)}, scatter_median=40
    )
    yield "small_n", linear(seed, n=12), {}
    yield "normal", linear(seed, kind="normal"), {}
    yield "bimodal", linear(seed, kind="bimodal"), {}
    correlated = linear(seed, kind="correlated")
    yield "correlated", correlated, dict(correlations={("x", "y"): 0.65})
    yield "rho_ignored", correlated, {}
    yield "mixed", linear(seed, kind="mixed"), dict(samples=256)
    case = bounded(seed)
    for count, scramble in ((64, 42), (512, 42), (512, 73), (2048, 42)):
        yield f"bounded_{count}_{scramble}", case, dict(
            constraints={"x": (0, 1)}, integration="quadrature", samples=count, seed=scramble
        )


def trial(case, **options):
    result = af.fit(case.equation, case.data, statistics=False, **options)
    if not result.converged:
        return {"failure": result.diagnostics["message"]}
    row = dict(nll=result.stats["nll"], boundary=result.diagnostics["boundary"])
    for key, truth, estimate, se, factor in (
        ("a", 0.4, result.coefficients["a"], result.parameter_errors["a"], case.y_unit),
        (
            "b",
            1.2,
            result.coefficients["b"],
            result.parameter_errors["b"],
            case.y_unit / case.x_unit,
        ),
        ("s", case.scatter, result.intrinsic_scatter, result.scatter_error, case.y_unit),
    ):
        row[key] = estimate / factor
        row[key + "_error"] = estimate / factor - truth
        if np.isfinite(se):
            row[key + "_cover"] = abs(estimate / factor - truth) <= 1.96 * se / factor
    return row


def selection(seed, curvature, **options):
    frame = linear(seed).data
    frame["y"] += curvature * frame.x**2
    lib = af.EquationLibrary({"line": "a+b*x", "curve": "a+b*x+c*x**2"})
    results = lib.fit(frame, strict=True, cv=3, **options)
    if results.cv_failures:
        return {"failure": str(results.cv_failures)}
    chosen = {}
    for metric in ("bic", "cv_nll"):
        table = results.rank(metric)
        if len(table) != 2:
            return {"failure": f"Incomplete ranking for {metric}"}
        chosen[metric] = table.id.iloc[0] == ("curve" if curvature else "line")
    return chosen


def attempt(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ScatterInterpolationError as exc:
        return {"failure": str(exc), "rejected": True}
    except (RuntimeError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return {"failure": f"{type(exc).__name__}: {exc}"}


def summarize(records):
    summary = {}
    for name, rows in records.items():
        rejected = {i: row["failure"] for i, row in rows.items() if row.get("rejected")}
        failures = {
            i: row["failure"] for i, row in rows.items() if "failure" in row and i not in rejected
        }
        valid = [row for row in rows.values() if "failure" not in row]
        item = summary[name] = dict(attempts=len(rows), converged=len(valid), failures=failures)
        if rejected:
            item["rejected"] = rejected
        if not valid:
            continue
        if name.startswith("select_"):
            for metric in ("bic", "cv_nll"):
                item[metric + "_correct"] = int(sum(row[metric] for row in valid))
            continue
        item["boundary"] = int(sum(row["boundary"] for row in valid))
        for key in ("a", "b", "s"):
            errors = np.array([row[key + "_error"] for row in valid])
            coverage = [row[key + "_cover"] for row in valid if key + "_cover" in row]
            item[key] = dict(
                median=float(np.median([row[key] for row in valid])),
                bias=float(errors.mean()),
                rmse=float(np.sqrt(np.mean(errors**2))),
                covered=int(sum(coverage)),
                intervals=len(coverage),
            )
        if name == "units" or (name.startswith("bounded_") and name != "bounded_2048_42"):
            reference = records["exact" if name == "units" else "bounded_2048_42"]
            pairs = [
                (row, reference[i])
                for i, row in rows.items()
                if "failure" not in row and "failure" not in reference[i]
            ]
            item["pairs"] = len(pairs)
            if pairs:
                item["max_abs_difference"] = {
                    k: max(abs(row[k] - ref[k]) for row, ref in pairs)
                    for k in (("a", "b", "s") if name == "units" else ("a", "b", "s", "nll"))
                }
    return summary


def run(full=False, *, progress=False, scatter_prior=None, scatter_log_sd=1.0):
    controls = dict(scatter_prior=scatter_prior, scatter_log_sd=scatter_log_sd)
    records = {}
    repeats = 20 if full else 2
    for seed in range(100 if full else 2):
        for name, case, options in experiments(seed, repeats):
            if options.get("estimator") != "ml":
                options = dict(options, **controls)
            records.setdefault(name, {})[seed] = attempt(trial, case, **options)
        if seed < repeats:
            for name, curvature in (("line", 0), ("curve", 0.12)):
                records.setdefault("select_" + name, {})[seed] = attempt(
                    selection, seed, curvature, **controls
                )
        if progress and full and (seed + 1) % (5 if seed < repeats else 20) == 0:
            print(f"Completed seeds 0-{seed}", file=sys.stderr, flush=True)
    return dict(
        environment=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            pandas=pd.__version__,
            astrafit=af.__version__,
        ),
        full=full,
        **(controls if scatter_prior or scatter_log_sd != 1.0 else {}),
        summary=summarize(records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--scatter-prior", choices=("half_cauchy", "lognormal"))
    parser.add_argument("--scatter-log-sd", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(
        args.full,
        progress=True,
        scatter_prior=args.scatter_prior,
        scatter_log_sd=args.scatter_log_sd,
    )
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")
    for name, entry in report["summary"].items():
        if "rejected" in entry:
            print(f"{name} rejected seeds: {entry['rejected']}", file=sys.stderr)
    if any(entry["failures"] or not entry["converged"] for entry in report["summary"].values()):
        raise SystemExit("Some fits failed. Review the report for seeds and causes.")
