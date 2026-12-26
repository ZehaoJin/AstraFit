"""Reproduce the guide's measurement experiments on 64 simulated objects.

    # From a local AstraFit 1.4.2 source directory, install with
    python -m pip install .
    python record_lesson.py

For parallel recording on a multi-core machine, add --workers 4.
The output is lesson-data.js beside this script, or in static/ in the website.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
if (HERE.parent / "astrafit" / "__init__.py").is_file():
    sys.path.insert(0, str(HERE.parent))  # Use the checkout when run in the repo.
import astrafit as af

GRID = {
    "sigma": [i / 10 for i in range(10)],
    "yScale": [i / 10 for i in range(1, 7)],
    "intrinsic": [0, 0.15, 0.35, 0.55, 0.75],
}
# Reuse the same objects and independent standard-normal draws for every fit.
rng = np.random.default_rng(42)
true_x = rng.normal(0, 1.25, 64)
intrinsic_draw, y_noise, x_noise = rng.standard_normal((3, 64))


def values(series):
    return np.asarray(series).round(8).tolist()


def measure_y(true_y, scale, split, varying, rho):
    """Apply measurement errors to true responses, after intrinsic scatter."""
    widths = np.full_like(true_y, scale)
    if varying:
        widths *= np.linspace(0.4, 1.6, len(widths))
    if split:
        # Invert the two-piece normal CDF for true minus observed. The
        # narrower lower side contains 1/4 of the probability in this case.
        lower, upper = 0.5 * widths, 1.5 * widths
        p = ndtr(-y_noise)
        q = np.where(p < 0.25, 2 * p, 0.5 + (p - 0.25) / 1.5)
        residual = np.where(p < 0.25, lower, upper) * ndtri(q)
        return true_y - residual, lower, upper
    noise = rho * x_noise + np.sqrt(1 - rho**2) * y_noise
    return true_y + widths * noise, widths, widths


def record(group):
    """Fit the same responses at every supported x uncertainty."""
    torch.set_num_threads(1)
    intrinsic, scale, split, varying, rho = group
    true_y = 2 * true_x + 1 + intrinsic * intrinsic_draw
    y, lower, upper = measure_y(true_y, scale, split, varying, rho)
    opts = {"correlations": {("x", "y"): rho}} if rho else {}
    cases, measurements = [], []
    for sigma in GRID["sigma"]:
        if rho and not sigma:
            continue  # An exact input cannot have correlated errors.
        x = true_x + sigma * x_noise
        data = pd.DataFrame({"x": x, "y": y})
        if split:
            data["y_std_minus"], data["y_std_plus"] = lower, upper
        else:
            data["y_std"] = lower
        if sigma:
            data["x_std"] = sigma
        result = af.fit("a*x+b", data, **opts)
        warnings = result.diagnostics["warnings"]
        baseline = group == (0.35, 0.2, False, False, 0) and sigma in (0, 0.4, 0.9)
        if not result.converged or (baseline and any(
                not w.startswith("Scatter may be hard to resolve.") for w in warnings)):
            raise RuntimeError(f"Check the fit at {sigma}, {group}: {result.diagnostics}")
        row = {
            "sigma": sigma,
            "x": values(x),
            "slope": result.coefficients["a"],
            "intercept": result.coefficients["b"],
            "scatter": result.intrinsic_scatter,
            "se": result.parameter_errors["a"],
            "naive": values(np.polyfit(x, y, 1)),
        }
        measurements.append({
            **row, "intrinsic": intrinsic, "yScale": scale, "split": split,
            "varying": varying, "rho": rho, "trueY": values(true_y),
            "y": values(y), "lower": values(lower), "upper": values(upper),
            "warnings": warnings,
        })
        if baseline:
            cases.append({
                **row, "scatterSE": result.scatter_error,
                "interceptSE": result.parameter_errors["b"],
                "slopeInterceptCov": float(result.covariance.loc["a", "b"]),
                "mean": values(result.latent_means["x"]),
                "sd": values(result.latent_sd["x"]),
            })
    return cases, measurements


def main(workers=1):
    groups = [
        group for group in product(GRID["intrinsic"], GRID["yScale"],
                                   (False, True), (False, True), (0, 0.6, -0.6))
        if not (group[2] and group[4])  # Correlations require symmetric errors.
    ]
    cases, measurements = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, (baseline, batch) in enumerate(pool.map(record, groups), 1):
            cases.extend(baseline)
            measurements.extend(batch)
            if index % 20 == 0:
                print(f"{index}/{len(groups)} groups, {len(measurements)} fits", flush=True)

    # Later figures always use one reference population, independent of sliders.
    true_y = 2 * true_x + 1 + 0.35 * intrinsic_draw
    # Store repeated vectors only once, then restore references in the browser.
    vectors = {}
    for case in measurements:
        for key in ("x", "y", "trueY", "lower", "upper"):
            case[key] = vectors.setdefault(tuple(case[key]), len(vectors))
    lesson = {
        "version": af.__version__,
        "y": values(true_y + 0.2 * y_noise),
        "truth": values(true_x),
        "trueY": values(true_y),
        "cases": cases,
        "grid": GRID,
        "vectors": list(vectors),
        "measurements": measurements,
    }
    destination = (HERE / "static" if (HERE / "static").is_dir() else HERE) / "lesson-data.js"
    payload = json.dumps(lesson, allow_nan=False, separators=(",", ":"))
    destination.write_text(
        "// Generated by record_lesson.py.\nconst lessonData = " + payload + ";\n"
        'for (const c of lessonData.measurements) {\n'
        '  for (const k of ["x","y","trueY","lower","upper"]) c[k] = lessonData.vectors[c[k]];\n'
        '}\n',
        encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers")
    main(parser.parse_args().workers)
