"""Run python examples/generate_data.py to reproduce synthetic_data.csv."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import truncnorm


def measure_asymmetric(true, minus, plus, rng):
    """Draw a split-normal residual using AstraFit's true-minus-measured sign."""
    lower = rng.random(len(true)) < minus / (minus + plus)
    residual = np.where(lower, -minus, plus) * np.abs(rng.normal(size=len(true)))
    return true - residual


def generate_data(n=240, seed=42):
    """Return measurements, error widths and the true response for comparison."""
    rng = np.random.default_rng(seed)

    # Two exact settings for x_1. The true fraction x_3 lies between 0 and 1.
    x_1 = rng.integers(0, 2, size=n)
    x_2 = rng.normal(size=n)
    x_3 = truncnorm.rvs(-2, 2, loc=0.5, scale=0.25, size=n, random_state=rng)

    a, b, c, d = 1.5, 1.0, 0.8, 1.6
    mean = (a + b * x_1) * np.exp(-c * x_2**2) + d * x_3
    y_true = mean + rng.normal(0, 0.12, size=n)  # Intrinsic scatter

    # Supply one width for symmetric errors and a pair for asymmetric errors.
    x_2_std = rng.uniform(0.04, 0.10, n)
    x_3_minus = rng.uniform(0.04, 0.07, n)
    x_3_plus = rng.uniform(0.08, 0.12, n)
    y_minus, y_plus = 0.10, 0.05

    measured_x_2 = x_2 + rng.normal(0, x_2_std)
    measured_x_3 = measure_asymmetric(x_3, x_3_minus, x_3_plus, rng)
    measured_y = measure_asymmetric(y_true, y_minus, y_plus, rng)

    return pd.DataFrame({
        "y": measured_y,
        "y_std_minus": y_minus,
        "y_std_plus": y_plus,
        "x_1": x_1,
        "x_2": measured_x_2,
        "x_2_std": x_2_std,
        "x_3": measured_x_3,
        "x_3_std_minus": x_3_minus,
        "x_3_std_plus": x_3_plus,
        "y_true": y_true,  # Reference for the plot only
    })


if __name__ == "__main__":
    path = Path(__file__).with_name("synthetic_data.csv")
    generate_data().to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
    print(f"Wrote {path}")
