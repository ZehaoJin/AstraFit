"""Independent reference for homoscedastic Gaussian straight-line regressions.

Run python -m benchmarks.linear_reference --output benchmarks/linear_reference.json.
Uses only NumPy and SciPy. No AstraFit likelihood, optimizer or sampler is called.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import sys
from typing import Callable

import numpy as np
import scipy
from scipy.special import ndtri, roots_legendre


@dataclass(frozen=True)
class Prior:
    """Value and first two derivatives of log p(z), z = log s, up to a constant."""

    value: Callable
    derivatives: Callable


def _positive(*values):
    if any(not np.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Scales and degrees of freedom must be finite and positive")


def lognormal(median, log_sd=1.0):
    _positive(median, log_sd)
    center = np.log(median)
    return Prior(
        lambda z: -0.5 * ((z - center) / log_sd) ** 2,
        lambda z: ((center - z) / log_sd**2, -1 / log_sd**2),
    )


def half_t(scale, df=3.0):
    _positive(scale, df)

    def ratio(z):
        return np.exp(2 * z) / (df * scale**2)

    def derivatives(z):
        r = ratio(z)
        return 1 - (df + 1) * r / (1 + r), -2 * (df + 1) * r / (1 + r) ** 2

    return Prior(lambda z: z - 0.5 * (df + 1) * np.log1p(ratio(z)), derivatives)


def half_normal(scale):
    _positive(scale)

    def ratio(z):
        return np.exp(2 * z) / scale**2

    return Prior(lambda z: z - 0.5 * ratio(z), lambda z: (1 - ratio(z), -2 * ratio(z)))


def exponential(mean):
    _positive(mean)
    return Prior(
        lambda z: z - np.exp(z) / mean,
        lambda z: (1 - np.exp(z) / mean, -np.exp(z) / mean),
    )


def candidates(tau=0.1):
    return {
        "legacy": lognormal(0.4),
        "lognormal_tau": lognormal(tau),
        "lognormal_tau_wide": lognormal(tau, 2),
        "lognormal_0.4_wide": lognormal(0.4, 2),
        "half_t3_tau": half_t(tau),
        "half_cauchy_tau": half_t(tau, 1),
        "half_normal_tau": half_normal(tau),
        "exponential_tau": exponential(tau),
        "half_t3_0.4": half_t(0.4),
        "half_cauchy_0.4": half_t(0.4, 1),
    }


@dataclass(frozen=True)
class Estimates:
    """Vectors of scatter estimates in response units, one value per input dataset."""

    mode: np.ndarray
    local_se: np.ndarray
    lower: np.ndarray
    median: np.ndarray
    upper: np.ndarray


class _Likelihood:
    def __init__(self, x, y, measurement_sd, coefficient_sd):
        x, y = (np.atleast_2d(np.asarray(a, dtype=np.float64)) for a in (x, y))
        if x.shape != y.shape or x.ndim != 2 or x.shape[1] < 2 or x.shape[0] == 0:
            raise ValueError("Use matching (n,) or (datasets, n) arrays with n >= 2")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Use finite measurements")
        self.n = x.shape[1]
        self.variance = measurement_sd**2
        design = np.stack((np.ones_like(x), x), axis=-1)
        u, singular, _ = np.linalg.svd(design, full_matrices=False)
        scores = np.einsum("bni,bn->bi", u, y)
        residuals = y - np.einsum("bni,bi->bn", u, scores)
        self.rss = (residuals**2).sum(1, keepdims=True)
        self.offsets = (coefficient_sd * singular) ** 2
        self.power = scores**2

    def evaluate(self, z, *, derivatives=False):
        # A leading dataset axis is broadcast over the log-scatter evaluation points.
        s2 = np.exp(2 * z)
        v = self.variance + s2
        if derivatives:
            first = -self.n / v + self.rss / v**2
            second = self.n / v**2 - 2 * self.rss / v**3
        else:
            profile = self.n * np.log(v) + self.rss / v
            determinant = -2 * np.log(v)
        for j in range(2):
            d = v + self.offsets[:, j : j + 1]
            q = self.power[:, j : j + 1]
            if derivatives:
                first += q / d**2
                second -= 2 * q / d**3
            else:
                profile += q / d
                determinant = determinant + np.log(d)
        if derivatives:
            return s2 * first, 2 * s2 * (first + s2 * second)
        return -0.5 * profile, -0.5 * (profile + determinant)

    def mode(self, edges, profile, prior):
        # Locate the largest joint posterior peak, then refine its stationary point.
        best = np.argmax(profile + prior.value(edges), axis=1)
        if ((best == 0) | (best == len(edges) - 1)).any():
            raise ArithmeticError("Profile mode is at the edge of the integration range")
        z = edges[best, None]
        lo, hi = edges[best - 1, None], edges[best + 1, None]
        for _ in range(40):
            grad, curvature = self.evaluate(z, derivatives=True)
            g, h = prior.derivatives(z)
            grad += g
            curvature += h
            if np.max(abs(grad)) < 1e-10:
                break
            lo = np.where(grad > 0, z, lo)
            hi = np.where(grad <= 0, z, hi)
            new = z - grad / np.where(curvature < 0, curvature, -1.0)
            z = np.where((new >= lo) & (new <= hi), new, (lo + hi) / 2)
        else:
            raise ArithmeticError("Profile mode refinement failed")
        if (curvature >= 0).any():
            raise ArithmeticError("Nonpositive profile information")
        mode = np.exp(z[:, 0])
        return mode, mode / np.sqrt(-curvature[:, 0])

    def quantiles(self, prior, probs, edges, nodes, weights, grid, marginal):
        logp = marginal + prior.value(grid)
        peak = logp.max(1, keepdims=True)
        if (logp[:, [0, -1]] - peak > -20).any():
            raise ArithmeticError("Integration range is too narrow for the posterior tails")
        density = np.exp(logp - peak).reshape(len(peak), -1, len(nodes))
        mass = (density @ weights) * (edges[1] - edges[0])
        cdf = np.cumsum(mass, axis=1)
        target = probs * cdf[:, -1:]
        idx = np.column_stack([(cdf < p[:, None]).sum(1) for p in target.T])
        before = np.pad(cdf, ((0, 0), (1, 0)))
        needed = target - np.take_along_axis(before, idx, axis=1)
        start = edges[idx]
        lo, hi = start, edges[idx + 1]
        # Reintegrate partial panels using the same Gaussian quadrature rule.
        for _ in range(34):
            mid = (lo + hi) / 2
            width = mid - start
            points = start[..., None] + width[..., None] * nodes
            z = points.reshape(len(peak), -1)
            p = np.exp(self.evaluate(z)[1] + prior.value(z) - peak)
            left = width * (p.reshape(points.shape) @ weights) < needed
            lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
        return np.exp((lo + hi) / 2).T


def reference(
    x, y, priors=None, *, measurement_sd=0.1, coefficient_sd=10.0,
    level=0.95, panels=256, order=10,
):
    """Compare scatter priors on exact predictors and Gaussian errors of known common SD."""
    _positive(measurement_sd, coefficient_sd)
    if not 0 < level < 1 or panels < 16 or order < 4:
        raise ValueError("Use 0 < level < 1, panels >= 16 and order >= 4")
    model = _Likelihood(x, y, measurement_sd, coefficient_sd)
    if priors is None:
        priors = candidates(measurement_sd)
    edges = np.linspace(-26, 6, panels + 1) + np.log(measurement_sd)
    nodes, weights = roots_legendre(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    grid = (edges[:-1, None] + (edges[1] - edges[0]) * nodes).ravel()
    profile = model.evaluate(edges)[0]
    marginal = model.evaluate(grid)[1]
    tail = (1 - level) / 2
    probs = np.array([tail, 0.5, 1 - tail])
    output = {}
    for name, prior in priors.items():
        mode, se = model.mode(edges, profile, prior)
        quantiles = model.quantiles(prior, probs, edges, nodes, weights, grid, marginal)
        output[name] = Estimates(mode, se, *quantiles)
    return output


def simulate(seeds, scatter, n=40):
    """Match the original draw order without importing the AstraFit benchmark."""
    x, y = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        xi = rng.normal(size=n)
        yi = 0.4 + 1.2 * xi + rng.normal(0, scatter, n)
        x.append(xi)
        y.append(yi + 0.1 * rng.normal(size=n))
    return np.stack(x), np.stack(y)


def summary(estimate, truth, lower, upper):
    error = estimate - truth
    covered = (lower <= truth) & (truth <= upper)
    return dict(
        datasets=len(error),
        mean=float(estimate.mean()),
        median=float(np.median(estimate)),
        bias=float(error.mean()),
        bias_mcse=float(error.std(ddof=1) / np.sqrt(len(error))) if len(error) > 1 else None,
        mae=float(abs(error).mean()),
        median_absolute_error=float(np.median(abs(error))),
        rmse=float(np.sqrt(np.mean(error**2))),
        covered=int(covered.sum()),
        coverage=float(covered.mean()),
        below_interval=int((truth < lower).sum()),
        above_interval=int((truth > upper).sum()),
        negative_lower=int((lower < 0).sum()),
        mean_length=float((upper - lower).mean()),
    )


def study(seeds, scatter, priors=None, *, level=0.95):
    estimates = reference(*simulate(seeds, scatter), priors, level=level)
    result = {}
    for name, fit in estimates.items():
        width = ndtri((1 + level) / 2) * fit.local_se
        result[name] = dict(
            log_map=summary(fit.mode, scatter, fit.mode - width, fit.mode + width),
            marginal_median=summary(fit.median, scatter, fit.lower, fit.upper),
        )
    return result


def run():
    settings = dict(
        n=40, coefficient_sd=10.0, measurement_sd=0.1, tau=0.1, level=0.95,
        original_seeds=[0, 99], held_out_seeds=[1000, 1999], panels=256, order=10,
    )
    original = study(range(100), 0.02)
    print("Original median", original["legacy"]["log_map"]["median"], file=sys.stderr, flush=True)
    held_out = {}
    for truth in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4):
        held_out[str(truth)] = study(range(1000, 2000), truth)
        print(f"Completed true scatter {truth}", file=sys.stderr, flush=True)
    return dict(
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__),
        settings=settings, original_0_02=original, held_out=held_out,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(run(), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")
