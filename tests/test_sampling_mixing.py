"""Public sampler acceptance checks on fixed data independent of study catalogs."""

import numpy as np
import pytest
from scipy.stats import truncnorm

import astrafit as af


SX, SY = 0.14, 0.11


def _reference(x, y, count, span):
    """Joint posterior moments by Gaussian elimination and 3D midpoint integration.

    Given slope b, transform the observations to (x, y-b*x). This has unit
    Jacobian and unknown mean (population location, intercept). Integrate
    those two locations under independent N(0,4), N(0,1) priors. The remaining
    integration variables are b, log scatter and log population width.
    """
    n = len(x)
    grid = ((np.arange(count) + 0.5) * 2 / count - 1) * span
    b = 0.85 + 0.60 * grid[:, None, None]
    log_s = np.log(0.34) + grid[None, :, None]
    log_w = np.log(0.90) + 0.72 * grid[None, None, :]
    scatter = np.exp(log_s)
    # The model adds 1e-9 to the standardized population variance.
    width = np.sqrt(np.exp(2 * log_w) + 1e-9 * x.var(ddof=1))
    vxx = width**2 + SX**2
    vrr = scatter**2 + SY**2 + b**2 * SX**2
    vxr = -b * SX**2
    det = vxx * vrr - vxr**2

    # Centered residuals have n-1 independent Gaussian contrasts.
    dx, dy = x - x.mean(), y - y.mean()
    sxx, sxy, syy = dx @ dx, dx @ dy, dy @ dy
    sxr = sxy - b * sxx
    srr = syy - 2 * b * sxy + b**2 * sxx
    cost = (n - 1) * np.log(det) + (vrr * sxx - 2 * vxr * sxr + vxx * srr) / det

    # Sample mean covariance after marginalizing the Gaussian location priors.
    xx, rr, xr = 4 + vxx / n, 1 + vrr / n, vxr / n
    det_mean = xx * rr - xr**2
    mx, mr = x.mean(), y.mean() - b * x.mean()
    cost += np.log(det_mean) + (rr * mx**2 - 2 * xr * mx * mr + xx * mr**2) / det_mean
    cost += b**2 + log_w**2 + (log_s - np.log(0.34))**2
    weights = np.exp(-0.5 * (cost - cost.min()))
    weights /= weights.sum()

    def moments(mean, conditional_variance=0):
        center = np.sum(weights * mean)
        variance = np.sum(weights * (conditional_variance + (mean - center) ** 2))
        return center, np.sqrt(variance)

    return np.array([
        moments((xx * mr - xr * mx) / det_mean, 1 - xx / det_mean),
        moments(b),
        moments(scatter),
        moments(4 * (rr * mx - xr * mr) / det_mean, 4 - 16 * rr / det_mean),
        moments(width),
    ])


def test_noisy_line_joint_posterior_mixing_and_moments():
    rng = np.random.default_rng(876421)
    latent = rng.normal(0.25, 0.90, 128)
    x = latent + rng.normal(0, SX, len(latent))
    y = -0.30 + 0.85 * latent + rng.normal(0, 0.34, len(x)) + rng.normal(0, SY, len(x))
    reference = _reference(x, y, 72, 1.25)
    np.testing.assert_allclose(reference, _reference(x, y, 48, 1.0), rtol=1e-3, atol=1e-5)
    fit = af.fit(
        "a+b*x", {"x": x, "y": y}, {"x": SX, "y": SY},
        priors={"a": (0., 1.), "b": (0., 1.)}, reference={"x": (0., 1.)},
        scatter_median=0.34, statistics=False,
    )
    assert fit.converged
    post = fit.sample_posterior(draws=1000, warmup=1000, chains=4, seed=392711)
    names = ["a", "b", "intrinsic_scatter", "population_mean[x]", "population_sd[x]"]
    samples = post.samples[names].to_numpy()
    assert samples.shape == (4000, 5) and np.isfinite(samples).all()
    mean, sd = reference.T
    np.testing.assert_allclose((samples.mean(0) - mean) / sd, 0, atol=0.20)
    np.testing.assert_allclose(samples.std(0, ddof=1), sd, rtol=0.15)
    info = post.diagnostics
    for key in ("rhat", "ess_bulk", "ess_tail"):
        assert set(info[key]) == set(names)
    assert max(info["rhat"].values()) <= 1.01, info
    assert min(info["ess_bulk"].values()) >= 400, info
    assert min(info["ess_tail"].values()) >= 400, info
    assert all(0.1 <= rate <= 0.8 for rate in info["acceptance"])
    assert info["converged"] and not info["warnings"]


def test_asymmetric_truncation_preserves_target_and_reproducibility():
    # The independence proposal is not symmetric in current and proposed points.
    # The Hastings correction must preserve the width and location of this skewed law.
    x = np.linspace(-1, 1, 7)
    y = 0.05 * x + 0.2 * np.cos(x)
    low, high = -0.04, 0.75
    fit = af.fit(
        "a*x", {"x": x, "y": y}, {"y": 0.5}, priors={"a": (0., 0.75)},
        bounds={"a": (low, high)}, fixed_scatter=0, statistics=False,
    )
    assert fit.converged
    var = 1 / (0.75**-2 + (x @ x) / 0.5**2)
    mu, sigma = var * (x @ y) / 0.5**2, np.sqrt(var)
    target = truncnorm((low - mu) / sigma, (high - mu) / sigma, loc=mu, scale=sigma)
    draws = fit.sample_posterior(draws=1000, warmup=250, chains=4, seed=908761)
    a = draws.samples.a.to_numpy()
    assert ((low <= a) & (a <= high)).all()
    assert abs(a.mean() - target.mean()) <= 0.12 * target.std()
    np.testing.assert_allclose(a.std(ddof=1), target.std(), rtol=0.10)
    options = dict(draws=24, warmup=16, chains=2, seed=823173)
    first = fit.sample_posterior(**options)
    repeat = fit.sample_posterior(**options)
    assert first.samples.equals(repeat.samples)
    assert first.diagnostics["acceptance"] == repeat.diagnostics["acceptance"]


def test_sampler_selection_and_move_counts():
    x = np.arange(5.)
    fit = af.fit("a*x", {"x": x, "y": x}, {"y": 1.}, fixed_scatter=0, statistics=False)
    with pytest.raises(ValueError, match="sampler"):
        fit.sample_posterior(sampler="unsupported")
    for kernel, warmup in [("random_walk", 200), ("mixed", 0), ("mixed", 200)]:
        options = dict(sampler=kernel, draws=48, warmup=warmup, chains=2, seed=327)
        post = fit.sample_posterior(**options)
        info = post.diagnostics
        assert info["sampler"] == kernel
        assert len(info["moves"]) == 2
        for moves, rate in zip(info["moves"], info["acceptance"]):
            assert moves["proposal_refresh"] == (warmup // 2 if kernel == "mixed" else 0)
            assert moves["independence_proposed"] + moves["local_proposed"] == 48
            assert (moves["independence_accepted"] + moves["local_accepted"]) / 48 == rate
            assert (moves["independence_proposed"] > 0) == (kernel == "mixed")
        assert post.samples.equals(fit.sample_posterior(**options).samples)
