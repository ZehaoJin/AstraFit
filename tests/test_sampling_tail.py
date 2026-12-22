"""Check low-scatter posterior tails against independent conditional quadrature."""

import numpy as np

import astrafit as af


SX, SY, SCALE = 0.12, 0.18, 0.22
SLOPE = -1.1
PROBS = np.array([0.05, 0.5, 0.95])


def _data():
    # A calibrated N(0,1) population gives an exact conditional Gaussian
    # response. Set its residual sum of squares directly to exercise the
    # transition between unresolved and well-measured intrinsic scatter.
    rng = np.random.default_rng(312607)
    x = rng.normal(0, np.sqrt(1 + SX**2), 96)
    e = rng.normal(size=len(x))
    dx = x - x.mean()
    e -= e.mean() + dx * ((dx @ e) / (dx @ dx))
    noise = SY**2 + SLOPE**2 * SX**2 / (1 + SX**2)
    y = 0.28 + SLOPE * x / (1 + SX**2) + np.sqrt(1.32 * noise) * e / e.std()
    return x, y


def _reference(x, y, steps, span):
    """Midpoint integration in slope and uniform half-Cauchy prior angle."""
    n = len(x)
    b = SLOPE + span * (2 * (np.arange(steps) + 0.5) / steps - 1)[:, None]
    theta = (np.arange(16 * steps) + 0.5) * np.pi / (32 * steps)
    s = SCALE * np.tan(theta)
    # Conditional latent x has mean x/(1+SX^2) and variance SX^2/(1+SX^2).
    r = y - b * x / (1 + SX**2)
    mean = r.mean(axis=1, keepdims=True)
    ss = ((r - mean) ** 2).sum(axis=1, keepdims=True)
    v = SY**2 + b**2 * SX**2 / (1 + SX**2) + s**2
    # Integrate a ~ N(0,1) exactly. The sample mean has variance 1 + v/n,
    # independent of the n-1 centered contrasts. Include b ~ N(0,1).
    cost = (n - 1) * np.log(v) + ss / v + np.log1p(v / n) + mean**2 / (1 + v / n) + b**2
    w = np.exp(-0.5 * (cost - cost.min()))
    w /= w.sum()

    def moments(value, variance=0):
        center = np.sum(w * value)
        return center, np.sqrt(np.sum(w * (variance + (value - center) ** 2)))

    a = moments(mean / (1 + v / n), v / (n + v))
    marginal = w.sum(axis=0)
    quantiles = np.interp(PROBS, marginal.cumsum() - 0.5 * marginal, s)
    return np.array([a, moments(b), moments(s)]), quantiles


def test_low_scatter_tail_mixing_and_probability():
    x, y = _data()
    reference, quantiles = _reference(x, y, 160, 0.60)
    coarse, check = _reference(x, y, 96, 0.50)
    np.testing.assert_allclose(reference, coarse, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(quantiles, check, rtol=1e-3, atol=1e-6)
    assert quantiles[0] < 0.5 * quantiles[1]
    population = af.GaussianMixture(["x"], [1.0], [[0.0]], [[[1.0]]])
    fit = af.fit(
        "a+b*x", {"x": x, "y": y}, {"x": SX, "y": SY},
        population=population, priors={"a": (0.0, 1.0), "b": (0.0, 1.0)},
        scatter_prior="half_cauchy", scatter_median=SCALE, statistics=False,
    )
    assert fit.converged
    post = fit.sample_posterior(draws=1000, warmup=1000, chains=4, seed=738291)
    values = post.samples[["a", "b", "intrinsic_scatter"]].to_numpy()
    assert values.shape == (4000, 3) and np.isfinite(values).all()
    info = post.diagnostics
    assert info["sampler"] == "blocked"
    for counts in info["moves"]:
        assert counts["scatter_proposed"] == 1000
        assert 0 < counts["scatter_accepted"] <= 1000
        assert counts["local_proposed"] + counts["independence_proposed"] == 1000
    assert info["ess_tail"]["intrinsic_scatter"] >= 400, info
    assert info["converged"] and not info["warnings"], info
    mean, sd = reference.T
    np.testing.assert_allclose((values.mean(0) - mean) / sd, 0, atol=0.20)
    np.testing.assert_allclose(values.std(0, ddof=1), sd, rtol=0.15)
    # CDF tolerances of four binomial standard errors at the ESS floor.
    cdf = (values[:, 2, None] <= quantiles).mean(axis=0)
    assert np.all(np.abs(cdf - PROBS) <= 4 * np.sqrt(PROBS * (1 - PROBS) / 400)), cdf


def test_fixed_scatter_skips_block_and_preserves_joint_stream():
    x, y = _data()
    fit = af.fit("a+b*x", {"x": x, "y": y}, {"y": SY}, fixed_scatter=0.12, statistics=False)
    settings = dict(draws=24, warmup=0, chains=2, seed=917)
    current = fit.sample_posterior(**settings)
    previous = fit.sample_posterior(**settings, sampler="mixed")
    assert current.samples.equals(previous.samples)
    assert current.diagnostics["moves"] == previous.diagnostics["moves"]
    assert all(m["scatter_proposed"] == m["scatter_accepted"] == 0
               for m in current.diagnostics["moves"])
