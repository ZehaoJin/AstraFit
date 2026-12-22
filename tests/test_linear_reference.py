"""Independent checks of Gaussian marginalization, measure and profile curvature."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.stats import expon, halfnorm, lognorm, t

from benchmarks import linear_reference as ref


PRIORS = {
    "legacy": lognorm(s=1, scale=0.4),
    "lognormal_tau": lognorm(s=1, scale=0.1),
    "lognormal_tau_wide": lognorm(s=2, scale=0.1),
    "lognormal_0.4_wide": lognorm(s=2, scale=0.4),
    # The factor two for half-t densities cancels in all posterior ratios.
    "half_t3_tau": t(df=3, scale=0.1),
    "half_cauchy_tau": t(df=1, scale=0.1),
    "half_normal_tau": halfnorm(scale=0.1),
    "exponential_tau": expon(scale=0.1),
    "half_t3_0.4": t(df=3, scale=0.4),
    "half_cauchy_0.4": t(df=1, scale=0.4),
}


@pytest.mark.parametrize("name", PRIORS)
def test_direct_covariance_integral_and_full_hessian(name):
    x, y = (v[0] for v in ref.simulate([22], 0.02, n=9))
    design = np.column_stack((np.ones_like(x), x))
    prior = ref.candidates()[name]
    dist = PRIORS[name]
    estimate = ref.reference(x, y, {name: prior})[name]

    # Direct multivariate normal after integrating beta. Integrate in physical s
    # with adaptive QUADPACK, independently of the benchmark's log-scale grid.
    def likelihood(s):
        cov = (0.1**2 + s**2) * np.eye(len(y)) + 100 * design @ design.T
        return -0.5 * (np.linalg.slogdet(cov)[1] + y @ np.linalg.solve(cov, y))

    shift = likelihood(0.1)

    def integral(end):
        return quad(
            lambda s: np.exp(likelihood(s) - shift + dist.logpdf(s)),
            0, end, epsabs=1e-10, epsrel=1e-9,
        )[0]

    normalization = integral(np.inf)
    for q, s in zip([0.025, 0.5, 0.975], (estimate.lower, estimate.median, estimate.upper)):
        assert integral(s[0]) / normalization == pytest.approx(q, abs=2e-8)

    def ridge(v):
        return np.linalg.solve(design.T @ design + v / 100 * np.eye(2), design.T @ y)

    def log_prior(z):
        return dist.logpdf(np.exp(z)) + z

    def profile(z):
        v = 0.1**2 + np.exp(2 * z)
        b = ridge(v)
        return (
            0.5 * (len(y) * np.log(v) + np.sum((y - design @ b) ** 2) / v + b @ b / 100)
            - log_prior(z)
        )

    result = minimize_scalar(profile, bounds=(-16, 1), method="bounded",
                             options={"xatol": 1e-10})
    assert result.success
    z = result.x
    s = np.exp(z)
    assert estimate.mode[0] == pytest.approx(s, rel=3e-7)
    v = 0.1**2 + s**2
    residual = y - design @ ridge(v)
    rss = residual @ residual
    h = 1e-4
    prior_second = (log_prior(z + h) - 2 * log_prior(z) + log_prior(z - h)) / h**2
    H = np.empty((3, 3))
    H[:2, :2] = design.T @ design / v + np.eye(2) / 100
    H[-1, :2] = H[:2, -1] = 2 * s**2 * design.T @ residual / v**2
    H[-1, -1] = (
        2 * s**2 * (len(y) / v - rss / v**2)
        + 2 * s**4 * (-len(y) / v**2 + 2 * rss / v**3)
        - prior_second
    )
    assert estimate.local_se[0] == pytest.approx(s * np.sqrt(np.linalg.inv(H)[-1, -1]), rel=1e-6)


def test_original_weak_scatter_and_boundary_behavior():
    legacy = {"legacy": ref.lognormal(0.4)}
    study = ref.study(range(100), 0.02, legacy)["legacy"]
    assert study["log_map"]["median"] == pytest.approx(0.05059996, abs=1e-8)
    assert study["log_map"]["covered"] == 73
    assert study["marginal_median"]["covered"] == 67
    zero = ref.study(range(1000, 1020), 0.0, {"new": ref.half_t(0.1, df=1)})["new"]
    assert zero["marginal_median"]["covered"] == 0
    assert zero["log_map"]["covered"] == zero["log_map"]["negative_lower"] > 0


def test_refinement_with_flat_and_high_signal_designs():
    x, y = ref.simulate(range(3), 0.4)
    x[0] = 1.0  # Proper coefficient priors allow a singular design.
    base = ref.reference(x, y)
    refined = ref.reference(x, y, panels=512, order=14)
    for name, fit in base.items():
        for key, values in vars(fit).items():
            np.testing.assert_allclose(values, getattr(refined[name], key), atol=1e-9, rtol=1e-9)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="positive"):
        ref.reference([1, 2], [2, 3], measurement_sd=0)
    with pytest.raises(ValueError, match="matching"):
        ref.reference([1, 2], [2, 3, 4])
    with pytest.raises(ValueError, match="finite"):
        ref.reference([1, 2], [2, np.nan])
