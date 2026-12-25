"""Zero-scatter decisions against analytic and independent likelihoods."""

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import norm

import astrafit as af


@pytest.mark.parametrize("n,error,ratio", [
    (400, .2, 1.2), (20, 1e-6, 1.35), (400, .2, .8), (400, .2, 1.),
    (100, 70., 1.001),
])
@pytest.mark.parametrize("estimator", ["ml", "map"])
def test_fixed_line_scatter_and_criteria(n, error, ratio, estimator):
    x = np.linspace(-2., 2., n)
    y = x + error * ratio * (-1.) ** np.arange(n)
    data = {"x": x, "y": y}
    fit = af.fit("x", data, errors={"y": error}, estimator=estimator)
    zero = af.fit("x", data, errors={"y": error}, estimator=estimator, fixed_scatter=0.)
    variance = max(np.mean((y - x)**2), error**2)
    ll = norm.logpdf(y, x, np.sqrt(variance)).sum()
    ll0 = norm.logpdf(y, x, error).sum()
    assert fit.converged
    assert fit.score("ml_joint_log_likelihood") == pytest.approx(ll, abs=1e-6)
    assert fit.score("aic") == pytest.approx(2 - 2 * ll, abs=1e-6)
    expected = np.log(n) - 2 * (ll - ll0)
    assert fit.score("bic") - zero.score("bic") == pytest.approx(expected, abs=1e-6)
    if estimator == "ml":
        expected_s = np.sqrt(variance - error**2)
        if ratio > 1.:
            assert fit.intrinsic_scatter == pytest.approx(expected_s, rel=1e-4)
        else:
            assert fit.intrinsic_scatter < 0.002 * error


@pytest.mark.parametrize("bounds", [{}, {"a": (-1., 1.), "b": (.5, 1.5)}])
def test_free_coefficients_reoptimized_at_interior(bounds):
    x = np.linspace(-2., 2., 400)
    y = 0.1 + x + .24 * (-1.) ** np.arange(len(x))
    fit = af.fit("a+b*x", {"x": x, "y": y}, errors={"y": .2}, bounds=bounds,
                 estimator="ml", statistics=False)
    b, a = np.polyfit(x, y, 1)
    expected_s = np.sqrt(np.mean((a + b*x - y)**2) - .2**2)
    assert fit.converged and not fit.diagnostics["boundary"]
    assert fit.coefficients == pytest.approx({"a": a, "b": b}, abs=1e-6)
    assert fit.intrinsic_scatter == pytest.approx(expected_s, rel=1e-5)
    assert np.isfinite(fit.scatter_error)


def test_heterogeneous_noise_supplied_population():
    n = 400
    x = np.linspace(-2., 2., n)
    y = x + .24 * (-1.) ** np.arange(n)
    sigma = np.linspace(.1, .24, n)
    pop = af.GaussianMixture(("x",), [1.], [[0.]], [[[1.]]])
    fit = af.fit("x", {"x": x, "y": y}, errors={"y": sigma, "x": .10},
                 population=pop, estimator="ml")

    def nll(s):
        return -norm.logpdf(y, x / 1.01, np.sqrt(sigma**2 + .01 / 1.01 + s**2)).sum()

    ref = minimize_scalar(nll, method="bounded", bounds=(0, .5), options={"xatol": 1e-11})
    assert fit.converged and ref.success
    assert fit.intrinsic_scatter == pytest.approx(ref.x, rel=1e-5)
    assert fit.log_likelihood == pytest.approx(-ref.fun, abs=1e-6)


def test_inappropriate_numerical_scale_withholds_scores():
    # The numerical floor is about 14 in this deliberately incompatible
    # system of units. A valid interior ML estimate cannot be reached.
    data = {"x": np.zeros(40), "y": .24 * (-1.) ** np.arange(40)}
    fit = af.fit("x", data, errors={"y": .2}, scatter_median=1e12, estimator="ml")
    assert not fit.converged
    assert "floor" in fit.diagnostics["message"]
    for key in ("ml_joint_log_likelihood", "aic", "bic"):
        assert np.isnan(fit.score(key))
