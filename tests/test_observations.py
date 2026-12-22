import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from scipy.integrate import quad

import astrafit as af

MIX = af.GaussianMixture(["x"], [0.35, 0.65], [[-1], [1]], [[[0.25]], [[0.16]]])


def test_limits_response_probabilities_and_metrics():
    df = pd.DataFrame(
        dict(
            x=[0.0, 1.0, 2.0, 3.0],
            y=[0.1, 0.5, 4.0, -100.0],
            status=["detected", "upper", "lower", "upper"],
        )
    )
    fit = af.fit("x", df, {"y": 0.3}, fixed_scatter=0.4, censoring="status")
    ll = [
        norm.logpdf(0.1, 0, 0.5),
        norm.logcdf(0.5, 1, 0.5),
        norm.logsf(4, 2, 0.5),
        norm.logcdf(-100, 3, 0.5),
    ]
    np.testing.assert_allclose(-fit.predictions.nll, ll)
    assert fit.stats["rmse"] == pytest.approx(0.1)
    assert fit.stats["nll"] == pytest.approx(-np.mean(ll))
    assert fit.predict(df, {"y": 0.3}, censoring="status").equals(fit.predictions)


def test_censoring_recovery_and_validation():
    rng = np.random.default_rng(4)
    x = rng.normal(size=300)
    y = 0.7 + 1.4 * x + rng.normal(0, 0.3, len(x))
    status = np.where(y < -0.6, "upper", np.where(y > 2, "lower", "detected"))
    df = dict(x=x, y=y.clip(-0.6, 2))
    r = af.fit("a+b*x", df, censoring=status, cv=3)
    assert r.converged and abs(r.coefficients["b"] - 1.4) < 0.06
    assert abs(r.intrinsic_scatter - 0.3) < 0.05
    assert r.stats["cv_rmse"] < 0.4
    assert r.cv.predictions.censoring.tolist() == list(status)


def test_robust_scatter():
    df = dict(x=[1.0, 2.0, 3.0], y=[1.1, 1.9, 11.0])
    r = af.fit("x", df, fixed_scatter=0.2, robust=(0.1, 5))
    expected = 0.9 * norm.pdf(df["y"], df["x"], 0.2) + 0.1 * norm.pdf(df["y"], df["x"], 1)
    np.testing.assert_allclose(-r.predictions.nll, np.log(expected))
    np.testing.assert_allclose(r.predictions.measured_sd**2, 0.9 * 0.04 + 0.1)
    rng = np.random.default_rng(7)
    x = rng.normal(size=100)
    y = 1.5 * x + rng.normal(0, 0.1, len(x))
    y[::10] += 2
    r = af.fit("a*x+b", dict(x=x, y=y), robust=(0.1, 20))
    assert r.converged and abs(r.intrinsic_scatter - 0.1) < 0.03


@pytest.mark.parametrize("bounded", [False, True])
def test_mixture_likelihood_and_prediction(bounded):
    x, y = 0.2, 0.65
    limits = {"x": (-0.25, 2)} if bounded else None
    r = af.fit(
        "x",
        dict(x=[x, 1, 2], y=[y, 1, 2]),
        {"x": 0.3, "y": 0.2},
        fixed_scatter=0.15,
        population=MIX,
        constraints=limits,
        censoring=["upper", "detected", "lower"],
        samples=4096,
    )

    def prior(t):
        return 0.35 * norm.pdf(t, -1, 0.5) + 0.65 * norm.pdf(t, 1, 0.4)

    def host(t):
        return prior(t) * norm.pdf(x, t, 0.3)

    def integral(f):
        return quad(f, *([-0.25, 2] if bounded else [-np.inf, np.inf]))[0]

    px = integral(host)
    pxy = integral(lambda t: host(t) * norm.cdf(y, t, 0.25))
    assert r.log_likelihoods.joint[0] == pytest.approx(np.log(pxy / integral(prior)), abs=0.0002)
    assert r.log_likelihoods.conditional[0] == pytest.approx(np.log(pxy / px), abs=0.0002)
    mean = integral(lambda t: t * host(t)) / px
    assert r.predictions.true_mean[0] == pytest.approx(mean, abs=0.0002)
    assert r.predictions.measured_sd[0] ** 2 == pytest.approx(
        integral(lambda t: (t - mean) ** 2 * host(t)) / px + 0.25**2, abs=0.0002
    )
    assert r.stats["log_evidence"] == pytest.approx(r.log_likelihood)
    assert r.population_mean.x == pytest.approx(0.3)
    assert r.predict(
        {"x": [x], "y": [-200.0]}, {"x": 0.3, "y": 0.2}, censoring=["upper"]
    ).true_mean[0] == pytest.approx(mean, abs=0.0002)


def test_combined_fit_and_draws():
    rng = np.random.default_rng(41)
    x = rng.choice([-1.0, 1.0], size=70) + rng.normal(0, 0.4, 70)
    y = 2 * x + rng.normal(0, 0.2, 70)
    df = dict(x=x + rng.normal(0, 0.1, 70), y=y.clip(-2.5, 2.5))
    codes = np.where(y < -2.5, "upper", np.where(y > 2.5, "lower", "detected"))
    r = af.fit("a*x", df, {"x": 0.1}, population=MIX, robust=(0.05, 4), censoring=codes)
    assert r.converged and abs(r.coefficients["a"] - 2) < 0.15
    d = r.sample_posterior(draws=10, chains=2, warmup=5)
    assert np.isfinite(d.predictive_interval({"x": [0.0]}, {"x": 0.1})).all().all()


@pytest.mark.parametrize(
    "options",
    [
        {"robust": (0.3, 1)},
        {"robust": (0, 3)},
        {"robust": (0.2, 3), "fixed_scatter": 0},
        {"population": MIX},
        {"censoring": ["upper", "upper"]},
        {"censoring": ["bad", "lower"]},
        {"censoring": "missing"},
        {"censoring": ["upper", "detected"], "errors": {"y": (0.1, 0.2)}},
    ],
)
def test_incompatible_options(options):
    with pytest.raises(ValueError):
        af.fit("x", dict(x=[1, 2], y=[1, 2], y_std=0.1), **options)


def test_invalid_mixture():
    with pytest.raises(ValueError, match="positive definite"):
        af.GaussianMixture(["x"], [1], [[0]], [[[-1]]])
