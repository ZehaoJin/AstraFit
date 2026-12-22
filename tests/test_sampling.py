"""Checks on simulated uncertainty, including an exact conjugate posterior."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import truncnorm

import astrafit as af
from astrafit.data import Observations, tensor
from astrafit.engine import Regression
from astrafit.inference import Problem
from astrafit.sampling import _diagnose, _log_density, _predict_one


def data():
    x = np.linspace(-1, 1, 24)
    return pd.DataFrame(dict(x=x, y=1.2 * x + 0.1 * np.cos(13 * x)))


def test_bootstrap_refits_rows_and_reuses_measurement_errors():
    d = data()
    err = np.linspace(0.03, 0.09, len(d))
    result = af.fit("a*x", d, {"y": err}, statistics=False)
    draws = result.bootstrap(n_resamples=12, seed=11)
    assert isinstance(draws, af.Draws) and draws.method == "bootstrap"
    idx = np.random.default_rng(11).integers(len(d), size=len(d))
    first = af.fit("a*x", d.iloc[idx], {"y": err[idx]}, statistics=False)
    assert draws.samples.iloc[0].a == pytest.approx(first.coefficients["a"])
    assert draws.samples.iloc[0].intrinsic_scatter == pytest.approx(first.intrinsic_scatter)
    assert not draws.diagnostics["failures"]
    assert draws.intervals(0.8).loc["a", "lower"] == pytest.approx(draws.samples.a.quantile(0.1))
    new = pd.DataFrame({"x": [1, 2]}, index=[8, 5])
    interval = draws.predictive_interval(new, kind="signal")
    assert interval.index.equals(new.index)
    assert interval.loc[5, "upper"] == pytest.approx(2 * draws.intervals().loc["a", "upper"])
    with pytest.raises(ValueError, match="level"):
        draws.intervals(1.1)
    with pytest.raises(ValueError, match="kind"):
        draws.predictive_interval(new, kind="bogus")


def test_posterior_and_prediction_against_normal_conjugacy():
    d = data()
    # Fixed noise sd = 0.25, prior slope ~ N(0, 0.5**2).
    result = af.fit(
        "a*x", d, {"y": 0.25}, priors={"a": (0, 0.5)}, fixed_scatter=0, statistics=False
    )
    sd = (4 + 16 * (d.x @ d.x)) ** -0.5
    mean = sd**2 * 16 * (d.x @ d.y)
    draws = result.sample_posterior(draws=1000, chains=4, warmup=200, seed=71)
    assert isinstance(draws, af.Draws) and draws.method == "posterior"
    assert draws.samples.a.mean() == pytest.approx(mean, abs=0.12 * sd)
    assert draws.samples.a.std() == pytest.approx(sd, rel=0.10)
    assert draws.intervals().loc["a", "upper"] == pytest.approx(mean + 1.96 * sd, abs=0.25 * sd)
    assert draws.diagnostics["rhat"]["a"] < 1.03
    assert draws.diagnostics["ess_bulk"]["a"] > 200
    assert draws.diagnostics["ess_tail"]["a"] > 200
    assert draws.samples.index.names == ["chain", "draw"]
    assert (draws.samples.intrinsic_scatter == 0).all()
    new = {"x": [2.5]}
    assert draws.predictive_interval(new).upper[0] == pytest.approx(
        2.5 * draws.intervals().loc["a", "upper"]
    )
    pred = draws.predictive_interval(new, {"y": 0.2})
    expected = 2.5 * mean + 1.96 * np.hypot(2.5 * sd, 0.2)
    assert pred.upper[0] == pytest.approx(expected, abs=0.04)
    # A split-normal measurement is a distribution of true minus observed.
    skew = draws.predictive_interval({"x": [0]}, {"y": (0.1, 1.0)})
    assert -0.75 < skew["median"][0] < -0.48


def test_sampler_correlation_jacobian_and_population_coordinates():
    d = data().assign(v=lambda t: np.sin(5 * t.x))
    result = af.fit("a*x+b*v", d, {"x": 0.02, "v": 0.04}, statistics=False)
    problem = Problem(result._engine)
    z = result.coordinates.copy()
    z[-1] = 0.7
    jac = -1.5 * np.log1p(z[-1] ** 2)
    assert _log_density(problem, z) == pytest.approx(
        -float(problem.objective(tensor(z), True).detach()) + jac
    )
    draws = result.sample_posterior(12, chains=2, warmup=5)
    assert "population_corr[v,x]" in draws.samples
    assert draws.diagnostics["warnings"]
    assert (
        np.isfinite(
            draws.predictive_interval(
                {"x": [1], "v": [0]},
                {"x": 0.1, "v": 0.08, "y": 0.1},
                correlations={("x", "y"): -0.3},
            )
        )
        .all()
        .all()
    )


def test_constraints_and_split_measurement_bootstrap():
    d = data().assign(x=lambda t: t.x + 1)
    d.loc[0, "x"] = -0.01
    r = af.fit(
        "a + b*sqrt(x)",
        d,
        {"x": (0.04, 0.08)},
        constraints={"x": (0, 2)},
        integration="quadrature",
        samples=64,
        statistics=False,
    )
    draws = r.bootstrap(6)
    new = pd.DataFrame({"x": [-0.1, 0.5], "x_std": [0.08, 0]})
    a = draws.predictive_interval(new, kind="signal")
    b = draws.predictive_interval(new.assign(y=-20.0), kind="signal")
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(a).all().all()


def test_bounds_reproducibility_and_plots():
    r = af.fit("a*x", data(), bounds={"a": (0.0, 1.21)}, statistics=False)
    a = r.sample_posterior(24, warmup=18, chains=2, seed=1)
    b = r.sample_posterior(24, warmup=18, chains=2, seed=1)
    pd.testing.assert_frame_equal(a.samples, b.samples)
    assert a.samples.a.between(0, 1.21).all()
    with pytest.raises(ValueError, match="chains"):
        r.sample_posterior(chains=1)
    with pytest.raises(ValueError, match="MAP"):
        af.fit("a*x", data(), estimator="ml", statistics=False).sample_posterior()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = a.plot("a")
    assert len(ax.lines) == 2
    plt.close(ax.figure)


def test_rank_diagnostics_detect_mixing_failures():
    x = np.random.default_rng(12).normal(size=(4, 2000))
    rhat, bulk, tail = _diagnose(x)
    assert rhat < 1.01 and min(bulk, tail) > 4000
    x[0] *= 10  # Equal location, unequal scale. Folded R-hat should catch this.
    assert _diagnose(x)[0] > 1.1
    x[1] += 15
    rhat, bulk, _ = _diagnose(x)
    assert rhat > 1.2 and bulk < 100
    assert _diagnose(np.ones_like(x)) == (np.inf, 0.0, 0.0)


@pytest.mark.parametrize("bounded", [False, True])
def test_correlated_predictive_draws_against_analytic_moments(bounded):
    # Independent derivation for a known linear response at one noisy input.
    constraints = {"x": (-1, 1)} if bounded else None
    fit = af.fit(
        "1.2*x",
        data(),
        {"x": 0.04, "y": 0.1},
        constraints=constraints,
        fixed_scatter=0.15,
        statistics=False,
    )
    m = fit._engine
    x, sx, sy, rho = 1.25, 0.3, 0.25, -0.7
    v = fit.population_covariance.loc["x", "x"]
    mu = fit.population_mean["x"]
    post_v = 1 / (1 / v + 1 / sx**2)
    post_mu = post_v * (mu / v + x / sx**2)
    if bounded:
        sd = np.sqrt(post_v)
        post_mu, post_v = truncnorm.stats(
            (-1 - post_mu) / sd, (1 - post_mu) / sd, loc=post_mu, scale=sd, moments="mv"
        )
    beta = rho * sy / sx
    mean = 1.2 * post_mu + beta * (x - post_mu)
    variance = (1.2 - beta) ** 2 * post_v + 0.15**2 + sy**2 * (1 - rho**2)
    obs = Observations.read(
        {"x": np.full(20000, x)},
        ("x",),
        "y",
        errors={"x": sx, "y": sy},
        correlations={("x", "y"): rho},
        prediction=True,
        active=m.data.active,
    )
    pred = Regression(m.formula, obs, m.options, training=m)
    y = _predict_one(pred, fit._args, "measured", np.random.default_rng(709))
    assert np.mean(y) == pytest.approx(mean, abs=0.03 * np.sqrt(variance))
    assert np.var(y) == pytest.approx(variance, rel=0.04)


def test_custom_scatter_prior_against_one_dimensional_integral():
    from scipy.integrate import quad
    from scipy.stats import halfnorm, norm

    # A zero-mean model, known response noise and a half-normal prior on physical s.
    y = np.array([-0.2, -0.1, 0.1, 0.3, 0.4])
    prior = af.Prior(lambda s: -0.5 * (s / 0.3) ** 2 + np.log(np.sqrt(2 / np.pi) / 0.3))
    fit = af.fit("0", {"y": y}, {"y": 0.1}, scatter_prior=prior, statistics=False)

    def density(s):
        return halfnorm.pdf(s, scale=0.3) * np.prod(norm.pdf(y, scale=np.hypot(s, 0.1)))

    mean = quad(lambda s: s * density(s), 0, np.inf)[0] / quad(density, 0, np.inf)[0]
    draws = fit.sample_posterior(1000, warmup=200, chains=4, seed=66)
    assert draws.samples.intrinsic_scatter.mean() == pytest.approx(mean, abs=0.012)


def test_failed_refits_remain_visible(monkeypatch):
    result = af.fit("a*x", data(), statistics=False)
    refit = result.model._fit
    calls = iter([True, False, False, True])

    def intermittent(*args):
        if next(calls):
            raise ValueError("simulated failed refit")
        return refit(*args)

    monkeypatch.setattr(result.model, "_fit", intermittent)
    draws = result.bootstrap(4)
    assert draws.samples.index.tolist() == [1, 2]
    assert set(draws.diagnostics["failures"]) == {0, 3}
    assert draws.diagnostics["warnings"]
