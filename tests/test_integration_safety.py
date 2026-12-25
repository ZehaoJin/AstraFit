"""Nonlinear approximation, response mass and predictive moment controls."""
import math

import numpy as np
from scipy.integrate import quad
import pytest
import torch

import astrafit as af
from astrafit.engine import Regression
from astrafit.inference import Problem
from astrafit.sampling import _latent


POP = af.GaussianMixture(("x",), [1.0], [[0.0]], [[[1.0]]])
DATA = dict(x=[0.0, 0.0, 0.5, 1.0], y=[0.15, 0.9, 4.0, 7.0])
ERRORS = dict(x=0.7, y=0.1)


def curve(method, **kwargs):
    return af.fit("x**2 + .15", DATA, errors=ERRORS, population=POP,
                  fixed_scatter=.2, integration=method, **kwargs)


def independent_nll(x, y):
    m, sx = x / 1.49, 0.7 / math.sqrt(1.49)
    sy = math.hypot(.2, .1)
    root = math.sqrt(y - .15)

    def integrand(u):
        return math.exp(-.5 * (((u - m) / sx)**2 + ((u*u + .15 - y) / sy)**2))

    mass, err = quad(integrand, -10, 10, points=sorted({-root, 0., root}),
                     epsabs=1.e-14, epsrel=1.e-11, limit=300)
    assert err < 1.e-8 * mass
    return -math.log(mass / (2 * math.pi * sx * sy))


def test_response_concentration_and_independent_normal_grid():
    result = curve("quadrature")
    assert result.diagnostics["min_effective_samples"] == pytest.approx(512)
    assert result.diagnostics["min_response_effective_samples"] < 1.1
    assert result.diagnostics["low_response_rows"] >= 1
    assert any("response effective" in w for w in result.diagnostics["warnings"])
    check = result.check_integration(samples=1024)
    assert (check.low_response_rows >= 1).all()
    assert (check.max_abs_delta_sd > 0).all()

    dense = curve("normal_grid", seed=17)
    reference = [independent_nll(x, y) for x, y in zip(DATA["x"], DATA["y"])]
    assert dense.diagnostics["integration_method"] == "normal_grid"
    np.testing.assert_allclose(dense.predictions.nll, reference, rtol=0, atol=1e-9)
    assert dense.diagnostics["low_response_rows"] == 0
    np.testing.assert_allclose(curve("normal_grid", seed=29).predictions, dense.predictions)
    independent = result.check_integration(integration="normal_grid", samples=512)
    assert len(independent) == 1
    assert independent.nll.iloc[0] == pytest.approx(np.mean(reference), abs=1e-9)
    assert independent.max_abs_delta_nll.iloc[0] == pytest.approx(
        np.max(np.abs(dense.predictions.nll - result.predictions.nll))
    )
    with pytest.raises(ValueError):
        result.check_integration(integration="tangent")

    # New y values only change scores and response diagnostics, never forecasts.
    forecast = dense.predict({"x": DATA["x"]}, errors=ERRORS)
    cols = ["true_mean", "measured_mean", "measured_sd"]
    np.testing.assert_allclose(forecast[cols], dense.predictions[cols])
    np.testing.assert_allclose(forecast.true_mean, (np.array(DATA["x"])/1.49)**2 + .49/1.49 + .15)
    assert (forecast.response_ess == 0).all()


def test_tangent_warning_even_for_small_local_discrepancy():
    result = af.fit("x + .0001*x**2", DATA, errors=ERRORS, population=POP, fixed_scatter=.2)
    assert result.diagnostics["integration_method"] == "tangent"
    assert result.diagnostics["max_tangent_error"] < .25
    assert any("tangent" in w.lower() for w in result.diagnostics["warnings"])
    line = af.fit("x", DATA, errors=ERRORS, population=POP, fixed_scatter=.2,
                  integration="normal_grid")
    assert line.diagnostics["integration_method"] == "analytic"
    assert line.diagnostics["min_response_effective_samples"] is None
    assert not line.diagnostics["warnings"]


def test_tail_bound_when_response_mass_may_lie_outside_normal_grid():
    data = dict(x=[0., 0.], y=[0., 150.])
    fit = af.fit("x**2", data, errors=ERRORS, population=POP,
                 fixed_scatter=.2, integration="normal_grid")
    assert fit.diagnostics["grid_tail_risk_rows"] == 1
    np.testing.assert_array_equal(fit.predictions.grid_tail_risk, [0, 1])
    assert any("tail bound" in w for w in fit.diagnostics["warnings"])


@pytest.mark.parametrize("equation", ["1/x", "x**-1"])
def test_pole_at_boundary_and_positive_separation(equation):
    def inverse(lo):
        return af.fit(
            equation, dict(x=[0., 1.], y=[2., 2.]), errors={"x": [1., 0.], "y": .1},
            fixed_scatter=.2, population=POP, integration="quadrature", constraints={"x": (lo, None)}
        )
    risky = inverse(0.)
    assert risky.diagnostics["moment_risk_rows"] == 1
    assert any("predictive moments" in w.lower() for w in risky.diagnostics["warnings"])
    np.testing.assert_array_equal(risky.predictions.moment_risk, [1, 0])
    assert np.isfinite(risky.predictions.nll).all()
    fields = ["true_mean", "measured_mean", "measured_sd"]
    assert risky.predictions[fields].iloc[0].isna().all()
    assert np.isfinite(risky.predictions[fields].iloc[1]).all()
    assert np.isfinite(risky.stats["nll"])
    assert all(math.isnan(risky.stats[k]) for k in ("rmse", "wrmse", "coverage", "bias"))
    safe = inverse(.5)
    assert safe.diagnostics["moment_risk_rows"] == 0
    assert np.isfinite(safe.predictions[fields]).all().all()


def test_normal_grid_draws_are_continuous_conditionals():
    engine = curve("normal_grid", samples=64)._engine
    _, means, covs = engine.mixture
    _, center, variance = engine.gaussian(means[0], covs[0])
    z = np.random.default_rng(27).normal(size=(engine.n, 1))
    expected = center.numpy() + z * variance[:, 0].sqrt().numpy()
    draw = _latent(engine, means[0], covs[0], np.random.default_rng(27))
    np.testing.assert_allclose(draw.cpu().numpy(), expected)


def test_integration_checkpoint_round_trip(tmp_path):
    models = af.EquationLibrary({"curve": "x**2 + .15"})
    opts = dict(errors=ERRORS, population=POP, fixed_scatter=.2, checkpoint=tmp_path, strict=True)
    for method in ("normal_grid", "quadrature"):
        initial = models.fit(DATA, integration=method, **opts)
        assert not initial.resumed
        replay = models.fit(DATA, integration=method, **opts)
        assert replay.resumed == ["curve"]
        first, second = initial["curve"], replay["curve"]
        np.testing.assert_allclose(first.predictions, second.predictions)
        for key in ("warnings", "min_response_effective_samples", "low_response_rows",
                    "moment_risk_rows", "grid_tail_risk_rows", "integration_method"):
            assert first.diagnostics[key] == second.diagnostics[key]


def test_response_guard_across_components_and_parts():
    # The first component has a broad predictor distribution. The final one
    # is very narrow and far from the response-compatible region.
    mixture = af.GaussianMixture(["x"], [.5, .5], [[2.6], [0.]], [[[.001]], [[1.]]])
    fit = af.fit("x**2 + .15", DATA, errors=ERRORS, population=mixture, fixed_scatter=.2,
                 integration="quadrature", robust=(.1, 6))
    assert fit.predictions.response_ess.iloc[-1] < 1.1
    frame = dict(x=[.1, .5, .9], y=[.1, 1., 1.5], x_std_minus=[.1, .4, 0.], x_std_plus=[.1, .9, 0.])
    mixed = af.fit("x", frame, population=POP, fixed_scatter=.2)
    assert mixed.diagnostics["integration_method"] == "analytic+quadrature"
    np.testing.assert_array_equal(mixed.predictions.response_ess > 0, [False, True, False])


@pytest.mark.parametrize("kwargs", [
    dict(samples=32), dict(samples=100),
    dict(constraints={"x": (-1, 2)}), dict(exclude={"x": [(-.5, .5)]}),
    dict(domain=lambda v: v["x"] > 0),
])
def test_normal_grid_restricts_unsupported_rules(kwargs):
    with pytest.raises(ValueError, match="normal_grid"):
        curve("normal_grid", **kwargs)


def test_normal_grid_requires_one_symmetric_noisy_predictor():
    with pytest.raises(ValueError, match="normal_grid"):
        af.fit("x*x", DATA, {"x": (.1, .2)}, integration="normal_grid")
    with pytest.raises(ValueError, match="normal_grid"):
        af.fit("x*x", DATA, integration="normal_grid")
    with pytest.raises(ValueError, match="normal_grid"):
        af.fit("x*z", dict(DATA, z=DATA["x"]), {"x": .1, "z": .2}, integration="normal_grid")


def test_normal_grid_correlated_errors_and_exact_cells_gradients():
    inputs = af.Model("a + b*x**2")._prepare(
        DATA, {"x": [.7, 0., .7, .7], "y": .1},
        correlations={("x", "y"): [.4, 0., .4, .4]},
        fixed_scatter=.3, integration="normal_grid", samples=128, prefit=False,
    )
    engine = Regression(*inputs)
    pr = Problem(engine)
    point = pr.start().requires_grad_()
    objective = lambda z: pr.objective(z, True)
    assert torch.autograd.gradcheck(objective, point, atol=2e-5)
    assert torch.autograd.gradgradcheck(objective, point, atol=5e-5)
    assert torch.isfinite(torch.autograd.functional.hessian(objective, point, vectorize=True)).all()
