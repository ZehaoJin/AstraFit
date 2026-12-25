"""Response-aware integration compared with independent scalar quadrature."""

import math
import numpy as np
import pytest
from scipy.integrate import quad
import torch

import astrafit as af
from astrafit.engine import Regression
from astrafit.inference import Problem
from astrafit.sampling import _latent


POP = af.GaussianMixture(["x"], [1.], [[0.]], [[[1.]]])
ROWS = dict(x=[0., 0., .5, 1.], y=[.15, .9, 4., 7.])


def curve(method="adaptive", *, samples=512, scatter=.03, error=.02, rows=ROWS):
    return af.fit("x**2", rows, {"x": .7, "y": error}, fixed_scatter=scatter,
                  population=POP, integration=method, samples=samples)


def independent(x, y, scatter, error):
    # Place scalar integration breakpoints around BOTH roots, measured
    # in units of the local width of the response peak.
    m, sx = x/1.49, .7/math.sqrt(1.49)
    scale = math.hypot(scatter, error)
    root = math.sqrt(y)
    width = scale/(root+math.sqrt(scale))
    points = sorted({r + k * width for r in (-root, root) for k in (-12, -6, 0, 6, 12)})

    def f(u):
        return math.exp(-.5*((u-m)/sx)**2 - .5*((u*u-y)/scale)**2) / (2*math.pi*sx*scale)

    p, err = quad(f, -12, 12, epsabs=1e-15, epsrel=1e-10, points=points)
    assert err < 1e-8*p
    return -math.log(p)


@pytest.mark.parametrize("scatter,error", [(.03, .02), (1e-4, 1e-4)])
def test_adaptive_narrow_response_and_comparison(scatter, error):
    expected = [independent(x, y, scatter, error) for x, y in zip(ROWS["x"], ROWS["y"])]
    fit = curve(scatter=scatter, error=error)
    d = fit.diagnostics
    assert d["integration_method"] == "adaptive" and not d["adaptive_limit_rows"]
    assert d["max_adaptive_log_error"] <= 1e-10
    assert d["max_adaptive_nodes"] > 512 and fit.predictions.adaptive_nodes.nunique() > 1
    np.testing.assert_allclose(fit.predictions.nll, expected, rtol=0, atol=1e-8)
    base = curve("normal_grid", scatter=scatter, error=error)
    assert abs(base.predictions.nll.iloc[-1] - expected[-1]) > .1
    check = base.check_integration(integration="adaptive", samples=512)
    assert len(check) == 1 and check.adaptive_limit_rows.iloc[0] == 0
    assert check.nll.iloc[0] == pytest.approx(np.mean(expected), abs=1.e-8)


def test_no_response_leakage_or_batch_dependence():
    a = curve()
    b = curve(rows=dict(x=ROWS["x"], y=[.15,0.,0.,.5]))
    forecast = a.predict({"x": ROWS["x"]}, errors={"x": .7, "y": .02})
    assert a.predictions.nll.iloc[0] == pytest.approx(b.predictions.nll.iloc[0], abs=1e-12)
    for field in ("true_mean", "measured_mean", "measured_sd"):
        np.testing.assert_array_equal(a.predictions[field], b.predictions[field])
        np.testing.assert_array_equal(a.predictions[field], forecast[field])
    np.testing.assert_allclose(forecast.true_mean, (np.array(ROWS["x"])/1.49)**2 + .49/1.49)
    assert (forecast.response_ess == 0).all()
    engine = a._engine
    _, m, cov = engine.mixture
    _, mu, v = engine.gaussian(m[0], cov[0])
    x = _latent(engine, m[0], cov[0], np.random.default_rng(7))
    ref = mu.numpy()+np.random.default_rng(7).normal(size=(len(mu),1))*v[:,0].sqrt().numpy()
    np.testing.assert_allclose(x.numpy(), ref)


def test_derivatives_correlations_and_exact_rows():
    inputs = af.Model("a+b*x**2")._prepare(
        ROWS, {"x": [.7, 0., .7, .7], "y": .06},
        correlations={("x", "y"): [.4, 0., .4, .4]},
        integration="adaptive", samples=64, prefit=False, scatter_median=.12,
    )
    model = Regression(*inputs)
    problem = Problem(model)
    point = problem.start().requires_grad_()
    objective = lambda z: problem.objective(z, True)
    assert torch.autograd.gradcheck(objective, point, atol=2e-5)
    assert torch.autograd.gradgradcheck(objective, point, atol=5e-5)
    assert torch.isfinite(torch.autograd.functional.hessian(objective, point, vectorize=True)).all()
    args = problem.decode(point)[0]
    report = model.evaluate(*args, report=True)[2]["predictions"]
    assert report.response_ess.iloc[1] == report.adaptive_nodes.iloc[1] == 0


def test_free_parameter_refit_against_dense_grid():
    rng = np.random.default_rng(404)
    x = rng.normal(size=50)
    rows = dict(x=x+.4*rng.normal(size=len(x)), y=x*x+.15+.2*rng.normal(size=len(x)),
                x_std=.4, y_std=.1)
    a = af.fit("a+b*x**2", rows, integration="adaptive", samples=64)
    b = af.fit("a+b*x**2", rows, integration="normal_grid", samples=4096)
    assert a.converged and b.converged
    assert a.coefficients == pytest.approx(b.coefficients, abs=1e-5)
    assert a.intrinsic_scatter == pytest.approx(b.intrinsic_scatter, abs=1e-5)
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-5)
    assert a.stats["log_evidence"] == pytest.approx(b.stats["log_evidence"], abs=1e-4)


def test_refinement_and_tail_warnings_are_visible():
    unresolved = curve(samples=64, error=1e-10, scatter=1e-10)
    assert unresolved.diagnostics["adaptive_limit_rows"] > 0
    assert any("refinement limit" in w for w in unresolved.diagnostics["warnings"])
    extreme = curve(rows=dict(x=[0.,0.], y=[0.,150.]))
    assert extreme.diagnostics["grid_tail_risk_rows"] == 1


def test_censored_and_split_measurements_in_robust_mixture():
    pop = af.GaussianMixture(["x"], [.4, .6], [[-1.], [1.]], [[[.8]], [[.4]]])
    rows = dict(ROWS, status=["detected", "upper", "lower", "detected"],
                y_std_minus=[.1, .1, .1, .2], y_std_plus=[.2, .1, .1, .1])
    kwargs = dict(errors={"x": .7}, fixed_scatter=.3, population=pop,
                  robust=(.03, 4), censoring="status")
    a = af.fit("x**2", rows, integration="adaptive", **kwargs)
    b = af.fit("x**2", rows, integration="normal_grid", samples=4096, **kwargs)
    np.testing.assert_allclose(a.predictions.nll, b.predictions.nll, atol=1e-9)
    assert a.diagnostics["adaptive_limit_rows"] == 0


def test_analytic_linear_and_unsupported_controls():
    linear = af.fit("x", ROWS, {"x": .7, "y": .1}, fixed_scatter=.3,
                    population=POP, integration="adaptive")
    assert linear.diagnostics["integration_method"] == "analytic"
    for opts in (dict(samples=63), dict(samples=96), dict(constraints={"x": (0, None)})):
        with pytest.raises(ValueError, match="adaptive"):
            af.fit("x**2", ROWS, {"x": .7}, integration="adaptive", **opts)
    with pytest.raises(ValueError, match="adaptive"):
        af.fit("x*x", ROWS, {"x": (.1,.2)}, integration="adaptive")
    with pytest.raises(ValueError, match="adaptive"):
        af.fit("x*z", dict(ROWS, z=ROWS["x"]), {"x": .1,"z": .2}, integration="adaptive")


def test_adaptive_posterior_with_mirrored_modes_and_calibrated_scatter():
    x = np.linspace(-1.3, 1.3, 16)
    fit = af.fit("a**2*x**2", dict(x=x, y=x*x + .08*(-1.)**np.arange(len(x))),
                 errors={"x": .03, "y": .1}, population=POP, integration="adaptive",
                 samples=64, statistics=False, **af.calibrate_scatter(.2))
    draws = fit.sample_posterior(12, chains=2, warmup=4, seed=8, sampler="multimodal")
    assert fit.converged and fit.diagnostics["adaptive_limit_rows"] == 0
    assert len(draws.diagnostics["mode_centers"]) == 2
    assert draws.samples.a.min() < 0 < draws.samples.a.max()
    assert (draws.samples.intrinsic_scatter > 0).all()
    assert not draws.diagnostics["converged"]  # Deliberately short smoke test.
    fit.diagnostics["adaptive_limit_rows"] = 1
    short = fit.sample_posterior(8, chains=2, warmup=0)
    assert any("Unresolved adaptive" in w for w in short.diagnostics["warnings"])
