"""Exercise each CPU reference even on machines without CUDA."""

import numpy as np
import pandas as pd
import pytest
import torch

import astrafit as af
from astrafit.engine import Regression
from astrafit.inference import Problem
from benchmarks import device as benchmark


CUDA = pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(), reason="Requires NVIDIA CUDA"
)
EQUATION = "a + b*x + c*sqrt(z)"
OPTIONS = dict(
    bounds={"b": (0, 2)},
    constraints={"z": (0, 1)},
    correlations={("x", "y"): "rho"},
    samples=64,
    integration="quadrature",
    statistics=False,
)


@pytest.fixture(scope="module", autouse=True)
def small_matrices():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def _data():
    rng = np.random.default_rng(729)
    n = 48
    x = rng.normal(size=n)
    z = rng.uniform(0.03, 0.97, size=n)
    z[0] = 0.02
    y = 0.6 + 1.2 * x + 0.8 * np.sqrt(z) + rng.normal(0, 0.16, n)
    measured = z + rng.normal(0, 0.06, n)
    measured[0] = -0.025
    split = np.arange(n) % 3 == 0
    return pd.DataFrame(
        dict(
            x=x + rng.normal(0, 0.04, n),
            x_std=0.04,
            z=measured,
            z_std_minus=0.04,
            z_std_plus=0.08,
            y=y,
            y_std_minus=0.06,
            y_std_plus=np.where(split, 0.1, 0.06),
            rho=np.where(split, 0.0, -0.25),
        )
    )


def _objective(device, point=None):
    model = af.Model(EQUATION)
    engine = Regression(*model._prepare(_data(), device=device, prefit=False, **OPTIONS))
    problem = Problem(engine)
    start = problem.start()
    z = (start if point is None else point.to(engine.device)).detach().requires_grad_()
    loss = problem.objective(z, regularize=True)
    (gradient,) = torch.autograd.grad(loss, z)
    args, _ = problem.decode(z)
    joint, conditional = engine.evaluate(*args)
    assert engine.device == torch.device(device)
    assert torch.count_nonzero(engine.beta) > 0
    for t in (
        engine.x,
        engine.S,
        engine.anchor,
        *engine.grid,
        *engine.bounds[0],
        start,
        loss,
        gradient,
        joint,
        conditional,
    ):
        assert t.device == engine.device and t.dtype == torch.float64
        assert torch.isfinite(t).all()
    values = torch.cat((loss.reshape(1), gradient, joint, conditional)).detach().cpu()
    return start, values


def test_cpu_objective_gradient():
    point, values = _objective("cpu")
    # Check the reference derivative without using a second autodiff pass.
    engine = Regression(*af.Model(EQUATION)._prepare(_data(), prefit=False, **OPTIONS))
    problem = Problem(engine)
    step = 1e-5
    derivative = []
    for delta in step * torch.eye(len(point), dtype=point.dtype):
        diff = problem.objective(point + delta, True) - problem.objective(point - delta, True)
        derivative.append(float(diff.detach()) / (2 * step))
    np.testing.assert_allclose(values[1 : len(point) + 1], derivative, atol=2e-6, rtol=2e-6)


@CUDA
def test_cuda_objective_and_gradient_at_identical_coordinates():
    point, cpu = _objective("cpu")
    _, gpu = _objective("cuda:0", point)
    torch.testing.assert_close(gpu, cpu, atol=2e-8, rtol=2e-8)


def _check_device(fit, device):
    assert fit.converged, fit.diagnostics
    expected = f"cuda:{torch.cuda.current_device()}" if device == "cuda" else device
    assert fit.device == expected
    assert fit._engine.x.device == torch.device(fit.device)
    assert fit._args[1].device == fit._engine.x.device
    assert fit._args[1].dtype == torch.float64


def nonlinear(device):
    data = _data()
    fit = af.fit(EQUATION, data, device=device, **OPTIONS)
    _check_device(fit, device)
    assert fit.latent_means.z.between(0, 1).all()
    assert fit.scatter_error > 0 and fit.diagnostics["integration_samples"] == 64
    new = data.iloc[:8].drop(columns="y")
    forecast = fit.predict(new, correlations=OPTIONS["correlations"], return_latent=True)
    assert "observed" not in forecast["predictions"]
    assert forecast["predictions"].index.equals(new.index)
    return [
        fit.coordinates,
        fit.log_likelihoods,
        fit.covariance,
        fit.standard_errors,
        fit.population_mean,
        fit.population_covariance,
        fit.check_integration(samples=128),
        forecast["predictions"],
        forecast["latent_means"],
        forecast["latent_sd"],
    ]


def censored_mixture(device):
    # Analytic rows and constrained censored rows take different execution paths.
    x = np.linspace(-1.1, 1.1, 25)
    y = 1.3 * x + 0.18 * np.sin(14 * x)
    status = np.where(y < -1, "upper", np.where(y > 1, "lower", "detected"))
    mixture = af.GaussianMixture(["x"], [0.4, 0.6], [[-0.7], [0.7]], [[[0.2]], [[0.2]]])
    fit = af.fit(
        "a*x",
        dict(x=x, y=y.clip(-1, 1)),
        errors={"x": 0.05, "y": 0.08},
        population=mixture,
        censoring=status,
        robust=(0.1, 4),
        fixed_scatter=0.13,
        constraints={"x": (-1, 1)},
        device=device,
        samples=64,
        statistics=False,
    )
    _check_device(fit, device)
    np.testing.assert_array_equal(fit.predictions.censoring, status)
    assert all(part.device == fit._engine.device for part in fit._engine.parts)
    return [
        fit.coordinates,
        fit.log_likelihoods,
        fit.predictions.measured_sd,
        fit.latent_means,
        fit.latent_sd,
        fit.covariance,
    ]


def bounded_ml(device):
    data = _data()
    fit = af.fit(
        "a + b*x",
        data,
        device=device,
        bounds={"b": (None, 0.85)},
        estimator="ml",
        covariance={("x", "y"): data.rho * data.x_std * data.y_std_minus},
        statistics=False,
    )
    _check_device(fit, device)
    assert fit.coefficients["b"] == pytest.approx(0.85)
    assert fit.diagnostics["boundary"] and np.isnan(fit.scatter_error)
    return [fit.coordinates, fit.predictions, fit.log_likelihoods]


def comparison(device):
    x = np.linspace(-1, 1, 42)
    data = dict(x=x, y=1 + 1.3 * x + 0.7 * x**2 + 0.13 * np.sin(x * 22))
    library = af.EquationLibrary({"line": "a*x+b", "curve": "a*x+b*x**2+c"})
    fits = library.fit(data, {"x": 0.025, "y": 0.05}, device=device, cv=3, strict=True)
    assert not fits.failures and not fits.cv_failures
    values = []
    for fit in fits.fits.values():
        _check_device(fit, device)
        assert len(fit.cv.fits) == 3
        for fold in fit.cv.fits.values():
            _check_device(fold, device)
        values.append(fit.cv.predictions)
    for criterion in ("aic", "bic", "log_evidence", "cv_nll"):
        rank = fits.rank(criterion)
        assert rank.id.tolist() == ["curve", "line"]
        values.append(rank.score)
    return values


def uncertainty(device):
    x = np.linspace(-1, 1, 32)
    data = dict(x=x, y=1.2 * x + 0.12 * np.sin(17 * x))
    fit = af.fit("a*x", data, {"y": 0.1}, device=device, fixed_scatter=0, statistics=False)
    _check_device(fit, device)
    # Short chains exercise device transfers and seeded predictions only.
    bootstrap = fit.bootstrap(n_resamples=4, seed=11)
    assert not bootstrap.diagnostics["failures"]
    posterior = fit.sample_posterior(draws=16, warmup=8, chains=2, seed=13)
    values = []
    for draws in (bootstrap, posterior):
        assert all(args[1].device == fit._engine.device for args in draws._states)
        future = draws.predictive_interval({"x": [0.0, 0.5]}, {"y": 0.07}, seed=22)
        assert (future.lower < future.upper).all()
        values.extend([draws.intervals(), future])
    return values


@pytest.fixture(
    scope="module", params=[nonlinear, censored_mixture, bounded_ml, comparison, uncertainty]
)
def reference(request):
    return request.param, request.param("cpu")


def test_cpu_reference(reference):
    _, outputs = reference
    assert all(np.isfinite(np.asarray(x)).all() for x in outputs)


@CUDA
def test_cuda_fit_matches_cpu(reference):
    scenario, expected = reference
    actual = scenario("cuda")
    # Independent optimization can stop a few steps apart on different devices.
    for gpu, cpu in zip(actual, expected, strict=True):
        np.testing.assert_allclose(gpu, cpu, atol=2e-5, rtol=2e-5, equal_nan=False)


def test_benchmark_cpu_repeats_and_nonfinite_comparison():
    data = benchmark.generate_data(36)
    records, ref = benchmark._measure(data, 32, torch.device("cpu"), 1, 2)
    assert records["passed"] and len(records["repeats"]) == 2
    assert records["median_seconds"] > 0
    broken = dict(ref, intrinsic_scatter=np.array(np.nan))
    assert not benchmark._compare(broken, ref)["passed"]
