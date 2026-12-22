"""Device placement and public, CPU-resident summaries for latent regression."""

import numpy as np
import pytest
import torch

import astrafit as af
from astrafit.inference import Options, Problem


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.version.cuda or not torch.cuda.is_available(),
                reason="NVIDIA CUDA required",
            ),
        ),
    ]
)
def device(request):
    return torch.device(request.param)


def test_device_optimization_and_sampling(device):
    prior_devices = set()

    def normal(a):
        prior_devices.add((a.device, a.dtype))
        return -0.5 * (a.square() + np.log(2 * np.pi))

    x = np.linspace(-1, 1, 30)
    v = np.sin(5 * x)
    y = 1.1 * x + 0.6 * v + 0.1 * np.cos(13 * x)
    data = af.from_arrays(np.c_[x, v], y, names=["x", "v"], X_err=0.03, y_err=0.04)
    opts = dict(priors={"a": af.Prior(normal)}, scatter_median=0.12)
    fit = af.fit("a*x+b*v", data, device=str(device), **opts)
    problem = Problem(fit._engine)
    start = problem.start()
    assert start.device == device and start.dtype == torch.float64
    assert all(i.device == device for i in problem.ij)
    assert fit.converged and np.isfinite(fit.hessian).all()
    assert np.isfinite(fit.covariance).all().all() and np.isfinite(fit.score("log_evidence"))
    post = fit.sample_posterior(12, warmup=5, chains=2, seed=16)
    boot = fit.bootstrap(3, seed=21)
    for draws in (post, boot):
        assert np.isfinite(draws.samples).all().all()
        assert "population_corr[v,x]" in draws.samples
        for coeff, s, mu, cov in draws._states:
            for value in (*coeff, s, mu, cov):
                assert (value.device, value.dtype) == (device, torch.float64)
        pred = draws.predictive_interval(
            {"x": [0.2], "v": [0.7]},
            {"x": 0.03, "v": 0.04, "y": 0.1},
            correlations={("x", "y"): -0.4},
        )
        assert np.isfinite(pred).all().all()
    assert prior_devices == {(device, torch.float64)}
    if device.type == "cuda":
        cpu = af.fit("a*x+b*v", data, **opts)
        np.testing.assert_allclose(fit.coordinates, cpu.coordinates, atol=2e-5, rtol=1e-4)
        np.testing.assert_allclose(fit.covariance, cpu.covariance, atol=1e-6, rtol=1e-3)


def test_device_mixture_predictive_sampling(device):
    x = np.linspace(-1, 1, 20)
    data = af.from_arrays(x, 0.7 * x + 0.1 * np.sin(4 * x), X_err=0.03, y_err=0.04)
    mixture = af.GaussianMixture(
        names=["x0"],
        weights=[0.4, 0.6],
        means=[[-0.5], [0.5]],
        covariances=[[[0.3]], [[0.3]]],
    )
    fit = af.fit(
        "a*x0+b",
        data,
        fixed={"b": 0.0},
        constraints={"x0": (-1, 1)},
        samples=32,
        population=mixture,
        fixed_scatter=0.1,
        robust=(0.05, 3),
        device=str(device),
        statistics=False,
        starts=2,
    )
    post = fit.sample_posterior(8, warmup=3, chains=2)
    assert (post.samples.b == 0).all() and (post.samples.intrinsic_scatter == 0.1).all()
    # One analytic truncated row, one weighted integration row and one exact cell.
    pred = post.predictive_interval(
        {"x0": [1.1, 0.5, 0]}, {"x0": ([0.1, 0.04, 0], [0.1, 0.08, 0]), "y": 0.04}
    )
    assert pred.shape == (3, 3) and np.isfinite(pred).all().all()
    assert np.isfinite(post.predictive_interval({"x0": [0]}, kind="true")).all().all()


def test_device_interpolation_check(device):
    assert Options().device == "cpu"
    with pytest.raises(ValueError, match="interpolation"):
        af.fit(
            "a*x",
            {"x": [1, 2, 3], "y": [2, 4, 1], "y_std": [0, 0, 0.1]},
            prefit=False,
            scatter_prior="half_cauchy",
            device=str(device),
        )
