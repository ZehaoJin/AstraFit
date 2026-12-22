"""Device requests, CPU defaults and checkpoint isolation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import astrafit as af
from astrafit.data import resolve_device


def data():
    x = np.linspace(-1, 1, 24)
    return dict(x=x, y=0.35 + 1.6 * x + 0.15 * np.sin(18 * x))


def test_default_cpu_does_not_probe_cuda(monkeypatch):
    def unexpected():
        pytest.fail("CPU fits must work without probing the CUDA runtime")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected)
    args = dict(statistics=False, starts=2, seed=37)
    default = af.general_fit("a+b*x", data(), **args)
    explicit = af.Model("a+b*x").fit(data(), device=torch.device("cpu"), **args)
    assert default.device == explicit.diagnostics["device"] == "cpu"
    assert default._engine.x.dtype == torch.float64
    np.testing.assert_array_equal(default.coordinates, explicit.coordinates)
    assert default.converged and explicit.converged


@pytest.mark.parametrize("bad", ["auto", "mps", "rocm", "cpu:1", "cuda:-1", "cuda:", 0, None])
def test_bad_device(bad):
    with pytest.raises(ValueError, match="device"):
        af.fit("a*x", data(), device=bad)


def test_unavailable_device_fails_before_fitting(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        af.fit("a*x", data(), device="cuda")
    with pytest.raises(RuntimeError, match="CUDA requested"):
        af.EquationLibrary({"line": "a*x"}).fit(data(), device="cuda:0", checkpoint=tmp_path)
    assert not list(tmp_path.iterdir())


def test_unindexed_cuda_is_resolved_without_changing_current_device(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert str(resolve_device("cuda")) == "cuda:1"
    assert str(resolve_device(torch.device("cuda:0"))) == "cuda:0"
    with pytest.raises(ValueError, match="index"):
        resolve_device("cuda:2")
    with pytest.raises(ValueError, match="index"):
        resolve_device("cuda:256")


@pytest.mark.skipif(not torch.version.cuda or not torch.cuda.is_available(), reason="Requires NVIDIA CUDA")
def test_cuda_checkpoint_resume_and_sensitivity(tmp_path):
    library = af.EquationLibrary({"line": "a+b*x"})
    kw = dict(statistics=False, checkpoint=tmp_path, strict=True, starts=2)
    cpu = library.fit(data(), device="cpu", **kw)
    gpu = library.fit(data(), device="cuda", **kw)
    assert not gpu.resumed and len(list(tmp_path.glob("*.json"))) == 2
    restored = library.fit(data(), device=gpu["line"].device, **kw)
    assert restored.resumed == ["line"]
    r = restored["line"]
    assert r._engine.x.is_cuda and r._args[1].is_cuda
    np.testing.assert_allclose(r.coordinates, cpu["line"].coordinates, atol=2e-5, rtol=2e-5)
    np.testing.assert_array_equal(r.coordinates, gpu["line"].coordinates)
    assert r.sensitivity({"alternative": {"scatter_prior": "half_cauchy"}}).converged.all()


@pytest.mark.skipif(not torch.version.cuda or not torch.cuda.is_available(), reason="Requires NVIDIA CUDA")
def test_cuda_reproduces_worked_notebook_with_auxiliary_fits():
    csv = Path(__file__).resolve().parents[1] / "examples" / "synthetic_data.csv"
    fit = af.fit(
        "(a + b*x_1) * exp(-c*x_2**2) + d*x_3",
        pd.read_csv(csv),
        constraints={"x_3": (0, 1)},
        bounds={"c": (0, None)},
        integration="quadrature",
        device="cuda",
    )
    assert fit.converged and fit._engine.x.is_cuda
    assert fit.intrinsic_scatter == pytest.approx(0.10972236, abs=2e-5)
    assert fit.scatter_error == pytest.approx(0.01499451, abs=2e-5)
    assert fit.score("bic") == pytest.approx(-84.629502, abs=2e-4)
    assert fit.score("log_evidence") == pytest.approx(30.5605, abs=2e-3)
