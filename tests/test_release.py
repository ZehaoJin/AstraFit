import numpy as np
import pandas as pd
import pytest
import torch

import astrafit as af


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.version.cuda or not torch.cuda.is_available(), reason="NVIDIA CUDA required"
    )),
])
def test_pipeline_with_recovery_and_selection(tmp_path, device):
    rng = np.random.default_rng(320)
    x = rng.normal(size=64)
    data = af.from_arrays(x, 1.1 * x + 0.6 * x * x + rng.normal(0, 0.15, len(x)), y_err=0.05)
    models = af.EquationLibrary({"linear": "a*x0", "curve": "a*x0+b*x0**2"})
    config = dict(n_jobs=2, checkpoint=tmp_path, scatter_median=0.15, device=device)
    first = models.fit(data, **config)
    assert first.rank("bic").iloc[0].id == "curve"
    resumed = models.fit(data, **config)
    assert resumed.resumed == ["linear", "curve"]
    nested = models.nested_validate(data, folds=3, inner_folds=2, **config)
    assert all(fit._engine.device.type == device for fit in nested.fits.values())
    assert nested.stability.loc[models.models["curve"].equation, "wins"] == 3
    assert (nested.selections.id == "curve").all()
    assert nested.metrics["rmse"] < 0.25
    r = resumed["curve"]
    draws = r.sample_posterior(draws=40, warmup=20, chains=2)
    assert draws.diagnostics["warnings"]
    future = draws.predictive_interval({"x0": [0, 1]}, errors={"y": 0.05})
    assert (future.lower < future.upper).all()
    assert len(r.bootstrap(5).samples) == 5


def test_generator_constraints_and_edge_derivative():
    data = dict(x=[0.0, 0.2, 0.5, 0.7, 0.9], y=[0, 0.4, 0.7, 0.8, 1], x_std=[0, 0.1, 0.1, 0.1, 0.1])
    with pytest.raises(ValueError, match="quadrature"):
        af.fit("sqrt(x)", data, constraints={"x": (0, 1)})
    r = af.fit(
        "sqrt(x)",
        data,
        constraints=(b for b in [af.Bound("x", 0, 1)]),
        integration="quadrature",
        fixed_scatter=0.1,
        samples=128,
    )
    assert r.converged and r.latent_means.x[0] == 0.0


def test_scalable_coefficient_diagnostics():
    x = np.linspace(-1, 1, 2049)
    r = af.fit("a+b*x", dict(x=x, y=0.3 + 2 * x + 0.2 * np.sin(40 * x)), statistics=False)
    assert r.converged and r.diagnostics["coefficient_rank"] == 2
    assert r.diagnostics["coefficient_condition"] == pytest.approx(1.0)


def test_out_of_domain_proposal_does_not_abort_sampling():
    x = np.linspace(0.05, 1.0, 12)
    fit = af.fit(
        "sqrt(x-c)",
        dict(x=x, y=np.sqrt(x)),
        errors={"x": 0.001},
        initial={"c": 0.0},
        fixed_scatter=0.3,
        statistics=False,
    )
    draws = fit.sample_posterior(draws=20, warmup=10, chains=2, seed=42)
    assert (draws.samples.c < x.min()).all()


def test_misaligned_indexed_inputs():
    x = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    data = af.from_arrays(x, x.x)
    wrong = pd.Series([0.1, 0.2, 0.3, 0.4], index=x.index[::-1])
    with pytest.raises(ValueError, match="index"):
        af.from_arrays(x, x.x, y_err=wrong)
    with pytest.raises(ValueError, match="index"):
        af.Model("a*x").cross_validate(data, folds=wrong)
