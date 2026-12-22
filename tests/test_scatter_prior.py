"""Recovery checks for the optional physical half-Cauchy scatter prior."""

import math

import numpy as np
import pytest
from scipy.stats import halfcauchy
import torch

import astrafit as af
from astrafit.inference import Problem
from benchmarks import linear_reference as reference
from benchmarks.simulate import linear


@pytest.mark.parametrize("median", [0.025, 0.4, 4.0])
def test_normalized_log_measure_and_evidence(median):
    data = linear(8, n=40, scatter=0.02).data
    r = af.fit("a+b*x", data, scatter_prior="half_cauchy", scatter_median=median)
    equivalent = af.Prior(
        lambda s: math.log(2 / (math.pi * median)) - torch.log1p((s / median) ** 2)
    )
    custom = af.fit("a+b*x", data, scatter_prior=equivalent, scatter_median=median)
    assert r.converged and r.diagnostics["scatter_prior"] == "half_cauchy"
    assert r.stats["log_evidence"] == pytest.approx(custom.stats["log_evidence"], abs=1e-6)
    assert r.intrinsic_scatter == pytest.approx(custom.intrinsic_scatter, rel=1e-5)
    simple = af.fit("x", data, scatter_prior="half_cauchy", scatter_median=median)
    problem = Problem(simple._engine)
    for log_ratio in (-20, -3, 0, 1, 20):
        z = torch.tensor([math.log(median) + log_ratio], dtype=torch.float64)
        expected = halfcauchy.logpdf(float(z[0].exp()), scale=median) + float(z[0])
        assert float(-problem.prior_cost(z, 0.0)) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("seed", [0, 11, 34, 55])
def test_agrees_with_profile_likelihood_and_curvature(seed):
    data = linear(seed, n=40, scatter=0.02).data
    expected = reference.reference(data.x, data.y, {"hc": reference.half_t(0.4, df=1)})["hc"]
    r = af.fit("a+b*x", data, scatter_prior="half_cauchy", statistics=False)
    assert r.intrinsic_scatter == pytest.approx(expected.mode[0], abs=1e-6)
    assert r.scatter_error == pytest.approx(expected.local_se[0], abs=1e-6)


def test_explicit_legacy_sensitivity_and_cv(tmp_path):
    data = linear(6, n=40, scatter=0.02).data
    r = af.fit("a+b*x", data, statistics=False)
    explicit = af.fit("a+b*x", data, scatter_prior="lognormal", statistics=False)
    np.testing.assert_array_equal(r.coordinates, explicit.coordinates)
    assert r.diagnostics["scatter_prior"] == "lognormal"
    lib = af.EquationLibrary({"line": "a+b*x"})
    opts = dict(statistics=False, checkpoint=tmp_path, scatter_prior="half_cauchy")
    fit = lib.fit(data, **opts)["line"]
    resumed = lib.fit(data, **opts)
    assert resumed.resumed == ["line"]
    assert lib.fit(data, **dict(opts, scatter_prior="lognormal")).resumed == []
    assert all(
        f.diagnostics["scatter_prior"] == "half_cauchy" for f in fit.cross_validate(2).fits.values()
    )
    table = fit.sensitivity(
        {"legacy": {"scatter_prior": "lognormal"}, "zero": {"fixed_scatter": 0}}
    )
    assert table.intrinsic_scatter.legacy == pytest.approx(r.intrinsic_scatter)
    assert table.intrinsic_scatter.zero == 0


def test_half_cauchy_invalid_combinations_and_exact_boundary():
    data = linear(8, n=40, scatter=0.2).data
    for options in (
        dict(scatter_prior="flat"),
        dict(scatter_prior="half_cauchy", scatter_log_sd=2),
        dict(scatter_prior="half_cauchy", fixed_scatter=0.1),
    ):
        with pytest.raises(ValueError):
            af.fit("x", data, **options)
    with pytest.raises(ValueError, match="interpolation"):
        af.fit("x", {"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]}, scatter_prior="half_cauchy")
    exact = af.fit("x", data, {"y": 0.0}, scatter_prior="half_cauchy", statistics=False)
    assert any("interpolate" in w for w in exact.diagnostics["warnings"])


@pytest.mark.parametrize("tail", [[2.0, 3.0], [2.5, 3.1]])
def test_exact_interpolation_detected_even_when_local_mode_is_interior(tail):
    data = dict(x=[1., 2., 3.], y=[1., *tail], y_std=[0., .1, .1])
    # The exact row contributes 1/s. Both other likelihoods are positive at s=0.
    with pytest.raises(ValueError, match="interpolation"):
        af.fit("x", data, scatter_prior="half_cauchy")
    with pytest.raises(ValueError, match="interpolation"):
        af.fit("x", data, estimator="ml", statistics=False)
    for scale in (.04, .4, 4.):
        fit = af.fit("x", data, scatter_median=scale)
        assert fit.converged and np.isfinite(fit.stats["log_evidence"])
        assert np.isnan(fit.stats["aic"]) and np.isnan(fit.stats["bic"])
        assert any("interpolation" in w for w in fit.diagnostics["warnings"])


def test_interpolation_uses_only_exact_detections_and_respects_bounds():
    data = dict(x=[1., 2., 3., 4.], y=[2., 4., 6., 1.], y_std=[0., 0., 0., .2])
    with pytest.raises(ValueError, match="interpolation"):
        af.fit("b*x", data, scatter_prior="half_cauchy", prefit=False)
    constrained = af.fit("b*x", data, scatter_prior="half_cauchy", bounds={"b": (0, 1)})
    assert np.isfinite(constrained.stats["aic"])
    fixed = af.fit("b*x", data, fixed_scatter=.3)
    assert np.isfinite(fixed.stats["bic"])


def test_exact_limit_is_not_a_density_at_zero():
    data = dict(x=[1., 2., 3.], y=[1., 2.5, 3.1], y_std=[0., .1, .1])
    r = af.fit("x", data, scatter_prior="half_cauchy",
               censoring=["upper", "detected", "detected"])
    assert r.converged and np.isfinite(r.stats["bic"])
    assert not any("interpolat" in w for w in r.diagnostics["warnings"])


def test_noisy_predictor_with_zero_effect_on_exact_response():
    data = dict(x=[0., 1., 2.], z=[1., 1., 1.2], z_std=[.03] * 3,
                y=[0., 1.5, 2.5], y_std=[0., .1, .1])
    # The first row has no propagated variance because x=0 exactly.
    with pytest.raises(ValueError, match="interpolation"):
        af.fit("x*z", data, scatter_prior="half_cauchy")
    assert np.isnan(af.fit("x*z", data).stats["bic"])
    # A nonzero slope means the response density stays finite.
    data.update(x=[1., 1., 2.], y=[1., 1.5, 2.5])
    result = af.fit("x*z", data, scatter_prior="half_cauchy")
    assert np.isfinite(result.stats["bic"])
