"""Physical scatter quantiles, normalization and weak-signal inference."""
import math

import numpy as np
import pytest
from scipy.stats import expon, halfcauchy, halfnorm, lognorm
import torch

import astrafit as af
from astrafit.inference import Problem
from benchmarks import linear_reference as ref


@pytest.mark.parametrize("family, law", [
    ("exponential", expon()), ("half_cauchy", halfcauchy()),
    ("half_normal", halfnorm()), ("lognormal", lognorm(s=1.6)),
])
def test_calibrate_quantile_and_prior_probabilities(family, law):
    for p in (1e-6, 0.25, 0.5, 0.95, 1 - 1e-10):
        config = af.calibrate_scatter(
            0.22, probability=p, family=family, log_sd=1.6 if family == "lognormal" else 1.0
        )
        assert config["scatter_prior"] == family
        expected_scale = 0.22 / law.ppf(p)
        assert config["scatter_median"] == pytest.approx(law.median() * expected_scale, rel=1e-9)
        assert af.scatter_prior_mass(0.22, **config) == pytest.approx(p, rel=1e-10)
        for value in (0.0, 0.03, 0.5):
            assert af.scatter_prior_mass(value, **config) == pytest.approx(
                law.cdf(value / expected_scale), abs=1e-12
            )


def test_calibration_defaults_and_invalid_inputs():
    assert af.calibrate_scatter(0.1)["scatter_prior"] == "exponential"
    assert af.scatter_prior_mass(0.4) == pytest.approx(0.5)
    for invalid in (0, -0.1, True, np.inf, np.nan, "0.5", [0.2]):
        with pytest.raises(ValueError):
            af.calibrate_scatter(invalid)
        with pytest.raises(ValueError):
            af.calibrate_scatter(0.2, probability=invalid)
        with pytest.raises(ValueError):
            af.scatter_prior_mass(0.2, scatter_median=invalid)
    for kwargs in (dict(family="normal"), dict(family=None), dict(probability=1),
                   dict(probability=1.2), dict(log_sd=1.5), dict(family="lognormal", log_sd=0),
                   dict(family="lognormal", log_sd=1000)):
        with pytest.raises(ValueError):
            af.calibrate_scatter(0.2, **kwargs)
    with pytest.raises(ValueError):
        af.scatter_prior_mass(-1)
    with pytest.raises(ValueError):
        af.scatter_prior_mass(1, scatter_prior=af.Prior(lambda s: -s))


@pytest.mark.parametrize("family, law, reference", [
    ("exponential", expon(), ref.exponential), ("half_normal", halfnorm(), ref.half_normal)
])
def test_log_scatter_density_and_independent_linear_reference(family, law, reference):
    config = af.calibrate_scatter(0.2, family=family)
    scale = 0.2 / law.ppf(0.95)
    x, y = ref.simulate([189, 21, 631], 0.02)
    expected = ref.reference(x, y, {"prior": reference(scale)})["prior"]
    for i in range(3):
        fit = af.fit("a+b*x", dict(x=x[i], y=y[i]), {"y": 0.1}, statistics=False, **config)
        assert fit.converged and fit.diagnostics["scatter_prior"] == family
        assert fit.diagnostics["scatter_prior_median"] == config["scatter_median"]
        assert fit.intrinsic_scatter == pytest.approx(expected.mode[i], abs=1e-6)
        assert fit.scatter_error == pytest.approx(expected.local_se[i], abs=1e-6)
        assert fit.diagnostics["scatter_prior_mass_below_noise"] == pytest.approx(
            law.cdf(0.1 / scale)
        )
    single = af.fit("x", dict(x=x[0], y=y[0]), {"y": 0.1}, **config)
    problem = Problem(single._engine)
    for ratio in (-20., -2., 0., 1., 10.):
        z = math.log(scale) + ratio
        actual = -problem.prior_cost(torch.tensor([z], dtype=torch.float64), 0.0)
        expected_log = law.logpdf(math.exp(z) / scale) - math.log(scale) + z
        assert float(actual) == pytest.approx(expected_log, rel=1e-12, abs=1e-12)
    assert np.isfinite(single.stats["log_evidence"])


@pytest.mark.parametrize("family", ["exponential", "half_normal"])
def test_calibrated_units_interpolation_guard_and_checkpoint(family, tmp_path):
    x, y = ref.simulate([5], 0.02)
    data = dict(x=x[0], y=y[0])
    config = af.calibrate_scatter(0.2, family=family)
    fit = af.fit("a+b*x", data, {"y": 0.1}, **config)
    rescaled = af.fit("a+b*x", dict(x=x[0], y=y[0]*100), {"y": 10.},
                      priors={"a": (0., 1000.), "b": (0., 1000.)},
                      **af.calibrate_scatter(20., family=family))
    assert fit.converged and rescaled.converged
    assert fit.intrinsic_scatter == pytest.approx(rescaled.intrinsic_scatter / 100, abs=1e-6)
    assert rescaled.stats["log_evidence"] == pytest.approx(
        fit.stats["log_evidence"] - len(x[0])*math.log(100), abs=1e-5
    )
    exact = dict(x=[1., 2., 3.], y=[1., 2.5, 2.9], y_std=[0., 0.1, 0.1])
    with pytest.raises(ValueError, match="interpolation"):
        af.fit("x", exact, statistics=False, **config)
    with pytest.raises(ValueError, match="scatter_log_sd"):
        af.fit("x", data, scatter_prior=family, scatter_log_sd=2.)
    library = af.EquationLibrary({"line": "a+b*x"})
    options = dict(errors={"y": 0.1}, checkpoint=tmp_path, statistics=False)
    library.fit(data, **config, **options)
    assert library.fit(data, **config, **options).resumed == ["line"]
    changed = af.calibrate_scatter(0.25, family=family)
    assert not library.fit(data, **changed, **options).resumed


def test_posterior_upper_limit_against_independent_integration():
    # Central 90% upper endpoint is the 95th percentile.
    x, y = ref.simulate([203], 0.02)
    prior = ref.exponential(0.2 / expon.ppf(0.95))
    expected = ref.reference(x, y, {"prior": prior}, level=0.90)["prior"]
    fit = af.fit("a+b*x", dict(x=x[0], y=y[0]), {"y": 0.1},
                 statistics=False, **af.calibrate_scatter(0.2))
    draws = fit.sample_posterior(800, warmup=500, chains=4, seed=31)
    assert draws.diagnostics["converged"], draws.diagnostics
    assert draws.samples.intrinsic_scatter.median() == pytest.approx(expected.median[0], abs=0.004)
    assert draws.scatter_upper_limit() == pytest.approx(expected.upper[0], abs=0.008)
