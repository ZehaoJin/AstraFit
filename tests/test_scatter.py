import math
import numpy as np
import pytest
from scipy.stats import norm

import astrafit as af

DATA = dict(x=np.arange(8.0), y=[1, 1.9, 3, 4.05, 4.95, 6, 7, 8.2], y_std=0.1)


@pytest.mark.parametrize("s", [0.0, 0.2])
def test_known_scatter(s):
    r = af.fit("a+b*x", DATA, fixed_scatter=s, estimator="ml")
    np.testing.assert_allclose(
        list(r.coefficients.values()), np.polyfit(DATA["x"], DATA["y"], 1)[::-1]
    )
    assert r.intrinsic_scatter == s and r.stats["k"] == 2
    assert r.scatter_error == 0 and list(r.standard_errors.index) == ["a", "b"]
    assert r.predict({"x": [1]}).measured_sd.iloc[0] == pytest.approx(s)
    assert r.score("aic") == pytest.approx(4 - 2 * r.log_likelihood)
    assert r.converged and r.cross_validate(2).metrics["rmse"] < 0.3


def test_no_free_parameters():
    r = af.fit("1+x", DATA, fixed_scatter=0.0)
    expected = norm.logpdf(DATA["y"], 1 + DATA["x"], 0.1).sum()
    assert r.stats["log_evidence"] == pytest.approx(expected)
    assert r.stats["bic"] == pytest.approx(-2 * expected)
    assert r.standard_errors.empty
    uncertain = af.fit("1+x", DATA, fixed_scatter=0.0, errors={"x": 0.05})
    assert uncertain.converged and np.isfinite(uncertain.stats["log_evidence"])


def test_zero_with_split_errors():
    r = af.fit("a+x", DATA, errors={"y": (0.1, 0.2)}, fixed_scatter=0.0)
    d = r.predictions.true_mean - DATA["y"]
    expected = np.log(2 / 0.3) + norm.logpdf(d / np.where(d < 0, 0.1, 0.2))
    np.testing.assert_allclose(-r.predictions.nll, expected)
    assert r.converged


def test_ml_numerical_boundary():
    r = af.fit("a+b*x", DATA, estimator="ml")
    assert r.diagnostics["boundary"] and np.isnan(r.scatter_error)


def test_custom_log_normal_and_sensitivity():
    prior = af.Prior(
        lambda s: -s.log() - 0.5 * (math.log(2 * math.pi) + (s.log() - math.log(0.4)) ** 2)
    )
    r = af.fit("a+x", DATA)
    r2 = af.fit("a+x", DATA, scatter_prior=prior)
    assert r.score("log_evidence") == pytest.approx(r2.score("log_evidence"))
    t = r.sensitivity({"small": {"scatter_median": 0.02}, "null": {"fixed_scatter": 0}})
    assert t.converged.all() and t.delta_scatter.max() < 0
    assert any("sensitivity" in w for w in r.diagnostics["warnings"])


@pytest.mark.parametrize("s", [0.0, -1.0, math.inf, math.nan])
def test_bad_scatter(s):
    with pytest.raises(ValueError, match="fixed_scatter"):
        af.fit("x", DATA, errors={"y": 0}, fixed_scatter=s)
