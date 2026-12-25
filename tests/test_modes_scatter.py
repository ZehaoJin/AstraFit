"""Separate mode discovery, chain mixing and measurement resolution."""

import numpy as np
import pytest
from scipy.stats import halfcauchy, lognorm

import astrafit as af


def _aliases():
    x = np.linspace(-2, 2, 80)
    return dict(x=x, z=np.zeros_like(x), y=x + 0.25 * (-1.) ** np.arange(len(x)))


@pytest.mark.parametrize("scatter", [None, .25])
def test_equal_objective_hidden_sign_at_one_start(scatter):
    f = af.fit("a**2*x+a*z", _aliases(), fixed_scatter=scatter, initial={"a": 1.})
    assert f.converged and f.diagnostics["sign_aliases"] == ["a"]
    assert f.diagnostics["start_disagreement"] is None
    other = f.sensitivity({"opposite": {"initial": [-1.], "prefit": False}}).loc["opposite"]
    assert other.coefficients["a"] < 0 < f.coefficients["a"]
    assert other.joint_log_likelihood == pytest.approx(f.joint_log_likelihood, abs=1e-6)
    post = f.sample_posterior(draws=12, warmup=5, chains=2)
    assert not post.diagnostics["converged"]
    assert any("competing solutions" in w for w in post.diagnostics["warnings"])


def test_multistart_and_checkpoint(tmp_path):
    library = af.EquationLibrary({"curve": "a**2*x+a*z"})
    opts = dict(starts=2, fixed_scatter=.25, checkpoint=tmp_path)
    first = library.fit(_aliases(), **opts)["curve"]
    resumed = library.fit(_aliases(), **opts)
    assert resumed.resumed == ["curve"]
    d = first.diagnostics
    assert d["start_disagreement"] and d["sign_aliases"] == ["a"]
    assert {np.sign(x["coefficients"]["a"]) for x in d["start_solutions"]} == {-1, 1}
    for key in ("start_solutions", "start_disagreement", "sign_aliases", "warnings"):
        assert resumed["curve"].diagnostics[key] == d[key]


def test_sign_check_respects_prior_and_parameter_bounds():
    d = _aliases()
    f = af.fit("a**2*x+a*z", d, fixed_scatter=.25, bounds={"a": (0, 2)}, starts=2)
    assert f.diagnostics["sign_aliases"] == []
    assert f.diagnostics["start_disagreement"] is False
    biased = af.fit("a**2*x+a*z", d, fixed_scatter=.25, priors={"a": (1., .5)})
    assert biased.diagnostics["sign_aliases"] == []
    linear = af.fit("a*x", d, starts=3)
    assert linear.diagnostics["start_disagreement"] is False
    assert linear.diagnostics["sign_aliases"] == []


def test_prior_sensitivity_and_projected_measurement_noise():
    x = np.linspace(-2., 2., 64)
    sample = {"x": x, "y": 1.2*x + .1*(-1.)**np.arange(len(x))}
    r = af.fit("a*x", sample, {"x": .2, "y": .01}, statistics=False)
    noise = np.sqrt(np.median(r.predictions.measured_sd**2) - r.intrinsic_scatter**2)
    assert .01 < r.intrinsic_scatter < noise
    assert r.diagnostics["noise_scale"] == pytest.approx(noise)
    assert r.diagnostics["weak_scatter"] is True
    assert any("prior sensitivity" in w for w in r.diagnostics["warnings"])
    assert r.diagnostics["scatter_prior_mass_below_noise"] == pytest.approx(
        lognorm.cdf(noise, s=1., scale=.4))
    alt = r.sensitivity({"alternative": {"scatter_prior": "half_cauchy"}}).loc["alternative"]
    assert alt.scatter_prior_mass_below_noise == pytest.approx(halfcauchy.cdf(alt.noise_scale, scale=.4))


def test_one_sided_upper_limit_uses_only_free_posterior_draws():
    f = af.fit("a*x", _aliases(), errors={"y": .1})
    post = f.sample_posterior(draws=20, warmup=10, chains=2)
    assert post.scatter_upper_limit() == pytest.approx(np.quantile(post.samples.intrinsic_scatter, .95))
    assert post.scatter_upper_limit(.9) < post.intervals().loc["intrinsic_scatter", "upper"]
    with pytest.raises(ValueError, match="level"):
        post.scatter_upper_limit(1)
    fixed = af.fit("a*x", _aliases(), fixed_scatter=.25)
    assert fixed.diagnostics["weak_scatter"] is None
    assert fixed.diagnostics["scatter_variance_resolution"] is None
    with pytest.raises(ValueError, match="free scatter"):
        fixed.sample_posterior(draws=8, warmup=2, chains=2).scatter_upper_limit()
    with pytest.raises(ValueError, match="posterior"):
        f.bootstrap(3).scatter_upper_limit()


@pytest.mark.parametrize("n, weak", [(24, True), (400, False)])
def test_noise_does_not_imply_unresolved_variance_with_many_rows(n, weak):
    x = np.linspace(-2., 2., n)
    data = dict(x=x, y=x + .27*(-1.)**np.arange(n))
    fit = af.fit("x", data, errors={"y": .2}, estimator="ml", statistics=False)
    assert fit.converged and fit.intrinsic_scatter < fit.diagnostics["noise_scale"]
    assert fit.diagnostics["scatter_variance_resolution"] == pytest.approx(
        2*np.sqrt(2/n)*.27**2, rel=1e-5)
    assert fit.diagnostics["weak_scatter"] is weak
    assert any("hard to resolve" in w for w in fit.diagnostics["warnings"]) is weak
