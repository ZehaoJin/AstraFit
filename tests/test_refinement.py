"""Refitting and stopping criteria on a two-coordinate curve."""
import numpy as np
import pytest
from scipy.stats import norm

import astrafit as af


def curve(**kwargs):
    population = af.GaussianMixture(["x", "z"], [1.], [[0., 0.]], [np.eye(2)])
    data = dict(x=[-.4, .7, -.25, -.1], z=[.1, .2, .45, .5], y=[.2, .5, .65, .35])
    return af.fit("a + x**2 + z**2", data, errors=dict(x=.24, z=.24, y=.25),
                  population=population, fixed_scatter=.2, statistics=False,
                  samples=16, **kwargs)


def test_refine_against_tensor_gaussian_quadrature():
    initial = curve(integration="tangent")
    refined = initial.refine_integration(tolerance=.01)
    check = refined.diagnostics["integration_refinement"]
    assert "integration_refinement" not in initial.diagnostics
    assert initial.diagnostics["integration_method"] == "tangent"
    assert refined.diagnostics["integration_method"] == "quadrature"
    assert check["seeds"] == (42, 43)
    with pytest.raises(ValueError, match="prespecified"):
        refined.cross_validate(folds=2)
    assert len(check["attempts"]) > 1
    assert check["attempts"][-1]["passed"]
    assert check["attempts"][-1]["samples"] == refined.diagnostics["integration_samples"]
    u, w = np.polynomial.hermite.hermgauss(72)
    def points(x):
        return x / 1.0576 + .24 * np.sqrt(2 / 1.0576) * u
    ref = []
    for x, z, y in [(-.4,.1,.2), (.7,.2,.5), (-.25,.45,.65), (-.1,.5,.35)]:
        signal = refined.coefficients["a"] + points(x)[:, None]**2 + points(z)**2
        ref.append(-np.log(w @ norm.pdf(signal, y, np.hypot(.2, .25)) @ w / np.pi))
    np.testing.assert_allclose(refined.predictions.nll, ref, atol=.01)
    again = curve(integration="quadrature").refine_integration(tolerance=.01)
    assert again.diagnostics["integration_refinement"] == check
    assert again.coefficients == pytest.approx(refined.coefficients)


def test_refinement_does_not_pass_on_mean_scores_alone():
    initial = curve(integration="quadrature")
    for opts in [dict(tolerance=1.e-12), dict(total_tolerance=1.e-12)]:
        with pytest.raises(RuntimeError, match="unresolved"):
            initial.refine_integration(max_samples=32, **opts)
    for opts in [dict(tolerance=np.nan), dict(max_samples=90),
                 dict(total_tolerance=0.), dict(max_samples=16)]:
        with pytest.raises(ValueError):
            initial.refine_integration(**opts)
    with pytest.raises(ValueError, match="training"):
        curve(cv=2).refine_integration()
    with pytest.raises(ValueError, match="numerical"):
        af.fit("x", dict(x=[1., 2.], y=[1., 2.]), fixed_scatter=.2).refine_integration()


def test_refine_retries_a_scramble_with_too_little_domain_support():
    pop = af.GaussianMixture(["x"], [1.], [[0.]], [[[1.]]])
    fit = af.fit("x**2", dict(x=[.03, .06, .09], y=[0., .1, .2]),
                 errors={"x": 8., "y": .4}, population=pop, fixed_scatter=.4,
                 domain=lambda x: (x["x"].abs() < .41) & (x["x"].abs() > .25),
                 statistics=False, seed=23, samples=16)
    checked = fit.refine_integration(max_samples=1024)
    attempts = checked.diagnostics["integration_refinement"]["attempts"]
    assert any("domain support" in row.get("reason", "") for row in attempts)
    assert attempts[-1]["passed"]
