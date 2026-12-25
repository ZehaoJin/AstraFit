"""Independent tests of mode transitions, posterior mass and predictive sign mixtures."""
import numpy as np
import pytest
from scipy.stats import multivariate_t

import astrafit as af
from astrafit.sampling import _ModeProposal


def _mirror(**kwargs):
    x = np.linspace(-2, 2, 80)
    data = dict(x=x, z=np.zeros_like(x), y=x + .25 * (-1.) ** np.arange(len(x)))
    return af.fit("a**2*x+a*z", data, initial={"a": 1.}, statistics=False, **kwargs)


def test_mirrored_solution_supports_both_signs_and_predictive_tails():
    fit = _mirror(fixed_scatter=.25)
    assert fit.diagnostics["sign_aliases"] == ["a"]
    draws = fit.sample_posterior(900, chains=4, warmup=200, seed=77, sampler="multimodal")
    info = draws.diagnostics
    assert info["converged"], info
    assert len(info["mode_centers"]) == 2
    assert not info["failed_mode_starts"]
    assert min(info["mode_switches"]) > 100 and min(info["mode_ess"]) > 400
    assert max(info["mode_rhat"]) < 1.01
    assert np.allclose(info["mode_occupancy"], .5, atol=.10)
    assert np.mean(draws.samples.a > 0) == pytest.approx(.5, abs=.04)
    # Training sees z=0. Future observations at x=0,z=1 separate the signs.
    band = draws.predictive_interval(dict(x=[0.], z=[1.]), seed=42).iloc[0]
    assert -1.51 < band.lower < -1.31 and 1.31 < band.upper < 1.51
    assert fit.coefficients["a"] > 0 and fit.diagnostics["sign_aliases"] == ["a"]


def test_unequal_prior_mass_matches_direct_integration():
    fit = _mirror(fixed_scatter=.25, priors={"a": (.7, 1.)})
    assert not fit.diagnostics["sign_aliases"]
    draws = fit.sample_posterior(700, chains=3, warmup=150, seed=77, sampler="multimodal")
    assert len(draws.diagnostics["mode_centers"]) == 2
    # Under linear Gaussian observation noise, the sufficient statistics
    # reduce the likelihood to a quadratic in a**2. Integrate on both axes.
    x = np.linspace(-2, 2, 80)
    y = x + .25 * (-1.) ** np.arange(len(x))
    a = np.linspace(-2, 2, 40_001)
    weights = np.exp(-.5 * ((a-.7)**2 + (x@x) * (a**2 - (x@y)/(x@x))**2 / .25**2))
    expected = weights[a > 0].sum() / weights.sum()
    assert .78 < expected < .82
    assert np.mean(draws.samples.a > 0) == pytest.approx(expected, abs=.05)


def test_independence_correction_uses_all_components_and_scale_determinants():
    centers = np.array([[-1., .5], [1., 2.], [3., -.5]])
    roots = np.array([[[1., 0], [.7, .3]], [[2., 0], [-1., .8]], [[.4, 0], [0, 1.2]]])
    modes = _ModeProposal(centers, roots)

    def q(x):
        return sum(multivariate_t.pdf(x, loc=c, shape=L @ L.T, df=7)
                   for c, L in zip(centers, roots)) / len(centers)

    x = np.array([.3, 1.1])
    rng = np.random.default_rng(12)
    for _ in range(8):
        trial, correction = modes.propose(x, rng)
        assert correction == pytest.approx(np.log(q(x)) - np.log(q(trial)), abs=1.e-11)


def test_explicit_periodic_starts_and_reproducible_bounded_free_scatter():
    x = np.linspace(-1, 1, 36)
    fit = af.fit(
        "cos(p)*x", dict(x=x, y=np.cos(1.)*x + .1*(-1.)**np.arange(len(x))),
        bounds={"p": (.1, 6.)}, priors={"p": (np.pi, 3.)}, statistics=False,
    )
    args = dict(sampler="multimodal", mode_starts=[{"p": 5.3}, {"p": 5.25}],
                seed=52, chains=2, draws=80, warmup=20)
    post = fit.sample_posterior(**args)
    replay = fit.sample_posterior(**args)
    assert post.samples.equals(replay.samples)
    info = post.diagnostics
    assert len(info["mode_centers"]) == 2
    assert min(info["mode_switches"]) > 0
    assert all(m["scatter_proposed"] == 80 and m["scatter_accepted"] for m in info["moves"])
    assert post.samples.p.between(.1, 6.).all()
    assert .2 < np.mean(post.samples.p > np.pi) < .8
    assert not info["converged"]  # Insufficient retained draws for ESS checks.


def test_unvisited_modes_prevent_convergence():
    fit = _mirror(fixed_scatter=.25, priors={"a": (1., .2)})
    post = fit.sample_posterior(40, warmup=40, chains=2, sampler="multimodal")
    assert len(post.diagnostics["mode_centers"]) == 2
    assert not post.diagnostics["converged"]
    assert any("did not visit" in w for w in post.diagnostics["warnings"])


def test_seed_validation_and_bounds():
    fit = _mirror(fixed_scatter=.25, bounds={"a": (0., 2.)})
    with pytest.raises(ValueError, match="mode_starts"):
        fit.sample_posterior(8, warmup=0, mode_starts=[{"a": .9}])
    for invalid in ([], [{}], {"a": 1.}, [{"b": 1.}], [{"a": -1.}], [{"a": np.nan}],
                    [{"a": True}], [{"a": "1"}]):
        with pytest.raises(ValueError, match="mode_starts"):
            fit.sample_posterior(8, warmup=0, sampler="multimodal", mode_starts=invalid)
    post = fit.sample_posterior(8, warmup=0, sampler="multimodal")
    assert len(post.diagnostics["mode_centers"]) == 1
    assert post.samples.a.between(0., 2.).all()
