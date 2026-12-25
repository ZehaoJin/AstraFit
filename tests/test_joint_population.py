"""Exact covariates can inform the population without any invented measurement error."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import astrafit as af


def observations(n=600, seed=31):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=n)
    return pd.DataFrame(dict(x=t+.5*rng.normal(size=n), x_std=.5,
                             w=.8*t+.6*rng.normal(size=n), y=1+t+.3*rng.normal(size=n)))


def test_joint_likelihood_exact_conditioning_and_measurement_contract():
    df = observations()
    fit = af.fit("a+b*x+c*w", df, population="joint")
    assert fit.converged and np.isfinite(fit.stats["bic"])
    assert fit.diagnostics["exact_covariates"] == ("w",)
    assert fit.diagnostics["population_columns"] == ("x", "w")
    assert fit.coefficients["b"] == pytest.approx(1, abs=.1)
    assert fit.coefficients["c"] == pytest.approx(0, abs=.12)
    np.testing.assert_array_equal(fit.latent_means.w, df.w)
    np.testing.assert_array_equal(fit.latent_sd.w, 0.)
    pred = fit.predict(df.drop(columns="y"))
    np.testing.assert_allclose(pred.true_mean, fit.predictions.true_mean)
    with pytest.raises(ValueError, match="trained as exact"):
        fit.predict(df.assign(w_std=.1))
    # Independent conditional Gaussian algebra in physical units.
    mu, cov = fit.population_mean, fit.population_covariance
    prior = mu.x + cov.loc["x","w"]/cov.loc["w","w"]*(df.w-mu.w)
    var = cov.loc["x","x"]-cov.loc["x","w"]**2/cov.loc["w","w"]
    x = prior+var/(var+.25)*(df.x-prior)
    np.testing.assert_allclose(fit.latent_means.x, x, atol=1e-10)
    np.testing.assert_allclose(fit.latent_sd.x**2, .25*var/(var+.25), atol=1e-10)
    np.testing.assert_allclose(fit.log_likelihoods.joint-fit.log_likelihoods.conditional,
                               norm.logpdf(df.x,prior,np.sqrt(var+.25))+
                               norm.logpdf(df.w,mu.w,np.sqrt(cov.loc["w","w"])),atol=1e-10)


def test_joint_sensitivity_and_cross_validation():
    df = observations(250)
    base = af.fit("a+b*x+c*w", df, statistics=False)
    assert any("exact covariates" in w for w in base.diagnostics["warnings"])
    result = base.sensitivity({"conditional": {"population": "joint"}})
    fit = af.fit("a+b*x+c*w", df, population="joint", statistics=False, cv=2)
    assert result.loc["conditional","coefficients"] == pytest.approx(fit.coefficients)
    assert fit.sensitivity({"base": {"population":"full"}}).iloc[0].coefficients == pytest.approx(base.coefficients)
    assert all(f.converged and f.population_mean.index.tolist() == ["x","w"]
               for f in fit.cv.fits.values())
    with pytest.raises(ValueError, match="same measured inputs"):
        af.rank([base,fit], "joint_log_likelihood")


def test_calibrated_joint_mixture_by_name_and_linear_support():
    df = observations(30)
    pop = af.GaussianMixture(["w","x"], [1.], [[0.,0.]], [[[1.,.8],[.8,1.]]])
    fit = af.fit("x+0*w", df, fixed_scatter=.3, population=pop, statistics=False)
    mean = .8*df.w+.36/(.36+.25)*(df.x-.8*df.w)
    np.testing.assert_allclose(fit.predictions.measured_mean, mean)
    np.testing.assert_allclose(fit.predictions.measured_sd**2, .09+.36*.25/.61)
    cut = af.fit("x+0*w", df, fixed_scatter=.3, population=pop,
                 constraints={"x":(-1, 1)}, statistics=False)
    assert (cut.latent_means.x.abs()<=1).all()
    np.testing.assert_array_equal(cut.latent_means.w,df.w)


def test_mixture_preserves_exact_values_with_large_offset():
    t = np.arange(20.)
    df = pd.DataFrame(dict(x=t, x_std=.15, w=1e15+.5*t, y=t, y_std=.4))
    pop = af.GaussianMixture(["x", "w"], [.5, .5], [[0., 1e15], [5., 1e15]],
                             [[[100., .8], [.8, 100.]]] * 2)
    fit = af.fit("x+0*w", df, population=pop, fixed_scatter=.3, statistics=False)
    np.testing.assert_array_equal(fit.latent_means.w, df.w)
    np.testing.assert_array_equal(fit.latent_sd.w, 0.)


def test_joint_draws_and_nonlinear_measurement():
    df = observations(80)
    fit = af.fit("a+x+w", df, population="joint", fixed_scatter=.5, statistics=False)
    draws = fit.sample_posterior(8, warmup=4, chains=2)
    assert any(k.startswith("population_corr[") for k in draws.samples)
    result = af.fit("x**2+w",df,population="joint",fixed_scatter=1.,
                    integration="quadrature",samples=128,statistics=False)
    np.testing.assert_array_equal(result.latent_means.w, df.w)
    np.testing.assert_allclose(result.latent_sd.w, 0., atol=1e-12)
    with pytest.raises(ValueError, match="noisy predictor"):
        af.fit("w",df,population="joint")
