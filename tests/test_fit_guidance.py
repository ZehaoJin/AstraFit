"""Regression checks for assumptions that can change a scientific conclusion."""
import numpy as np
import pytest

import astrafit as af


def test_skewed_population_advisory_and_ranking(tmp_path):
    rng = np.random.default_rng(0)
    t = rng.exponential(size=200) - 1
    obs = dict(x=t + rng.normal(0, .4, 200), x_std=.4, y_std=.05,
               y=1 + t + rng.normal(0, .2, 200) + rng.normal(0, .05, 200))
    library = af.EquationLibrary({"line": "a+b*x", "curve": "a+b*x+c*x**2"})
    opts = dict(integration="adaptive", strict=True, checkpoint=tmp_path)
    with pytest.warns(af.FitWarning, match="skewed measurements"):
        fits = library.fit(obs, **opts)
    table = fits.rank("bic", comparison="structural")
    assert table.score_basis.tolist() == ["ML", "ML"]
    assert table.id.tolist() == ["curve", "line"]
    assert table.score.diff().iloc[1] == pytest.approx(20.90582, abs=.001)
    assert table.population.tolist() == ["full", "full"]
    assert table.integration_method.tolist() == ["adaptive", "analytic"]
    for row in table.itertuples():
        d = fits[row.id].diagnostics
        assert row.n_warnings == len(row.warnings) and row.n_omitted == 0
        assert any("apparent curvature" in w for w in row.warnings)
        assert row.skewed_predictors == ("x",)
        assert d["predictor_skewness"]["x"] > d["skewness_threshold"]
    with pytest.warns(af.FitWarning, match="skewed measurements"):
        again = library.fit(obs, **opts)
    assert len(again.resumed) == 2
    assert again.rank().warnings.tolist() == table.warnings.tolist()
    assert set(again.rank("log_evidence").score_basis) == {"Laplace"}


def test_skewness_screen_scopes_to_training_measurements():
    x = np.r_[np.zeros(30), 10.]
    data = dict(x=x, y=x, z=x[::-1])
    # No population assumption for exact design columns, and a supplied
    # mixture is not the single fitted Gaussian targeted by the warning.
    exact = af.fit("x", data, fixed_scatter=1., statistics=False)
    assert exact.diagnostics["population"] == "none"
    assert exact.diagnostics["predictor_skewness"] == {}
    pop = af.GaussianMixture(["x"], [1.], [[0.]], [[[1.]]])
    fit = af.fit("x", data, errors={"x": .1}, population=pop, fixed_scatter=1.)
    assert fit.diagnostics["population"] == "mixture"
    assert fit.diagnostics["predictor_skewness"]["x"] > 1.
    assert not fit.diagnostics["skewed_predictors"]
    small = af.fit("x", dict(x=x[-10:], y=x[-10:]), errors={"x": .1},
                   fixed_scatter=1., statistics=False)
    assert small.diagnostics["skewness_threshold"] is None
    assert not small.diagnostics["skewed_predictors"]


def test_preserve_omitted_candidates_and_criterion_context():
    x = np.linspace(-1., 1., 20)
    batch = af.EquationLibrary({"valid": "a*x", "missing": "x_99"}).fit(
        dict(x=x, y=x + .03), fixed_scatter=.1)
    with pytest.warns(af.FitWarning, match="omitted 1"):
        table = batch.rank()
    assert table.n_omitted.tolist() == [1]
    assert table.attrs["omitted"] == batch.failures
    fit = batch["valid"]
    candidate = af.fit("a*x", dict(x=x, y=x+.03), statistics=False, fixed_scatter=.1)
    with pytest.warns(af.FitWarning, match="omitted 1"):
        ranked = af.rank([fit, candidate])
    assert ranked.attrs["omitted"] == {1: "nonfinite score"}
    assert len(af.rank([fit, candidate], include_failed=True)) == 2
    assert af.rank([fit], "nll").score_basis.iloc[0] == "MAP"
    assert af.rank([fit], lambda r: r.stats["k"]).score_basis.iloc[0] == "custom"


def test_tangent_reversal_and_eligible_check():
    rng = np.random.default_rng(0)
    t = rng.normal(size=150)
    obs = dict(x=t + rng.normal(0, .4, 150), x_std=.4, y_std=.1,
               y=.5*t + .8*t**2 + rng.normal(0, .2, 150) + rng.normal(0, .1, 150))
    library = af.EquationLibrary({"true": "b*x+c*x**2", "extra": "a+b*x+c*x**2"})
    with pytest.warns(af.FitWarning, match="nonlinear tangent.*adaptive"):
        approx = library.fit(obs, strict=True)
    assert approx.rank().iloc[0].id == "extra"
    check = approx["extra"].check_integration(integration="auto")
    assert check.attrs["integration"] == "adaptive"
    assert all(np.issubdtype(dtype, np.number) for dtype in check.dtypes)
    assert check.max_abs_delta_nll.iloc[0] > .1
    refit = library.fit(obs, integration="adaptive", strict=True)
    assert refit.rank().iloc[0].id == "true"
    assert refit["true"].diagnostics["integration_method"] == "adaptive"


def test_joint_covariate_and_multidimensional_recommendation():
    rng = np.random.default_rng(4)
    t = rng.normal(size=200)
    data = dict(x=t + rng.normal(0, .5, 200), z=.7*t + np.sqrt(.51)*rng.normal(size=200),
                y=1+t+rng.normal(0,.2,200)+rng.normal(0,.1,200), x_std=.5, y_std=.1)
    eq = "a+b*x+c*z"
    library = af.EquationLibrary({"reduced": af.Model(eq, fixed={"c": 0}), "full": eq})
    with pytest.warns(af.FitWarning, match="population='joint'"):
        separate = library.fit(data, strict=True)
    paired = library.fit(data, population="joint", strict=True)
    assert separate.rank(comparison="structural").id.iloc[0] == "full"
    assert paired.rank(comparison="structural").id.iloc[0] == "reduced"
    with pytest.warns(af.FitWarning, match="nonlinear tangent.*quadrature"):
        curve = af.fit("x**2 + z", data, population="joint", fixed_scatter=.3, statistics=False)
    assert curve.diagnostics["recommended_integration"] == "quadrature"
    assert curve.check_integration(integration="auto", samples=64).attrs["integration"] == "quadrature"


@pytest.mark.parametrize("opts", [{"constraints": {"x": (-2., 2.)}},
                                  {"errors": {"x": (.1, .2)}}])
def test_auto_respects_support_and_error_shape(opts):
    x = np.linspace(-1., 1., 32)
    with pytest.warns(af.FitWarning, match="quadrature"):
        fit = af.fit("x**2", dict(x=x, y=x*x), fixed_scatter=.2, statistics=False,
                     **{"errors": {"x": .1}, **opts})
    assert fit.diagnostics["recommended_integration"] == "quadrature"
    assert fit.check_integration(integration="auto", samples=64).attrs["integration"] == "quadrature"


@pytest.mark.parametrize("extra,rule", [({}, "adaptive"), ({"constraints": {"x": (0., 2.)}}, "quadrature")])
def test_auto_grid_from_unused_tangent_sample_count(extra, rule):
    x = np.linspace(.2, 1.8, 20)
    with pytest.warns(af.FitWarning, match="nonlinear tangent") as caught:
        fit = af.fit("x**2", dict(x=x, x_std=.1, y=x*x), samples=1000,
                     fixed_scatter=.1, statistics=False, **extra)
    assert caught[0].filename == __file__
    checks = fit.check_integration(integration="auto")
    assert checks.attrs["integration"] == rule
    assert (checks.samples == 2048).all()
    with pytest.raises(ValueError, match="power of 2"):
        fit.check_integration(integration="auto", samples=1000)
