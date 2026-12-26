"""Distinguish the reported equation from the ML solution used for AIC/BIC."""

import numpy as np
import pytest

import astrafit as af
import astrafit.model as model


def years():
    x = np.arange(1980., 2021.)
    return dict(x=x, y=10 + .5*(x - 2000) + np.random.default_rng(10).normal(size=len(x)))


def test_year_origin_changes_map_and_triggers_review_but_preserves_ml_scores():
    d = years()
    with pytest.warns(af.FitWarning, match="MAP and ML"):
        raw = af.fit("a+b*x", d)
    centered = af.fit("a+b*x", dict(x=d["x"]-2000, y=d["y"]))
    ml = af.fit("a+b*x", d, estimator="ml")
    slope, intercept = np.polyfit(d["x"], d["y"], 1)
    scatter = np.mean((d["y"] - intercept - slope*d["x"])**2)**.5
    assert raw.converged and centered.converged and ml.converged
    assert raw.coefficients["b"] == pytest.approx(.00704, abs=.0001)
    assert centered.coefficients["b"] == pytest.approx(slope, abs=1e-4)
    assert raw.ml_coefficients == pytest.approx(dict(a=intercept, b=slope), rel=1e-5)
    assert raw.ml_intrinsic_scatter == pytest.approx(scatter, rel=1e-5)
    assert ml.ml_coefficients == ml.coefficients
    assert ml.ml_intrinsic_scatter == ml.intrinsic_scatter
    for item in ("aic", "bic"):
        assert raw.stats[item] == pytest.approx(ml.stats[item], abs=1e-5)
        assert raw.stats[item] == pytest.approx(centered.stats[item], abs=1e-5)
    info = raw.diagnostics
    assert info["map_ml_disagreement"] is True
    assert info["map_ml_shifts"]["b"] < -90
    assert info["ml_log_likelihood_gain"] == pytest.approx(ml.log_likelihood - raw.log_likelihood)
    assert any("MAP and ML disagree" in w and "centering" in w for w in info["warnings"])
    assert centered.diagnostics["map_ml_disagreement"] is False
    assert ml.diagnostics["map_ml_disagreement"] is None
    for display in (raw.summary(), raw.summary()._repr_html_()):
        for label in ("MAP", "ML (AIC/BIC)", "BIC (ML)", "Log evidence (Laplace)"):
            assert label in display
        assert f"{raw.ml_coefficients['b']:.6g}" in display
        assert f"{raw.ml_intrinsic_scatter:.6g}" in display
    assert "ML (AIC/BIC)" not in ml.summary()


def test_shift_screen_preserves_fixed_values_and_detects_informative_prior():
    data = dict(x=np.ones(100), y=np.full(100, .4))
    with pytest.warns(af.FitWarning, match="MAP and ML"):
        fit = af.fit("a*x+b", data, fixed={"b": 0.}, fixed_scatter=1., priors={"a": (0., .1)})
    assert fit.ml_coefficients == pytest.approx({"a": .4, "b": 0.})
    assert fit.ml_intrinsic_scatter == 1.
    assert fit.diagnostics["ml_log_likelihood_gain"] == pytest.approx(2.)
    assert fit.diagnostics["map_ml_shifts"] == pytest.approx({"a": -np.sqrt(8.)})
    assert fit.diagnostics["map_ml_disagreement"] is True


def test_gain_screen_still_works_with_bound_and_no_local_se():
    data = dict(x=np.ones(20), y=np.ones(20))
    with pytest.warns(af.FitWarning, match="MAP and ML"):
        fit = af.fit("a*x", data, bounds={"a": (0, 10)}, priors={"a": (-1., .02)}, fixed_scatter=1.)
    assert fit.converged and fit.diagnostics["boundary"]
    assert fit.diagnostics["map_ml_shifts"] == {}
    assert fit.diagnostics["ml_log_likelihood_gain"] == pytest.approx(10.)
    assert fit.diagnostics["map_ml_disagreement"] is True


def test_ml_gain_uses_joint_likelihood_with_uncertain_predictors():
    rng = np.random.default_rng(141)
    t = rng.normal(size=80)
    data = dict(x=t+.5*rng.normal(size=80), x_std=.5, y=2*t+.2*rng.normal(size=80))
    with pytest.warns(af.FitWarning, match="MAP and ML"):
        fit = af.fit("a*x", data, fixed_scatter=.2, priors={"a": (1., .04)})
    ml = af.fit("a*x", data, fixed_scatter=.2, estimator="ml")
    assert ml.converged and fit.converged
    assert fit.ml_coefficients == pytest.approx(ml.coefficients, abs=1e-5)
    gain = fit.diagnostics["ml_log_likelihood_gain"]
    assert gain == pytest.approx(ml.joint_log_likelihood - fit.joint_log_likelihood)
    assert abs(gain - (ml.log_likelihood - fit.log_likelihood)) > .1


def test_no_invented_ml_comparison_when_statistics_off_or_unavailable(monkeypatch):
    calls = []
    solve = model._solve

    def counted(problem, start, regularize, *args, **kw):
        calls.append(regularize)
        return solve(problem, start, regularize, *args, **kw)

    monkeypatch.setattr(model, "_solve", counted)
    cheap = af.fit("a+b*x", years(), statistics=False)
    assert calls == [True]
    exact = af.fit("x", dict(x=[1., 2., 3.], y=[1., 2.5, 3.], y_std=[0., .1, .1]))
    for fit in (cheap, exact):
        assert fit.ml_coefficients is None and fit.ml_intrinsic_scatter is None
        assert fit.diagnostics["map_ml_disagreement"] is None
        assert fit.diagnostics["ml_log_likelihood_gain"] is None
        assert fit.diagnostics["map_ml_shifts"] == {}
        assert "ML (AIC/BIC)" not in fit.summary()


def test_checkpoint_keeps_ml_estimates_and_disagreement(tmp_path):
    lib = af.EquationLibrary({"trend": "z+b*x"})
    with pytest.warns(af.FitWarning, match="MAP and ML"):
        first = lib.fit(years(), checkpoint=tmp_path, strict=True)["trend"]
    resumed = lib.fit(years(), checkpoint=tmp_path, strict=True)
    assert resumed.resumed == ["trend"]
    saved = resumed["trend"]
    assert first.ml_coefficients == saved.ml_coefficients
    assert first.ml_intrinsic_scatter == saved.ml_intrinsic_scatter
    for key in ("map_ml_disagreement", "map_ml_shifts", "ml_log_likelihood_gain", "warnings"):
        assert first.diagnostics[key] == saved.diagnostics[key]
    assert first.summary() == saved.summary()
