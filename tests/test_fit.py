import math

import numpy as np
import pandas as pd
import pytest
import torch

import astrafit as af


def line(n=57):
    x = np.linspace(-2.0, 2.0, n)
    return pd.DataFrame(
        dict(x=x, y=2.1 * x + 0.7 + 0.12 * np.sin(15 * x)), index=np.arange(n) + 42
    )


def test_array_input_and_rank_diagnostic():
    d = line(31)
    X = np.column_stack([d.x, d.x])
    df = af.from_arrays(X, d.y.to_numpy(), X_err=np.zeros_like(X), y_err=(0.02, 0.04))
    assert df.y_std_plus.iloc[0] == 0.04
    r = af.fit("a*x0+b*x1+c", df)
    assert r.diagnostics["coefficient_rank"] == 2
    assert any("rank deficient" in w for w in r.diagnostics["warnings"])
    assert r.score("conditional_evidence") == r.stats["log_evidence"]


def test_exact_and_asymmetric_rows_have_stable_forecasts():
    d = line(36)
    result = af.fit("a*x+b", d, errors={"x": 0.05}, constraints={"x": (-2, 2)})
    new = pd.DataFrame(dict(x=[0.3, -0.2], x_std_minus=[0.03, 0.04], x_std_plus=[0.03, 0.09]))
    both = result.predict(new)
    first = result.predict(new.iloc[:1])
    assert both.measured_mean[0] == pytest.approx(first.measured_mean[0], abs=1e-12)


def test_ml_matches_least_squares_and_normalized_aic():
    df = line()
    result = af.fit("a*x+b", df, estimator="ml")
    coef = np.polyfit(df.x, df.y, 1)
    rms = np.mean((np.polyval(coef, df.x) - df.y) ** 2) ** 0.5
    assert result.converged
    np.testing.assert_allclose(list(result.coefficients.values()), coef, rtol=1e-6)
    assert result.intrinsic_scatter == pytest.approx(rms, rel=1e-5)
    n = len(df)
    ll = -n / 2 * (1 + np.log(2 * np.pi * rms * rms))
    assert result.log_likelihood == pytest.approx(ll)
    assert result.score("AIC") == pytest.approx(6 - 2 * ll)
    assert result.score("bic") == pytest.approx(3 * np.log(n) - 2 * ll)
    assert result.covariance.shape == (3, 3)
    assert result.scatter_error == pytest.approx(rms / np.sqrt(2 * n), rel=1e-4)
    assert np.linalg.eigvalsh(result.covariance).min() > 0
    assert result.hessian.shape == (3, 3)
    assert result.predictions.index.equals(df.index)
    summary = result.summary()
    assert "AstraFit ML" in summary
    assert "Maximum likelihood (ML)" in summary._repr_html_()


def test_summary_preserves_text_and_escapes_html(capsys):
    target = "y <signal>"
    data = line().rename(columns={"y": target})
    result = af.fit("a*x+b", data, target=target, fixed={"b": 0.7}, statistics=False)
    result.diagnostics["warnings"].append("Check a < b & b > 0")
    summary = result.summary()
    assert isinstance(summary, str)
    assert capsys.readouterr().out == ""
    assert summary.startswith(f"AstraFit MAP | {target} = {result.fitted_equation}\n")
    assert "Warning: Check a < b & b > 0" in summary
    print(summary)
    assert capsys.readouterr().out == summary + "\n"

    html = summary._repr_html_()
    assert html.count("<table") == 2
    assert "Maximum a posteriori (MAP)" in html
    assert "Local standard error" in html and "fixed" in html
    assert f"≈ {result.coefficients['a']:.6g}*x" in html
    assert result.fitted_equation in html
    assert "Intrinsic scatter" in html and f"{result.intrinsic_scatter:.6g}" in html
    assert "RMSE" in html and f"{result.stats['rmse']:.6g}" in html
    assert "y &lt;signal&gt;" in html and "<signal>" not in html
    assert "Check a &lt; b &amp; b &gt; 0" in html


def test_summary_ipython_display():
    formatters = pytest.importorskip("IPython.core.formatters")
    summary = af.fit("a*x+b", line()).summary()
    data, _ = formatters.DisplayFormatter().format(summary)
    assert data["text/plain"] == str(summary)
    assert data["text/html"] == summary._repr_html_()


def test_latex_equation_with_errors_and_fixed_intercept():
    data = line().rename(columns={"x": "x_1", "y": "y_2"})
    data["x_1"] *= -1
    result = af.fit("a*x_1+b", data, target="y_2", fixed={"b": 0.7})
    estimate = f"{result.coefficients['a']:.6g}"
    error = f"{result.parameter_errors['a']:.6g}"
    plain = result.latex()
    annotated = result.latex(error=True)
    assert isinstance(plain, str) and plain == result.latex(error=False)
    assert plain.startswith("y_{2} = ") and "x_{1}" in plain
    assert estimate in plain.replace(" ", "") and "0.7" in plain
    assert r"\pm" not in plain and "$" not in plain
    assert rf"\left({estimate} \pm {error}\right)" in annotated
    assert annotated.count(r"\pm") == 1 and "0.7" in annotated
    assert result.latex() == plain


def test_latex_preserves_symbols_in_nonlinear_expressions():
    from astrafit.symbolic import Formula

    formula = Formula("a*exp(-aa*x_1**2)+a*x_2", ["x_1", "x_2"], "y")
    latex = formula.latex("flux [%]", {"a": 0, "aa": 2e-7}, {"a": 0.03, "aa": 1e-8})
    assert latex.startswith(r"\text{flux [\%]} = ")
    assert latex.count(r"\left(0 \pm 0.03\right)") == 2
    assert r"2 \times 10^{-7} \pm 1 \times 10^{-8}" in latex
    assert "x_{1}^{2}" in latex and "x_{2}" in latex


def test_inference_options_and_new_points():
    data = line()
    model = af.Model(
        "gain*x+intercept",
        fixed={"intercept": 0.7},
        priors={"gain": (2.0, 0.5)},
        bounds={"gain": (0, 4)},
    )
    r = model.fit(data, errors={"y": 0.05, "x": 0.02})
    assert r.converged and abs(r.coefficients["gain"] - 2.1) < 0.03
    assert r.coefficients["intercept"] == 0.7
    assert list(r.parameter_errors) == ["gain"]
    assert np.isfinite(r.stats["log_evidence"])
    assert r.score("symbolic", penalty=0.5) == pytest.approx(
        r.stats["neg2log_evidence"] + r.complexity
    )
    other = pd.DataFrame(dict(x=[0.0, 1.0]))
    a = r.predict(other, errors={"x": 0.02})
    b = r.predict(other.assign(y=100.0), errors={"x": 0.02})
    assert "nll" not in a
    np.testing.assert_array_equal(a.measured_mean, b.measured_mean)
    pred = r.predict(other)
    np.testing.assert_allclose(pred.measured_mean, [0.7, 0.7 + r.coefficients["gain"]])


def test_custom_prior_and_active_bound():
    df = line()
    prior = af.Prior(lambda a: -0.5 * (a - 1.0) ** 2 - 0.5 * math.log(2 * math.pi))
    a = af.fit("a*x+b", df, priors={"a": prior})
    b = af.fit("a*x+b", df, priors={"a": (1.0, 1.0)})
    assert a.stats["log_evidence"] == pytest.approx(b.stats["log_evidence"])
    r = af.fit("a*x+b", df, bounds={"a": (0, 1.7)})
    assert r.coefficients["a"] == pytest.approx(1.7)
    assert r.diagnostics["boundary"] and np.isnan(r.scatter_error)
    assert np.isnan(r.stats["log_evidence"])
    assert r"\pm \mathrm{N/A}" in r.latex(error=True)
    assert "nan" not in r.latex(error=True)


def test_mixed_errors_and_constraint():
    d = line(36)
    j = np.arange(len(d)) % 3
    d["x_std"] = 0.04
    d["x_std_minus"] = np.choose(j, [0, np.nan, 0.025])
    d["x_std_plus"] = np.choose(j, [0, np.nan, 0.07])
    d["y_std_-"] = np.choose(j, [0.05, 0, 0.08])
    d["y_std_+"] = np.choose(j, [0.04, 0, 0.08])
    r = af.fit("a*x+b", d, constraints=[af.UpperBound("x", 1.99)], samples=256)
    assert r.converged and abs(r.coefficients["a"] - 2.1) < 0.05
    assert np.isfinite(r.covariance.to_numpy()).all()
    assert (r.latent_means.x <= 1.99).all() and d.x.max() > 1.99
    np.testing.assert_array_equal(r.latent_means.x[j == 0], d.x[j == 0])
    np.testing.assert_array_equal(r.latent_sd.x[j == 0], 0)
    assert r.predictions.measured_mean.iloc[0] > r.predictions.true_mean.iloc[0]
    assert r.diagnostics["integration_samples"] == 256
    assert np.isfinite(r.stats["log_evidence"])
    with pytest.raises(ValueError, match="exact observation"):
        af.fit("a*x+b", d, constraints={"x": (-1, 2)})


def test_combined_constraints_and_diagonal_population():
    d = line(35)
    d["v"] = np.cos(7 * d.x)
    d["y"] += 0.4 * d.v
    r = af.fit(
        "a*x+b+c*v",
        d,
        errors={"x": 0.03, "v": 0.04},
        population="diagonal",
        constraints=[af.Bound("x", -2, 2), af.UpperBound({"x": 0.3, "v": 1}, 1.55)],
        samples=128,
    )
    assert r.converged
    assert r.population_covariance.loc["v", "x"] == 0
    assert (r.latent_means.x.abs() <= 2).all()
    assert (r.latent_means.x * 0.3 + r.latent_means.v <= 1.55).all()
    assert np.isfinite(r.scatter_error)
    assert np.isfinite(r.stats["log_evidence"])


def test_power_and_shared_parameter():
    d = line()
    d["response"] = 1.4 * (d.x + d.x**2) + 0.02 * np.sin(d.x)
    r = af.fit("a*x + a*x^2", d, target="response", parameters=["a"])
    assert r.coefficients["a"] == pytest.approx(1.4, abs=0.01)
    assert r.stats["k"] == 2
    with pytest.raises(ValueError):
        af.fit("a*misspelled", d, parameters=["a"])


@pytest.mark.parametrize("error", [(0.1, 0), (-1, 0.1), (np.nan, 0.1), (0.1, np.inf)])
def test_bad_errors(error):
    with pytest.raises(ValueError):
        af.fit("a*x", line(), errors={"y": error})


def test_bad_inputs():
    with pytest.raises(ValueError):
        af.fit("a*x", line().assign(x_std_minus=0.2))
    with pytest.raises(ValueError):
        af.fit("a*x", line(), errors={"x": (0.1, 0.2), "y": 0.2}, correlations={("x", "y"): 0.6})
    with pytest.raises(ValueError):
        af.fit("a*x", line(), errors={"x": 0.1, "y": 0.2}, correlations={("x", "y"): 1.0})
    with pytest.raises(ValueError):
        af.fit(
            "a*x",
            line(),
            errors={"x": 0.1},
            constraints=[af.UpperBound("x", 2), af.LowerBound("x", -2)],
        )
    with pytest.raises(ValueError):
        af.fit("a*x", line(), errors={"x": (0.1, 0.2)}, samples=150)
    with pytest.raises(ValueError):
        af.fit("a*x+y", line())
    with pytest.raises(ValueError):
        af.fit("a*x", line(), constraints={"wrong": (0, 2)})
    with pytest.raises(ValueError):
        af.fit("a*x", line().assign(x_std=np.nan))
