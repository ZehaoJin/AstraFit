"""Uncertainty and provenance of powers imported from symbolic search."""
import numpy as np
import pandas as pd
import pytest
import torch

import astrafit as af
from astrafit.symbolic import Formula


def power_data():
    rng = np.random.default_rng(3)
    x = rng.uniform(1, 10, 100)
    return pd.DataFrame({"x0": x, "y": 2*x**1.5 + rng.normal(size=len(x)), "y_std": .02})


def test_search_power_refit_counts_parameter_and_propagates_uncertainty(tmp_path):
    data = power_data()
    source = pd.DataFrame({"equation": ["1.9938 * (x0 ^ 1.5043)"]})
    library = af.EquationLibrary.from_pysr(source)
    with pytest.warns(af.FitWarning, match="exponents"):
        fixed = library.fit(data, checkpoint=tmp_path, strict=True)
    row = fixed.rank().iloc[0]
    assert row.fixed_exponents == (1.5043,) and row.refitted_exponents == ()
    assert any("refit_exponents" in message for message in row.warnings)
    assert "refit_exponents" in fixed["M0001"].summary()
    restored = library.fit(data, checkpoint=tmp_path, strict=True)
    assert restored.resumed == ["M0001"]
    assert restored.rank().iloc[0].warnings == row.warnings

    refit = af.EquationLibrary.from_pysr(source, refit_exponents=True)
    assert refit.validate_templates(data)
    batch = refit.fit(data, checkpoint=tmp_path, strict=True)
    assert batch.resumed == []
    row2 = batch.rank().iloc[0]
    assert row2.fixed_exponents == () and row2.refitted_exponents == ("p1",)
    assert row.k == 2 and row2.k == 3
    assert row2.bic - row.bic == pytest.approx(np.log(len(data)), abs=.01)
    assert batch["M0001"].standard_errors["p0"] > 8 * fixed["M0001"].standard_errors["p0"]
    explicit = af.fit("a*x0**b", data, initial={"a": 1.9938, "b": 1.5043})
    assert row2.bic == pytest.approx(explicit.stats["bic"], abs=1.e-6)
    assert batch["M0001"].coefficients["p1"] == pytest.approx(explicit.coefficients["b"])
    with pytest.raises(ValueError, match="archive_independent"):
        refit.nested_validate(data)


def test_explicitly_fixed_search_power_uses_fit_value_and_keeps_template_seed(tmp_path):
    data = power_data()
    source = pd.DataFrame({"equation": ["2*x0**1.4"]})
    library = af.EquationLibrary.from_pysr(source, refit_exponents=True)
    model = library.models["M0001"]
    for resumed in ([], ["M0001"]):
        with pytest.warns(af.FitWarning, match="exponents"):
            batch = library.fit(data, fixed={"p1": 1.5}, checkpoint=tmp_path, strict=True)
        assert batch.resumed == resumed
        row = batch.rank().iloc[0]
        assert row.fixed_exponents == (1.5,) and row.refitted_exponents == ()
        assert row.k == 2 and any("remove p1 from fixed" in w for w in row.warnings)
    assert library.lineage.iloc[0].refitted_exponents == ("p1",)
    assert model.initial == {"p0": 2., "p1": 1.4}
    assert model.fit(data).diagnostics["refitted_exponents"] == ("p1",)
    with pytest.warns(af.FitWarning, match="exponents"):
        fit = model.fit(data, fixed={"p1": 1.5}, initial={"p0": 2.})
    assert fit.diagnostics["fixed_exponents"] == (1.5,)
    with pytest.raises(ValueError, match="Free parameters"):
        model.fit(data, fixed={"p1": 1.5}, initial={"p1": 1.2})


def test_refit_dedup_uses_selected_seed_and_retains_original_powers():
    source = pd.DataFrame({
        "equation": ["2*x0**1.7", "3*x0**1.2", "3*x0**1.2"], "loss": [3., .5, .5]
    })
    assert len(af.deduplicate(source.equation)) == 2
    assert len(af.deduplicate(source.equation, refit_exponents=True)) == 1
    library = af.EquationLibrary.from_pysr(source, refit_exponents=True).simplify()
    assert len(library) == 1 and library.validate_templates(power_data())
    assert library.lineage.source_rows.tolist() == [(0,), (1, 2)]
    assert library.lineage.refitted_exponents.tolist() == [("p1",), ("p1",)]
    assert library.lineage.selected.tolist() == [False, True]
    assert library.models["M0001"].initial == dict(p0=3., p1=1.2)


def test_signed_exponent_slots_distinct_from_multipliers_and_tied_by_value():
    expr = "1.5*x0**(-1.5) + x1**1.5 + x2**(-1.5)"
    tied = af.parameterize(expr, refit_exponents=True)
    assert tied.initial == {"p0": 1.5, "p1": -1.5, "p2": 1.5}
    assert tied.refitted_exponents == ("p1", "p2")
    free = af.parameterize(expr, refit_exponents=True, tie=False)
    assert list(free.initial.values()) == [1.5, -1.5, 1.5, -1.5]
    df = pd.DataFrame({"x0": [1., 2.], "x1": [2., 3.], "x2": [3., 4.]})
    lib = af.EquationLibrary.from_pysr(pd.DataFrame({"equation": [expr]}), refit_exponents=True)
    assert lib.validate_templates(df)
    with pytest.raises(ValueError, match="template"):
        lib.validate_templates(df.assign(x1=-1.))


@pytest.mark.parametrize("power", ["2", "2.0", "-2", "0", "1/2"])
def test_keep_integer_and_compound_powers_and_zero_terms(power):
    expr = f"(2*x)**({power}) + 0*z"
    fixed = af.parameterize(expr)
    assert fixed == af.parameterize(expr, refit_exponents=True)
    assert fixed.fixed_exponents and not fixed.refitted_exponents
    if power == "2":
        fn = Formula(fixed.equation, ["x", "z"], "y", list(fixed.initial))
        assert fn.variables == ("x", "z")
        assert fn(torch.tensor([[1., 100.]]), [-3.]).item() == 9.


def test_exponent_options_are_explicit():
    with pytest.raises(ValueError, match="True or False"):
        af.parameterize("x**.5", refit_exponents="False")
    with pytest.raises(ValueError, match="parameterize=True"):
        af.fit("a*x0**b", power_data(), refit_exponents=True)
    fit = af.fit("2*x0**1.4", power_data(), parameterize=True, refit_exponents=True)
    assert fit.diagnostics["refitted_exponents"] == ("p1",)
    assert fit.coefficients["p1"] == pytest.approx(1.5, abs=.02)
    assert af.Model.from_search("x0**1.5").fixed_exponents == (1.5,)
    assert af.Model("a*x0**1.5").fixed_exponents == ()
