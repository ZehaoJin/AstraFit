import numpy as np
import pandas as pd
import pytest
import torch

import astrafit as af


def sample():
    x = np.linspace(-1, 1, 39)
    return pd.DataFrame(dict(x=x, z=x**2, y=1 + 1.3 * x + 0.7 * x**2 + 0.13 * np.sin(x * 22)))


def test_symbolic_parameters():
    one = af.parameterize("3.81*x+z")
    other = af.parameterize("x/0.26+z")
    assert one.key == other.key
    assert list(other.initial.values()) == pytest.approx([1 / 0.26])
    assert af.complexity("a*x+b") == 5
    assert af.simplify("x*x") == "x**2"
    assert len(af.parameterize("0.125*x*x-0.125*z").initial) == 1
    assert len(af.parameterize("0.125*x*x-0.125*z", tie=False).initial) == 2
    assert len(af.parameterize("5.0 + 3.0*(x+2.0)").initial) == 2
    assert len(af.deduplicate(["2*x", "x/3", "x**2"])) == 2


@pytest.mark.parametrize(
    "bad", ["__import__('os')", "x[0]", "x.real", "(lambda: 2)()", "x//2", "x**(2**99)"]
)
def test_parser(bad):
    with pytest.raises(ValueError):
        af.simplify(bad)


def test_pysr_conversion_and_provenance(tmp_path):
    class Search:
        equations_ = pd.DataFrame(
            {
                "equation": ["3.8*x+z", "x/0.26+z", "x*x", "3.8*x+z"],
                "complexity": [5, 5, 3, 5],
                "loss": [0.3, 0.1, 1, 0.3],
            }
        )

    lib = af.EquationLibrary.from_pysr(Search())
    assert len(lib) == 2 and len(lib.lineage) == 3
    assert lib.models["M0001"].initial["p0"] == pytest.approx(1 / 0.26)
    assert lib.validate_templates(sample())
    f = tmp_path / "equations.csv.gz"
    Search.equations_.to_csv(f, index=False)
    assert af.EquationLibrary.from_pysr(f).validate_templates(sample())
    assert len(lib.fit(sample(), strict=True)) == 2


def test_cross_validation_refits_and_no_response_leakage():
    data = sample().assign(x_std=0.05)
    folds = np.arange(len(data)) % 3
    model = af.Model("a*x+b")
    first = model.cross_validate(data, folds=folds, statistics=False)
    data.loc[folds == 0, "y"] += 10
    other = model.cross_validate(data, folds=folds, statistics=False)
    np.testing.assert_array_equal(
        first.predictions.measured_mean[folds == 0], other.predictions.measured_mean[folds == 0]
    )
    assert first.predictions.index.equals(data.index)
    assert first.predictions.fold.tolist() == folds.tolist()
    assert first.metrics["rmse"] < other.metrics["rmse"]


def test_batch_and_calibration():
    lib = af.EquationLibrary(
        {"line": "a*x+b", "curve": "a*x+b*z+c", "constant": "a", "bad": "a*x999"}
    )
    results = lib.fit(sample())
    assert set(results.failures) == {"bad"}
    assert results.rank("bic").iloc[0].id == "curve"
    assert results.rank("log_evidence").iloc[0].id == "curve"
    assert results.rank(lambda r: -r.complexity).iloc[0].id == "curve"
    results.cross_validate(folds=3, statistics=True)
    assert not results.cv_failures and results.rank("cv_nll").iloc[0].id == "curve"
    assert results.pareto_front("rmse").id.tolist() == ["constant", "line", "curve"]
    path = results.calibrate()
    assert path.lower[0] == 0 and np.isinf(path.upper.iloc[-1]) and path.chosen.sum() == 1
    assert path.iloc[-1].fold_0 == "constant"
    for row in path.itertuples():
        for j in range(3):
            best = min(
                results.fits,
                key=lambda k: results[k].cv.fits[j].score("symbolic", penalty=row.penalty),
            )
            assert getattr(row, f"fold_{j}") == best


def test_functions_and_frozen_inputs():
    d = sample().assign(x=lambda t: t.x + 2)
    functions = [
        "log(x)",
        "log10(x)",
        "exp(x)",
        "sqrt(x)",
        "sin(x)",
        "cos(x)",
        "abs(x)",
        "tanh(x)",
    ]
    for fun in functions:
        result = af.fit("a*" + fun, d, statistics=False)
        assert np.isfinite(result.log_likelihood)
    model = af.Model("a*x+b")
    a = model.fit(d, errors={"x": 0.0})
    with pytest.raises(ValueError):
        a.predict(d, errors={"x": 0.1})
