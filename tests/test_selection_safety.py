"""Regression tests for search conversion and score direction."""

import numpy as np
import pandas as pd
import pytest
import torch

import astrafit as af
from astrafit.symbolic import Formula


@pytest.fixture(scope="module")
def fixed_lines():
    data = {"x": [-2.0, -1.0, 1.0, 2.0], "y": [-2.0, -1.0, 1.0, 2.0]}
    return af.EquationLibrary({"wrong": "-x", "right": "x"}).fit(
        data, fixed_scatter=0.5, strict=True
    )


@pytest.mark.parametrize("criterion", [
    "joint_log_likelihood", "ml_joint_log_likelihood", "joint_log_evidence",
    "conditional_evidence", "log_likelihood", "log_evidence",
])
def test_log_scores_and_pareto_maximize(fixed_lines, criterion):
    fits = fixed_lines
    ranked = fits.rank(criterion.upper())
    assert ranked.id.tolist() == ["right", "wrong"]
    assert ranked.score.iloc[0] > ranked.score.iloc[1]
    assert fits.pareto_front(criterion).id.tolist() == ["right"]
    assert fits.rank(criterion, maximize=False).id.tolist() == ["wrong", "right"]
    assert set(fits.pareto_front(criterion, maximize=False).id) == {"right", "wrong"}


def test_score_ties_callables_and_unavailable_evidence(fixed_lines):
    right = fixed_lines["right"]
    assert fixed_lines.rank("bic").id.tolist() == ["right", "wrong"]
    assert fixed_lines.rank(lambda fit: fit.joint_log_likelihood).id.iloc[0] == "wrong"
    assert af.pareto_front([right, right], "joint_log_likelihood").id.tolist() == [0, 1]

    missing = af.fit("x", {"x": [-2, -1, 1, 2], "y": [-2, -1, 1, 2]},
                     fixed_scatter=0.5, statistics=False)
    items = [missing, right]
    assert af.rank(items, "joint_log_evidence").id.tolist() == [1]
    ranked = af.rank(items, "joint_log_evidence", include_failed=True)
    assert ranked.id.tolist() == [1, 0] and np.isnan(ranked.score.iloc[1])
    assert af.pareto_front(items, "joint_log_evidence", include_failed=True).id.tolist() == [1]
    with pytest.raises(KeyError):
        af.rank(items, "misspelled_metric")


@pytest.mark.parametrize("source", [
    "(2*x)**2", "(x/2)**2", "(-2*x)**2", "square(2*x)", "2*x*2*x",
    "abs(2)*x**2", "exp(2)*x**2",
])
def test_parameterize_preserves_sign_restricted_amplitudes(source):
    item = af.parameterize(source)
    assert len(item.initial) == 1
    formula = Formula(item.equation, ["x"], "y", list(item.initial))
    x = torch.tensor([[-1.0], [0.0], [2.0]], dtype=torch.float64)
    assert torch.allclose(formula(x, list(item.initial.values())), Formula(source, ["x"], "y")(x, []))
    assert torch.all(formula(x, [-3.0]) >= 0)
    assert item.key != af.parameterize("4*x**2").key


def test_preserve_fixed_zero_and_fractional_exponent():
    item = af.parameterize("2.1*x0^1.73+0*x1")
    assert item.initial == {"p0": 2.1}
    formula = Formula(item.equation, ["x0", "x1"], "y", list(item.initial))
    assert formula.variables == ("x0", "x1")
    x = torch.tensor([[2.0, -100.0], [2.0, 100.0]], dtype=torch.float64)
    assert formula(x, [3.0]).tolist() == pytest.approx([3.0 * 2.0**1.73] * 2)
    assert af.parameterize("0*x1").initial == {}


def test_archive_and_fit_preserve_square():
    x = np.linspace(-1, 1, 21)
    data = pd.DataFrame({"x": x, "y": -0.5*x*x})
    archive = pd.DataFrame({"equation": ["(2*x)**2", "4*x**2"]})
    library = af.EquationLibrary.from_pysr(archive)
    assert len(library) == 2 and library.validate_templates(data)
    fit = af.fit("(2*x)**2", data, parameterize=True, fixed_scatter=0.1)
    assert fit.converged and (fit.predictions.measured_mean >= 0).all()
