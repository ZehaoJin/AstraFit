"""Regression checks for changes to the real domain of a fitted relation."""

import numpy as np
import pandas as pd
import pytest
import torch

import astrafit as af
from astrafit.symbolic import Formula


def evaluate(text, x, initial=None):
    initial = initial or {}
    formula = Formula(text, ["x"], "y", list(initial))
    values = torch.as_tensor([[x]], dtype=torch.float64)
    return formula(values, list(initial.values())).item()


@pytest.mark.parametrize(
    "text,invalid",
    [
        ("x/x", 0),
        ("(x**2 - 1)/(x - 1)", 1),
        ("x * x**(-1)", 0),
        ("sqrt(x)**2", -1),
        ("square(x**0.5)", -1),
        ("(x**(1/2))**2", -1),
        ("exp(log(x))", 0),
        ("log(x)-log(x)", -1),
        ("0*sqrt(x)", -1),
        ("(1/x)**0", 0),
        ("1/(1/x)", 0),
        ("x**(x/x)", 0),
    ],
)
def test_real_domain_survives_rewrites_and_templates(text, invalid):
    item = af.parameterize(text)
    for candidate, initial in [(text, {}), (af.simplify(text), {}), (item.equation, item.initial)]:
        assert not np.isfinite(evaluate(candidate, invalid, initial))
        assert evaluate(candidate, 2, initial) == pytest.approx(evaluate(text, 2))


def test_symbols_and_guarded_coefficients():
    data = {"x": [0, 1, 2], "y": [0, 1, 2]}
    with pytest.raises(ValueError, match="domain"):
        af.fit("a*x/x", data)
    with pytest.raises(ValueError, match="Missing predictor"):
        af.fit("x_3/x_3", data)
    with pytest.raises(ValueError, match="Response"):
        af.fit("y/y", data)
    with pytest.raises(ValueError, match="undeclared"):
        af.fit("z/z", data, strict_names=True)
    formula = Formula("z+b*x/x+a", ["x", "z"], "y")
    assert formula.params == ("b", "a") and formula.variables == ("z", "x")
    assert not formula.affine([1])
    assert formula.affine([0])
    fitted = formula.render({"a": -0.5, "b": 1.25})
    assert "/" in fitted
    assert r"\frac" in formula.latex("y", {"a": -0.5, "b": 1.25}, {})


def test_templates_and_deduplication_preserve_domain():
    texts = ["x", "sqrt(x)**2", "exp(log(x))", "x**2/x"]
    assert len(af.deduplicate(texts)) == len(texts)
    assert len(af.EquationLibrary(texts).simplify()) == len(texts)
    library = af.EquationLibrary.from_pysr(pd.DataFrame({"equation": texts}))
    assert len(library) == len(texts)
    assert library.validate_templates({"x": [0.5, 1.0]})
    with pytest.raises(ValueError, match="template"):
        library.validate_templates({"x": [-1, 0, 1]})
    assert af.parameterize("3*log(x)").key == af.parameterize("5*log(x)").key
    assert len(af.parameterize("3*log(x)+3").initial) == 1
    assert len(af.parameterize("3*log(x)+3", tie=False).initial) == 2
    assert af.parameterize("x/3").key == af.parameterize("3*x").key
    item = af.parameterize("x/3*3")
    assert len(item.initial) == 1
    assert not np.isfinite(evaluate(item.equation, 2, {"p0": 0}))


def test_rewrites_stay_in_grammar():
    for text in ("x**2*x**100", "exp(1)*x"):
        assert evaluate(af.simplify(text), 1) == pytest.approx(evaluate(text, 1))
    assert Formula("x/a", ["x"], "y").affine([0])


def test_guarded_torch_derivatives_and_rendering():
    formula = Formula("c*log10(x)+a/(x-b)", ["x"], "y")
    x = torch.tensor([[1.2], [2.1]], dtype=torch.float64, requires_grad=True)
    p = torch.tensor([1.2, 2.0, -0.1], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(formula, (x, p))
    assert torch.autograd.gradgradcheck(formula, (x, p))
    fitted = formula.render(dict(zip(formula.params, p.detach().tolist())))
    assert evaluate(fitted, 1.2) == pytest.approx(float(formula(x, p)[0].detach()))


@pytest.mark.parametrize(
    "text",
    [
        "log(x[1])",
        "sqrt(x.__class__)",
        "x/(lambda: 1)()",
        "log(x)**101",
        "x**(x**2)",
        "1/0",
        "sqrt(-1)",
        "x**(-200)",
        "log(x, arg=1)",
    ],
)
def test_guarded_formulas_still_have_restricted_grammar(text):
    with pytest.raises(ValueError):
        af.simplify(text)
    with pytest.raises(ValueError):
        af.parameterize(text)
