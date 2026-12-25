"""Differentiate the response only in the uncertain predictor directions."""

import numpy as np
import pytest
import torch

import astrafit as af
from astrafit.engine import Regression
from astrafit.inference import Problem


@pytest.mark.parametrize("equation", ["x+sqrt(z)", "x+d*sqrt(z)", "d*z+0*x", "z+0*x"])
def test_joint_exact_columns_do_not_require_tangents(equation):
    data = dict(x=[.2, 1., 2., 3., 1.2, 1.9], z=[0., 1., 2., 3., .5, .9],
                y=[.2, 2., 3.5, 4.8, 1.9, 2.8])
    model = af.Model(equation)
    engine = Regression(*model._prepare(
        data, errors={"x": .1, "y": .1}, population="joint", fixed_scatter=.2,
        statistics=False,
    ))
    problem = Problem(engine)
    point = problem.start().requires_grad_()
    _, g = engine.tangent(problem.coeff(point))
    exact = engine.formula.variables.index("z")
    noisy = engine.formula.variables.index("x")
    assert torch.all(g[:, exact] == 0)
    expected = 0. if "0*x" in equation else float(engine.scale[noisy])
    np.testing.assert_allclose(g[:, noisy].detach().numpy(), expected)
    gradient = torch.autograd.grad(problem.objective(point, True), point)[0]
    hessian = torch.autograd.functional.hessian(lambda t: problem.objective(t, True), point)
    assert torch.isfinite(gradient).all() and torch.isfinite(hessian).all()
