"""Plausible width names should not silently change an input's role."""
import pandas as pd
import pytest
import torch

import astrafit as af
from astrafit.data import Observations


def frame():
    return pd.DataFrame({"x": [-1., 0., 1., 2.], "y": [-.9, .1, .9, 2.1],
                         "other_err": 10., "x_offset": 2., "y_std": .2})


@pytest.mark.parametrize("name", ["x_err", "err_x", "x_sigma", "x_ERR_plus", "x_error"])
def test_warning_does_not_guess(name):
    data = frame()
    data[name] = .15
    fit = af.fit("x", data, fixed_scatter=.2)
    messages = fit.diagnostics["warnings"]
    assert any(name in w and "errors=" in w for w in messages)
    assert not any("other_err" in w for w in messages)
    assert fit.log_likelihood == af.fit("x", frame(), fixed_scatter=.2).log_likelihood
    mapped = af.fit("x", data, fixed_scatter=.2, errors={"x": name})
    assert not any("Unused" in w for w in mapped.diagnostics["warnings"])
    assert mapped.log_likelihood != pytest.approx(fit.log_likelihood)


def test_explicit_widths_and_subsets():
    data = frame().assign(x_err_lo=.1, x_err_hi=.2)
    obs = Observations.read(data, ("x",), "y")
    assert obs.warnings and obs.subset([1, 2]).to(torch.device("cpu")).warnings == obs.warnings
    assert not Observations.read(data, ("x",), "y", {"x": ("x_err_lo", "x_err_hi")}).warnings
    data["x_std"] = .15
    obs = Observations.read(data, ("x",), "y", {"x": (data.x_err_lo, data.x_err_hi)})
    assert "x_std" in obs.warnings[0] and "x_err_lo" not in obs.warnings[0]
    assert not Observations.read(frame().assign(x_std_minus=.1, x_std_plus=.2), ("x",), "y").warnings
