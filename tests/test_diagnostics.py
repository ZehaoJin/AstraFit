import numpy as np
import pytest

import astrafit as af


def test_multistart_and_integration_diagnostics():
    x = np.linspace(-1, 1, 40)
    data = {"x": x, "y": x * x + 0.1 * np.sin(20 * x)}
    r = af.fit("a*x**2+b", data, {"x": 0.15}, starts=3, statistics=False)
    assert r.converged and "starts converged" in r.diagnostics["message"]
    check = r.check_integration(samples=128)
    assert check.seed.tolist() == [42, 73]
    assert check.max_abs_delta_mean.min() > 0
    assert np.isfinite(check.nll).all()
    assert r.diagnostics["integration_samples"] == 0
    r2 = af.fit("a*x+b", data, statistics=False)
    assert (r2.check_integration().delta_nll.abs() < 1e-10).all()
    with pytest.raises(ValueError, match="starts"):
        af.fit("x", data, starts=0)
    import matplotlib.pyplot as plt

    ax = r2.plot_residuals()
    assert len(ax.collections[0].get_offsets()) == len(x)
    plt.close(ax.figure)


def test_weak_direction_and_units():
    x = np.linspace(-1, 1, 40)
    data = dict(x=x, v=2 * x, y=x + 0.1 * np.sin(15 * x))
    r = af.fit("a*x+b*v", data, statistics=False)
    d = r.diagnostics
    assert d["coefficient_rank"] == 1 and np.isinf(d["coefficient_condition"])
    assert d["weak_direction"]["a"] == pytest.approx(-2 * d["weak_direction"]["b"])
    data["v"] = 2 * x + 1.0e-7 * x**2
    r = af.fit("a*x+b*v", data, prefit=False, statistics=False)
    assert r.diagnostics["coefficient_rank"] == 2
    assert any("Nearly dependent" in w for w in r.diagnostics["warnings"])
