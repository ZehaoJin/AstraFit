from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import astrafit as af

CSV = Path(__file__).resolve().parents[1] / "examples" / "synthetic_data.csv"


@pytest.mark.parametrize("name", ["x3", "x_3"])
def test_missing_predictor(name):
    data = {"mass": [1, 2, 3], "y": [2, 4, 5]}
    with pytest.raises(ValueError, match="Missing predictor"):
        af.fit(f"gain*mass + {name}", data)
    assert name in af.fit(f"{name}*mass", data, parameters=[name]).coefficients


def test_strict_names():
    data = {"mass": [1, 2, 3], "y": [2, 4, 5]}
    with pytest.raises(ValueError, match="parameters"):
        af.fit("gain*mas", data, strict_names=True)
    assert af.Model("gain*mass", parameters=["gain"], strict_names=True).fit(data).converged
    assert af.fit("mass", data, strict_names=True).converged


@pytest.mark.parametrize("func", ["sqrt", "log"])
@pytest.mark.parametrize("prefit", [True, False])
def test_feasible_latent_input(func, prefit):
    data = pd.read_csv(CSV)
    assert (data.x_3 < 0).sum() == 4
    r = af.fit(
        f"a+b*{func}(x_3)",
        data,
        constraints={"x_3": (0, 1)},
        integration="quadrature",
        prefit=prefit,
        samples=64,
        statistics=False,
    )
    assert r.converged and r.diagnostics["coefficient_rank"] == 2
    np.testing.assert_array_equal(r._engine.x[:, 0], data.x_3)
    assert (r.latent_means.x_3 > 0).all() and np.isfinite(r.log_likelihood)
    assert np.isfinite(r.predict(data.iloc[:3]).measured_mean).all()


def test_exact_domain_violation_not_repaired():
    with pytest.raises(ValueError, match="domain"):
        af.fit("log(x)", {"x": [0, 1], "y": [1, 2]}, constraints={"x": (0, None)})
