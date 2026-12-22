"""Small deterministic checks of simulation, likelihood and reporting conventions."""

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
import torch

from benchmarks.simulate import attempt, experiments, linear, selection, summarize, trial


@pytest.fixture(scope="module", autouse=True)
def small_matrices():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.mark.parametrize("median", [0.4, 0.02])
def test_weak_scatter_against_independent_profile(median):
    case = linear(7, n=40, scatter=0.02)
    X = np.column_stack([np.ones(40), case.data.x])
    y = case.data.y.to_numpy()

    def profile(log_s):
        variance = 0.1**2 + np.exp(2 * log_s)
        coef = np.linalg.solve(X.T @ X + variance * np.eye(2) / 100, X.T @ y)
        return (
            len(y) * np.log(variance)
            + np.sum((y - X @ coef) ** 2) / variance
            + coef @ coef / 100
            + (log_s - np.log(median)) ** 2
        )

    oracle = minimize_scalar(profile, bounds=(-12, 1), method="bounded")
    row = trial(case, scatter_median=median)
    assert oracle.success
    assert row["s"] == pytest.approx(np.exp(oracle.x), rel=1e-5)


def test_unit_invariance_mixed_errors_and_constrained_integration():
    cases = {name: (case, opts) for name, case, opts in experiments(1, 2)}
    rows = {}
    for name in ("exact", "units", "mixed", "correlated", "bounded_64_42", "bounded_512_42"):
        case, opts = cases[name]
        row = rows[name] = trial(case, **opts)
        assert "failure" not in row
        assert abs(row["a_error"]) < 0.25 and abs(row["b_error"]) < 0.35
        assert abs(row["s_error"]) < 0.2
    for key in ("a", "b", "s"):
        # Compare in original units, well below sampling errors (~0.02).
        assert rows["units"][key] == pytest.approx(rows["exact"][key], abs=1e-6)
        assert rows["bounded_64_42"][key] == pytest.approx(rows["bounded_512_42"][key], abs=0.03)
    assert selection(1, 0.5) == {"bic": True, "cv_nll": True}


def test_interval_denominators_and_failures():
    row = trial(linear(3))
    no_interval = {k: v for k, v in row.items() if not k.endswith("_cover")}
    records = {"sample": {0: row, 1: no_interval, 2: {"failure": "solver"}}}
    summary = summarize(records)["sample"]
    assert summary["attempts"] == 3 and summary["converged"] == 2
    assert summary["failures"] == {2: "solver"}
    assert summary["s"]["intervals"] == 1


def test_mixed_interpolation_rejection_is_counted_separately():
    row = attempt(trial, linear(6, kind="mixed"), samples=256, scatter_prior="half_cauchy")
    report = summarize({"mixed": {6: row, 7: {"failure": "solver"}}})["mixed"]
    assert report["attempts"] == 2 and report["converged"] == 0
    assert "interpolation" in report["rejected"][6]
    assert report["failures"] == {7: "solver"}
