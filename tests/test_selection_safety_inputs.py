"""Measurement matching and discovery provenance for equation comparisons."""

import warnings

import numpy as np
import pandas as pd
import pytest

import astrafit as af


def data():
    x = np.linspace(-1, 1, 30)
    z = 0.7 * x + 0.2 * np.cos(7 * x)
    return pd.DataFrame({"x": x, "z": z, "y": x + 0.11 * np.sin(14 * x)})


@pytest.fixture(scope="module")
def mismatched():
    return af.EquationLibrary({"x": "x", "z": "z"}).fit(
        data(), fixed_scatter=0.2, strict=True
    )


def test_comparison_requires_an_explicit_goal_for_different_features(mismatched):
    with pytest.warns(UserWarning, match="different measured inputs"):
        ranked = mismatched.rank("bic")
    assert not ranked.same_inputs.any()
    assert dict(zip(ranked.id, ranked.predictors)) == {"x": ("x",), "z": ("z",)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictive = mismatched.rank("bic", comparison="predictive")
    pd.testing.assert_frame_equal(ranked, predictive)
    with pytest.raises(ValueError, match="Structural"):
        mismatched.pareto_front(comparison="structural")
    with pytest.raises(ValueError, match="comparison"):
        mismatched.rank(comparison="auto-fit")
    for criterion in ("joint_log_likelihood", "joint_log_evidence", "ml_joint_log_likelihood",
                      "predictor_log_evidence", "ml_predictor_log_likelihood"):
        with pytest.raises(ValueError, match="same measured inputs"):
            mismatched.rank(criterion, comparison="predictive")


def test_structural_comparison_matches_measurements_by_name():
    df = data()
    errors = {"x": 0.05, "z": 0.15, "y": 0.1}
    options = dict(errors=errors, correlations={("x", "z"): 0.3}, fixed_scatter=0.2)
    models = af.EquationLibrary({
        "reduced": af.Model("x + b*z", fixed={"b": 0}),
        "full": "b*z + x",
    })
    fits = models.fit(df, strict=True, **options)
    ranked = fits.rank("nll", comparison="structural")
    assert len(ranked) == 2 and ranked.same_inputs.all()
    assert fits.rank("joint_log_likelihood").same_inputs.all()
    # Keep the target, its order, and all names identical. Change just one input.
    for different in (
        af.fit("x + z", df.assign(z=df.z + 0.1), **options),
        af.fit("x + z", df, **dict(options, errors={**errors, "x": 0.06})),
        af.fit("x + z", df, **dict(options, correlations={("x", "z"): -0.3})),
        af.fit("x + z", df, **dict(options, errors={**errors, "y": 0.2})),
    ):
        with pytest.raises(ValueError, match="Structural"):
            af.rank([fits["full"], different], "nll", comparison="structural")


def test_calibration_and_nested_paths_honor_input_guard():
    models = af.EquationLibrary(["x", "z"])
    df = data()
    results = models.fit(df, fixed_scatter=0.2, strict=True)
    results.cross_validate(2, statistics=True)
    with pytest.raises(ValueError, match="Structural"):
        results.calibrate(comparison="structural")
    assert not results.calibrate(comparison="predictive").same_inputs.any()
    for penalties in (None, [0.0]):
        with pytest.raises(ValueError, match="Structural"):
            models.nested_validate(
                df, folds=2, inner_folds=2, fixed_scatter=0.2, comparison="structural",
                penalties=penalties,
            )


def test_fixed_archive_requires_independent_data_for_nested_validation():
    lib = af.EquationLibrary.from_pysr(pd.DataFrame({"equation": ["x"]}))
    df = data()
    opts = dict(folds=3, inner_folds=2, fixed_scatter=0.2)
    with pytest.raises(ValueError, match="archive_independent"):
        lib.nested_validate(df, **opts)
    with pytest.raises(ValueError, match="archive_independent"):
        lib.nested_validate(df, archive_independent="False", **opts)
    with pytest.raises(ValueError, match="reusing the original archive"):
        lib.nested_validate(df, discover=lambda train: lib, penalties=[0.0], **opts)
    with pytest.raises(ValueError, match="reusing the original archive"):
        af.EquationLibrary([]).nested_validate(
            df, discover=lambda train: lib, penalties=[0.0], **opts
        )
    with pytest.warns(UserWarning, match="archive fixed"):
        lib.fit(df, cv=2, fixed_scatter=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = lib.nested_validate(df, archive_independent=True, **opts)
    assert result.selections.discovery.eq("independent_archive").all()
    assert result.candidates.score_source.eq("inner_cv").all()


def test_discovery_scope_and_position_log_with_duplicate_index():
    df = data()
    positions = np.arange(len(df))
    df["row_id"] = positions
    df.index = positions // 2
    seen = []

    def discover(train):
        seen.append(tuple(train.row_id))
        return af.EquationLibrary.from_pysr(pd.DataFrame({"equation": ["x"]}))

    opts = dict(
        discover=discover, folds=positions % 3, inner_folds=positions % 2,
        fixed_scatter=0.2, comparison="structural",
    )
    lib = af.EquationLibrary([])
    with pytest.warns(UserWarning, match="inner validation rows"):
        out = lib.nested_validate(df, **opts)
    assert len(seen) == 3 and out.selections.discovery.eq("outer_train").all()
    assert out.candidates.score_source.eq("inner_cv_after_discovery").all()
    assert out.metrics["nll"] == pytest.approx(out.predictions.nll.mean())
    seen.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nested = lib.nested_validate(df, penalties=[0.0, 1.0], **opts)
    assert len(seen) == len(nested.lineage) == 9
    for ((fold, part), lineage), rows in zip(nested.lineage.items(), seen, strict=True):
        expected = positions[positions % 3 != fold]
        if part is not None:
            expected = expected[expected % 2 != part]
        assert tuple(expected) == rows == lineage.attrs["training_positions"]
    assert nested.selections.discovery.eq("inner_train").all()
    assert nested.selections.score_source.eq("outer_train_symbolic").all()
    assert nested.tuning.score_source.eq("inner_validation").all()
    assert nested.candidates.same_inputs.all()
    assert nested.predictions.index.equals(df.index)
