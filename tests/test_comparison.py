import json

import numpy as np
import pandas as pd
import pytest

import astrafit as af


def sample():
    x = np.linspace(-1, 1, 39)
    y = 1.2 + 0.7 * x + 0.9 * x**2 + 0.08 * np.sin(15 * x)
    return pd.DataFrame(dict(x=x, y=y), index=101 + np.arange(len(x)))


def library():
    return af.EquationLibrary({"line": "a*x+b", "curve": "a*x+b+c*x**2", "bad": "x_99"})


def test_search_provenance_keeps_original_order_and_duplicates():
    source = pd.DataFrame(
        {
            "equation": ["2*x", "x/3", "2*x", "x**2"],
            "loss": [0.9, 0.4, 0.1, 0.6],
            "run": [1, 1, 2, 2],
        },
        index=[4, 2, 9, 7],
    )
    lib = af.EquationLibrary.from_pysr(source)
    assert len(lib.lineage) == 3
    assert lib.lineage.source_rows.iloc[0] == (0, 2)
    assert lib.lineage.selected.tolist() == [False, True, True]
    assert lib.lineage.template_key.nunique() == len(lib)
    assert lib.lineage.tie.all()
    copy = lib.search_archive
    copy.iloc[0, 0] = "mutated"
    pd.testing.assert_frame_equal(lib.search_archive, source)


def test_parallel_order_failures_and_deterministic_quadrature():
    df = sample()
    options = dict(errors={"x": 0.03}, samples=64, integration="quadrature", statistics=False)
    baseline = library().fit(df, **options)
    parallel = library().fit(df, n_jobs=2, **options)
    assert list(parallel.fits) == ["line", "curve"]
    assert parallel.failures == baseline.failures
    for label in parallel.fits:
        np.testing.assert_allclose(
            parallel[label].coordinates, baseline[label].coordinates, rtol=1e-6, atol=1e-7
        )
    pd.testing.assert_frame_equal(
        parallel.rank("nll")[["id", "score"]], baseline.rank("nll")[["id", "score"]]
    )
    with pytest.raises(ValueError, match="Missing predictor"):
        library().fit(df, n_jobs=2, strict=True)
    with pytest.raises(ValueError, match="n_jobs"):
        library().fit(df, n_jobs=0)


def test_resume_partial_and_equivalent_fit(tmp_path, monkeypatch):
    df = sample()
    opts = dict(checkpoint=tmp_path, errors={"x": 0.03}, constraints={"x": (-1, 1)})
    first = af.EquationLibrary({"line": "a*x+b"}).fit(df, **opts)
    assert not first.resumed
    original = af.Model.fit
    calls = []

    def counted(self, *args, **kwargs):
        calls.append(self.equation)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(af.Model, "fit", counted)
    second = library().fit(df, **opts, n_jobs=2)
    assert second.resumed == ["line"] and calls == ["a*x+b+c*x**2"]
    assert set(second.failures) == {"bad"}
    a, b = first["line"], second["line"]
    pd.testing.assert_frame_equal(a.predictions, b.predictions)
    pd.testing.assert_frame_equal(a.covariance, b.covariance)
    np.testing.assert_equal(a.hessian, b.hessian)
    assert a.summary() == b.summary()
    assert a.diagnostics["warnings"] == b.diagnostics["warnings"]
    np.testing.assert_equal(a.stats, b.stats)
    pd.testing.assert_frame_equal(first.rank(), af.rank({"line": b}))
    pd.testing.assert_frame_equal(a.predict({"x": [0.2]}), b.predict({"x": [0.2]}))
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_checkpoint_invalidated_by_data_options_model_and_corruption(tmp_path):
    df = sample()
    opts = dict(checkpoint=tmp_path, statistics=False)
    lib = af.EquationLibrary(["a*x+b"])
    lib.fit(df, **opts)
    assert lib.fit(df, **opts).resumed == ["M0001"]
    assert not lib.fit(df.iloc[::-1], **opts).resumed
    assert not lib.fit(df.assign(x=df.x + 1), **opts).resumed
    assert not lib.fit(df, scatter_median=0.7, **opts).resumed
    assert not af.EquationLibrary(["a*x"]).fit(df, **opts).resumed
    for path in tmp_path.glob("*.json"):
        record = json.loads(path.read_text())
        record["payload"]["z"][0] += 1
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum"):
        lib.fit(df, **opts)
    assert not lib.fit(df, resume=False, **opts).resumed
    with pytest.raises(TypeError, match="callable priors"):
        lib.fit(df, priors={"a": af.Prior(lambda x: -(x**2))}, **opts)


def test_resume_fixed_and_boundary_parameters(tmp_path):
    df = sample()
    lib = af.EquationLibrary(
        {
            "fixed": "1.2+0.7*x+0.9*x**2",
            "limited": af.Model("a*x", bounds={"a": (0, 0.1)}),
        }
    )
    opts = dict(checkpoint=tmp_path, fixed_scatter=0.1)
    first = lib.fit(df, **opts)
    again = lib.fit(df, **opts)
    assert again.resumed == ["fixed", "limited"]
    assert again["limited"].diagnostics["boundary"]
    for k in again.resumed:
        np.testing.assert_equal(first[k].stats, again[k].stats)
        pd.testing.assert_frame_equal(first[k].covariance, again[k].covariance)


def test_nested_selection_repeats_discovery_without_outer_leakage():
    df = sample()
    folds = np.arange(len(df)) % 3
    seen = []

    def discover(train):
        seen.append(train.index.tolist())
        return library()

    opts = dict(
        discover=discover,
        folds=folds,
        inner_folds=2,
        statistics=False,
        criterion=lambda r: r.stats["cv_nll"] + 0.001 * r.complexity,
        errors={"y": (0.01 + df.x.abs() * 0.02, np.full(len(df), 0.03))},
    )
    result = af.EquationLibrary([]).nested_validate(df, **opts)
    assert seen == [df.index[folds != k].tolist() for k in range(3)]
    assert result.stability.loc["a*x+b+c*x**2", "fraction"] == 1
    assert result.stability.loc["a*x+b", "wins"] == 0
    assert result.stability.loc["a*x+b", "eligible_folds"] == 3
    assert result.selections.id.tolist() == ["curve"] * 3
    assert all("bad" in result.failures[(k, None)] for k in range(3))
    assert result.predictions.index.equals(df.index)
    assert result.metrics["nll"] == pytest.approx(result.predictions.nll.mean())
    changed = df.copy()
    changed.loc[folds == 0, "y"] += 20
    other = af.EquationLibrary([]).nested_validate(changed, **opts)
    pd.testing.assert_series_equal(result.selections.iloc[0], other.selections.iloc[0])
    np.testing.assert_equal(
        result.predictions.measured_mean.to_numpy()[folds == 0],
        other.predictions.measured_mean.to_numpy()[folds == 0],
    )


def test_inner_discovery_penalty_tuning_and_positional_predictions():
    df = sample()
    folds = np.arange(len(df)) % 3
    seen = []

    def discover(train):
        seen.append(set(train.index))
        return library()

    result = library().nested_validate(
        df,
        folds=folds,
        inner_folds=np.arange(len(df)) % 2,
        penalties=[0.0, 100.0],
        discover=discover,
    )
    assert len(seen) == len(result.lineage) == 9
    assert len(result.tuning) == 12
    for k in range(3):
        first, second, outer = seen[k * 3 : k * 3 + 3]
        assert first.isdisjoint(second)
        assert first | second == outer == set(df.index[folds != k])
        tuning = result.tuning.query("fold == @k")
        losses = (tuning.nll * tuning.n).groupby(tuning.penalty).sum()
        assert result.selections.loc[k, "penalty"] == losses.idxmin()
    assert result.metrics["rmse"] < 0.1
    assert result.predictions.fold.tolist() == list(folds)


def test_nested_reuses_row_level_measurements_with_duplicate_index():
    df = sample()
    df.index = df.index // 2
    errors = {"x": np.linspace(0.01, 0.02, len(df)), "y": 0.04}
    folds = np.arange(len(df)) % 3
    opts = dict(errors=errors, correlations={("x", "y"): df.x * 0.1}, statistics=False)
    one = af.EquationLibrary(["a*x+b"])
    out = one.nested_validate(df, folds=folds, inner_folds=2, **opts)
    direct = af.Model("a*x+b").cross_validate(df, folds=folds, **opts)
    pd.testing.assert_frame_equal(out.predictions, direct.predictions)
    with pytest.raises(ValueError, match="index differs"):
        one.nested_validate(df, errors={"x": df.x.reset_index(drop=True)})
    with pytest.raises(ValueError, match="training rows"):
        one.nested_validate(df, folds=np.zeros(len(df)))


def test_rank_rejects_unmatched_folds():
    fits = af.EquationLibrary(["a*x+b", "a*x**2+b"]).fit(sample(), statistics=False)
    fits["M0001"].cross_validate(2)
    fits["M0002"].cross_validate(3)
    with pytest.raises(ValueError, match="identical folds"):
        fits.rank("cv_nll")


def test_nested_and_rank_censoring_alignment():
    df = sample()
    status = np.where(df.y < 1.2, "upper", np.where(df.y > 2.2, "lower", "detected"))
    df.y = df.y.clip(1.2, 2.2)
    folds = np.arange(len(df)) % 3
    lib = af.EquationLibrary(["a*x+b"])
    opts = dict(statistics=False, errors={"y": 0.1})
    ranked = lib.fit(df, censoring=status, **opts)
    other = lib.fit(df, **opts)
    with pytest.raises(ValueError, match="censoring"):
        af.rank([ranked["M0001"], other["M0001"]], "nll")
    out = lib.nested_validate(df, censoring=status, folds=folds, inner_folds=2, **opts)
    direct = af.Model("a*x+b").cross_validate(
        df.assign(status=status), folds=folds, censoring="status", **opts
    )
    pd.testing.assert_frame_equal(out.predictions, direct.predictions)
    assert out.metrics["nll"] == pytest.approx(direct.metrics["nll"])
