"""Compare fits on one common response and identical observations."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import warnings
from weakref import WeakSet

import numpy as np
import pandas as pd
import torch

from . import _checkpoint
from .data import as_bounds, resolve_device, tensor
from .model import Model, _alert, _metrics, _warn_fit
from .symbolic import Formula, parameterize, simplify


_OPTIONAL_LOG_SCORES = {
    "joint_log_evidence",
    "predictor_log_evidence",
    "ml_joint_log_likelihood",
    "ml_predictor_log_likelihood",
}
_JOINT_OR_PREDICTOR = _OPTIONAL_LOG_SCORES | {"joint_log_likelihood"}
_MAXIMIZE = _JOINT_OR_PREDICTOR | {
    "log_evidence",
    "conditional_evidence",
    "log_likelihood",
}


def _higher(criterion, maximize):
    if maximize is not None:
        return maximize
    return isinstance(criterion, str) and criterion.lower() in _MAXIMIZE


def _censoring(result):
    frame = result.predictions
    if "censoring" in frame:
        return frame.censoring.to_numpy()
    return np.full(len(frame), "detected")


def _same_inputs(left, right):
    """Compare the resolved measurements in a common column order."""
    a, b = left._engine.data, right._engine.data
    if set(a.names) != set(b.names):
        return False
    # A population model can include exact predictors in the joint density.
    if {a.names[i] for i in left._engine.cols} != {b.names[i] for i in right._engine.cols}:
        return False
    order = None
    if a.names != b.names:
        order = torch.tensor([b.names.index(k) for k in a.names], device=b.values.device)
    for key in ("values", "minus", "plus", "covariance"):
        x, y = getattr(a, key), getattr(b, key)
        if order is not None:
            y = y.index_select(1, order)
            if key == "covariance":
                y = y.index_select(2, order)
        if not torch.equal(x, y.to(x.device)):
            return False
    return True


def _validate_comparison(comparison):
    if comparison not in ("auto", "structural", "predictive"):
        raise ValueError("comparison must be 'auto', 'structural' or 'predictive'")


def _check_inputs(fits, comparison, criterion=None):
    _validate_comparison(comparison)
    if all(_same_inputs(fits[0], fit) for fit in fits[1:]):
        return True
    if isinstance(criterion, str) and criterion.lower() in _JOINT_OR_PREDICTOR:
        raise ValueError("Joint and predictor log scores require the same measured inputs")
    if comparison == "structural":
        raise ValueError(
            "Structural comparisons require the same measured inputs. Retain every predictor "
            "and fix the excluded coefficient to zero in the reduced equation"
        )
    if comparison == "auto":
        warnings.warn(
            "Candidates use different measured inputs. A better score may reflect additional "
            "predictive information. Set comparison='structural' to require matched inputs "
            "or comparison='predictive' to compare the available features.",
            UserWarning,
            stacklevel=3,
        )
    return False


def _score_basis(criterion, estimator):
    if callable(criterion):
        return "custom"
    key = criterion.lower()
    if key in ("aic", "bic", "aic_cond", "bic_cond") or key.startswith("ml_"):
        return "ML"
    if "evidence" in key or key in ("symbolic", "bic_sr", "bic_i_cond", "bic_i_sr"):
        return "Laplace"
    if key.startswith("cv_"):
        return "cross-validation"
    return estimator.upper()


def rank(
    results, criterion="bic", *, maximize=None, penalty=0.0, include_failed=False, comparison="auto"
):
    """Return sorted results. Callables receive one FitResult and default to minimizing.

    The default warns about differing inputs. Structural comparisons require the same
    measurements. Predictive comparisons allow candidates to use different features.
    Fit warnings accompany each row. See table.attrs["omitted"] for excluded IDs.
    """
    omitted = {}
    cv_failures = {}
    if isinstance(results, Results):
        omitted.update(results.failures)
        if isinstance(criterion, str) and criterion.lower().startswith("cv_"):
            cv_failures = results.cv_failures
        results = results.fits
    items = results.items() if hasattr(results, "items") else enumerate(results)
    rows = []
    eligible = []
    common = None
    common_folds = None
    for label, result in items:
        if common is None:
            common = result
        elif (
            common.model.target != result.model.target
            or not common.predictions.observed.equals(result.predictions.observed)
            or not np.array_equal(_censoring(common), _censoring(result))
        ):
            raise ValueError("Compare identical responses and censoring on the same rows")
        if not include_failed and not result.converged:
            omitted[label] = "fit did not converge"
            continue
        if isinstance(criterion, str) and criterion.lower().startswith("cv_") and result.cv:
            folds = result.cv.predictions.fold
            if common_folds is not None and not common_folds.equals(folds):
                raise ValueError("Compare cross-validation scores on identical folds")
            common_folds = folds
        # Missing auxiliary fits have no log score. Keep unknown criteria
        # as errors, including errors raised by user-supplied callables.
        if isinstance(criterion, str) and criterion.lower() in _OPTIONAL_LOG_SCORES:
            score = result.stats.get(criterion.lower(), math.nan)
        else:
            score = result.score(criterion, penalty=penalty)
        if include_failed or (result.converged and np.isfinite(score)):
            eligible.append(result)
            d = result.diagnostics
            alerts = tuple(d["warnings"])
            rows.append(
                dict(
                    id=label,
                    score=score,
                    score_basis=_score_basis(criterion, result.estimator),
                    n_warnings=len(alerts),
                    warnings=alerts,
                    equation=result.model.equation,
                    fitted_equation=result.fitted_equation,
                    predictors=result._engine.data.names[:-1],
                    estimator=result.estimator,
                    population=d["population"],
                    integration_method=d["integration_method"],
                    recommended_integration=d["recommended_integration"],
                    skewed_predictors=d["skewed_predictors"],
                    map_ml_disagreement=d["map_ml_disagreement"],
                    fixed_exponents=d.get("fixed_exponents", ()),
                    refitted_exponents=d.get("refitted_exponents", ()),
                    converged=result.converged,
                    **result.stats,
                )
            )
        else:
            omitted[label] = cv_failures.get(label, "nonfinite score")
    if not rows:
        raise ValueError("No eligible results. Check convergence, statistics and criterion")
    table = pd.DataFrame(rows)
    table["same_inputs"] = _check_inputs(eligible, comparison, criterion)
    table["n_omitted"] = len(omitted)
    if omitted:
        _warn_fit(
            f"Ranking omitted {len(omitted)} candidate(s). See table.attrs['omitted'] "
            "for IDs and reasons before selecting a winner."
        )
    ranked = table.sort_values(
        ["score", "complexity"],
        ascending=[not _higher(criterion, maximize), True],
        kind="stable",
        ignore_index=True,
    )
    ranked.attrs["omitted"] = omitted
    return ranked


def pareto_front(results, criterion="bic", **kwargs):
    """Keep nondominated (complexity, score) pairs, retaining exact ties."""
    table = rank(results, criterion, **kwargs)
    return _front(table, criterion, kwargs.get("maximize"))


def _front(table, criterion, maximize):
    # A missing score cannot establish a Pareto trade-off, even when the
    # caller wants to include finite scores from unconverged optimizations.
    table = table[np.isfinite(table.score)]
    direction = -1 if _higher(criterion, maximize) else 1
    x, y = table.complexity.to_numpy(), direction * table.score.to_numpy()
    keep = [not ((x <= a) & (y <= b) & ((x < a) | (y < b))).any() for a, b in zip(x, y)]
    return table[keep].sort_values("complexity", ignore_index=True)


def _envelope(rows):
    hull = []
    for complexity, score, label in sorted(rows, key=lambda r: (-r[0], r[1])):
        if hull and hull[-1][1] == complexity:
            continue
        while hull:
            left, old, previous, _ = hull[-1]
            point = (score - previous) / (2 * (old - complexity))
            if point > left:
                break
            hull.pop()
        hull.append((point if hull else 0.0, complexity, score, label))
    return hull


class Results:
    """Successful fits, failures and the source-to-template mapping."""

    def __init__(self, fits, failures, lineage):
        self.fits, self.failures, self.lineage = fits, failures, lineage
        self.cv_failures = {}
        self.resumed = []

    def __getitem__(self, label):
        return self.fits[label]

    def __len__(self):
        return len(self.fits)

    def rank(self, criterion="bic", **kwargs):
        return rank(self, criterion, **kwargs)

    def pareto_front(self, criterion="bic", **kwargs):
        return pareto_front(self, criterion, **kwargs)

    def cross_validate(self, folds=5, *, random_state=42, statistics=False):
        if "source_row" in self.lineage:
            warnings.warn(
                "Cross-validation holds the supplied search archive fixed. If these rows "
                "informed discovery, use nested_validate with a training-only discover callback.",
                UserWarning,
                stacklevel=2,
            )
        return self._cross_validate(folds, random_state, statistics)

    def _cross_validate(self, folds, random_state, statistics):
        self.cv_failures = {}
        for label, result in self.fits.items():
            try:
                result.cross_validate(folds, random_state=random_state, statistics=statistics)
            except (RuntimeError, ArithmeticError, ValueError) as exc:
                self.cv_failures[label] = str(exc)
                result.cv = None
                result.stats.update(
                    {"cv_" + k: np.nan for k in ("rmse", "nll", "wrmse", "coverage", "bias")}
                )
        return self

    def calibrate(self, *, comparison="auto"):
        """Enumerate all winner intervals of -2 log Z_cond + 2 lambda complexity."""
        valid = {label: r.cv for label, r in self.fits.items() if r.cv is not None}
        if not valid:
            raise ValueError("Run cross_validate(statistics=True) before calibration")
        folds = next(iter(valid.values())).predictions.fold
        if not all(cv.predictions.fold.equals(folds) for cv in valid.values()):
            raise ValueError("All models require identical validation folds")
        same_inputs = _check_inputs([self.fits[k] for k in valid], comparison)
        hulls = {}
        for f in pd.unique(folds):
            rows = []
            for label, cv in valid.items():
                train = cv.fits[f]
                score = train.stats["neg2log_evidence"]
                if train.converged and math.isfinite(score):
                    rows.append((train.complexity, score, label))
            if not rows:
                raise ValueError(
                    "No valid training evidence. Run cross_validate(statistics=True) with MAP"
                )
            hulls[f] = _envelope(rows)
        cuts = sorted({v[0] for hull in hulls.values() for v in hull})
        path = []
        for lo, hi in zip(cuts, cuts[1:] + [math.inf]):
            lam = (
                0.0 if lo == 0 else ((lo + hi) / 2 if np.isfinite(hi) else lo + max(1.0, lo * 0.01))
            )
            winners = {}
            nll = 0.0
            for f, hull in hulls.items():
                name = next(row[-1] for row in reversed(hull) if row[0] <= lam)
                winners[f"fold_{f}"] = name
                nll += valid[name].predictions.loc[folds == f, "nll"].sum()
            path.append(dict(lower=lo, upper=hi, penalty=lam, nll=nll / len(folds), **winners))
        path = pd.DataFrame(path)
        path["chosen"] = path.index == path.nll.idxmin()
        path["same_inputs"] = same_inputs
        return path

    def plot_pareto(self, criterion="bic", *, ax=None, **kwargs):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        table = self.rank(criterion, **kwargs)
        front = _front(table, criterion, kwargs.get("maximize"))
        ax.scatter(table.complexity, table.score, c="#7796b4", alpha=0.6)
        ax.plot(front.complexity, front.score, "o-", color="#097662")
        ax.set(
            xlabel="Expression complexity",
            ylabel=criterion if isinstance(criterion, str) else "Custom score",
        )
        return ax


class EquationLibrary:
    """Batch fit named models or convert an archive of numerical search equations."""

    def __init__(self, equations, *, target="y"):
        self.target = target
        self.models = {}
        self._raw = None
        if isinstance(equations, str):
            equations = [equations]
        items = (
            equations.items()
            if hasattr(equations, "items")
            else ((f"M{i:04d}", eq) for i, eq in enumerate(equations, 1))
        )
        for label, eq in items:
            model = eq if isinstance(eq, Model) else Model(eq, target=target)
            if model.target != target:
                raise ValueError("Use a common response")
            self.models[label] = model
        self.lineage = pd.DataFrame(
            [
                dict(
                    id=label,
                    source_id=label,
                    selected=True,
                    original=model.equation,
                    template=model.equation,
                    fixed_exponents=model.fixed_exponents,
                    refitted_exponents=model.refitted_exponents,
                )
                for label, model in self.models.items()
            ]
        )

    @classmethod
    def from_pysr(cls, source, *, tie=True, target="y", refit_exponents=False):
        """Read a PySR object, equations_ DataFrame, CSV or CSV.gz without Julia.

        Numeric powers stay fixed unless refit_exponents=True frees fractional
        literals. Check the base has positive support before refitting a power.
        """
        table = getattr(source, "equations_", source)
        if isinstance(table, (str, Path)):
            table = pd.read_csv(table)
        if not isinstance(table, pd.DataFrame) or "equation" not in table:
            raise ValueError("Supply a single-output search table with an equation column")
        library = cls([], target=target)
        library._raw = table.copy()
        library._tie = tie
        library._refit_exponents = refit_exponents
        return library.simplify()

    @property
    def search_archive(self):
        """All input search rows, including duplicates and extra metadata."""
        return None if self._raw is None else self._raw.copy()

    def simplify(self):
        if self._raw is None:
            # Explicit coefficient names and user-specified priors are part of a model.
            keys = {}
            retained = {}
            records = []
            for label, model in self.models.items():
                key = (
                    simplify(model.equation),
                    id(model.domain),
                    repr({k: v for k, v in vars(model).items() if k != "equation"}),
                )
                rep = keys.setdefault(key, label)
                records.append(
                    dict(
                        id=rep,
                        source_id=label,
                        selected=(label == rep),
                        original=model.equation,
                        template=key[0],
                        fixed_exponents=model.fixed_exponents,
                        refitted_exponents=model.refitted_exponents,
                    )
                )
                retained[rep] = self.models[rep]
            self.models = retained
            self.lineage = pd.DataFrame(records)
            return self
        records = []
        keys = {}
        raw = self._raw.reset_index(drop=True)
        templates = {}
        positions = raw.groupby("equation", sort=False).indices
        for i, row in raw.drop_duplicates("equation").iterrows():
            item = parameterize(
                row.equation, tie=self._tie, refit_exponents=self._refit_exponents
            )
            templates[i] = item
            key = item.key
            label = keys.setdefault(key, f"M{len(keys)+1:04d}")
            records.append(
                dict(
                    id=label,
                    source_row=i,
                    source_rows=tuple(map(int, positions[row.equation])),
                    template_key=key,
                    tie=self._tie,
                    fixed_exponents=item.fixed_exponents,
                    refitted_exponents=item.refitted_exponents,
                    original=item.original,
                    template=item.equation,
                    initial=item.initial,
                    complexity=row.get("complexity", item.complexity),
                    loss=row.get("loss", np.nan),
                )
            )
        if not records:
            raise ValueError("Empty search table")
        self.lineage = pd.DataFrame(records)
        best = self.lineage.sort_values(["complexity", "loss", "source_row"]).drop_duplicates("id")
        self.lineage["selected"] = self.lineage.index.isin(best.index)
        self.models = {
            r.id: Model._from_template(
                templates[r.source_row], target=self.target, complexity=r.complexity,
            )
            for r in best.itertuples()
        }
        return self

    def validate_templates(self, data, *, rtol=1.0e-9, atol=1.0e-9):
        """Check predictions before and after search simplification, at original seeds."""
        if self._raw is None:
            raise ValueError("Use a numeric search archive for initialization checks")
        df = pd.DataFrame(data)
        for row in self.lineage.itertuples():

            def evaluate(expr, p):
                f = Formula(expr, df.columns, self.target, list(p))
                return f(tensor(df[list(f.variables)].to_numpy(dtype=float)), list(p.values()))

            a, b = evaluate(row.original, {}), evaluate(row.template, row.initial)
            if not torch.isfinite(a).all() or not torch.allclose(a, b, rtol=rtol, atol=atol):
                raise ValueError(f"Source row {row.source_row} failed the template check")
        return True

    def __len__(self):
        return len(self.models)

    def fit(
        self,
        data,
        errors=None,
        *,
        strict=False,
        cv=None,
        n_jobs=1,
        checkpoint=None,
        resume=True,
        device="cpu",
        **kwargs,
    ):
        """Fit in library order, optionally using threads and per-model JSON checkpoints."""
        if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)) or n_jobs < 1:
            raise ValueError("n_jobs must be a positive integer")
        # Pin unindexed CUDA requests before starting threads and hashing checkpoints.
        kwargs["device"] = str(resolve_device(device))
        frame = pd.DataFrame(data)
        columns = frame.columns
        if "constraints" in kwargs:
            constraints = as_bounds(kwargs["constraints"])
            if any(set(b.weights) - set(columns) for b in constraints):
                raise ValueError("A shared bound references a missing column")
            kwargs["constraints"] = constraints
        paths = (
            _checkpoint.checkpoint_paths(checkpoint, frame, errors, kwargs, self.models)
            if checkpoint is not None
            else {}
        )

        def run(label):
            model = self.models[label]
            path = paths.get(label)
            reuse = path is not None and resume and path.exists()
            try:
                params = kwargs.copy()
                # Preserve legacy filtering for libraries of bounds alone.
                # Combined regions must be applicable in their entirety.
                if ("constraints" in params and not params.get("exclude", model.exclude)
                        and params.get("domain", model.domain) is None):
                    formula = Formula(model.equation, columns, self.target, model.parameters)
                    active = set(formula.variables)
                    params["constraints"] = [b for b in constraints if set(b.weights) <= active]
                if reuse:
                    prepared = model._prepare(frame, errors, **params)
                else:
                    result = model.fit(frame, errors, **params)
            except (
                RuntimeError,
                ArithmeticError,
                ValueError,
                KeyError,
                np.linalg.LinAlgError,
            ) as exc:
                if strict:
                    raise
                return label, None, str(exc), False
            # Checkpoint errors are distinct from model failures. Never silently skip them.
            if reuse:
                result = _checkpoint.restore(path, model, prepared)
                _alert(result)
            elif path is not None and result.converged:
                _checkpoint.save(path, result)
            return label, result, None, reuse

        if n_jobs == 1:
            rows = list(map(run, self.models))
        else:
            # Initialize SciPy's process-wide Sobol direction table before starting workers.
            from scipy.stats import qmc

            qmc.Sobol(1, seed=0)
            with ThreadPoolExecutor(max_workers=int(n_jobs)) as pool:
                rows = list(pool.map(run, self.models))
        fits = {k: fit for k, fit, _, _ in rows if fit is not None}
        failures = {k: error for k, _, error, _ in rows if error is not None}
        results = Results(fits, failures, self.lineage.copy())
        results.resumed = [k for k, _, _, reused in rows if reused]
        return results.cross_validate(cv) if cv is not None else results

    def nested_validate(
        self,
        data,
        errors=None,
        *,
        folds=5,
        inner_folds=3,
        random_state=42,
        discover=None,
        criterion="cv_nll",
        maximize=None,
        penalties=None,
        comparison="auto",
        archive_independent=False,
        **kwargs,
    ):
        """Score the selection procedure on untouched outer folds.

        With penalties, retune the symbolic penalty by inner validation NLL,
        rerunning discovery on each inner training set. Otherwise select among
        each outer training library's fixed candidates by inner CV. Declare
        archive_independent=True only for a fixed archive obtained independently
        of these observations. For estimates of performance use the outer metrics.
        """
        if "cv" in kwargs:
            raise ValueError("Use inner_folds and folds for nested validation")
        _validate_comparison(comparison)
        if discover is None and self._raw is not None and archive_independent is not True:
            raise ValueError(
                "A supplied search archive may already have seen the outer test rows. "
                "Pass a training-only discover callback or set archive_independent=True "
                "for an archive obtained independently of these observations"
            )
        if "constraints" in kwargs:
            kwargs["constraints"] = as_bounds(kwargs["constraints"])
        if penalties is not None:
            if criterion != "cv_nll" or maximize is not None:
                raise ValueError("Symbolic penalties are tuned by minimum inner cv_nll")
            penalties = np.asarray(list(penalties), dtype=float)
            if (
                penalties.ndim != 1
                or not penalties.size
                or not np.isfinite(penalties).all()
                or (penalties < 0).any()
            ):
                raise ValueError("Supply a nonempty grid of finite nonnegative penalties")
            if not kwargs.get("statistics", True) or kwargs.get("estimator", "map") != "map":
                raise ValueError("Symbolic penalties require MAP and statistics=True")
        elif not callable(criterion) and not criterion.lower().startswith("cv_"):
            raise ValueError("Choose a cv_ criterion or a callable using inner CV results")

        if discover is None:
            discovery = "independent_archive" if self._raw is not None else "fixed"
        elif penalties is None:
            discovery = "outer_train"
            warnings.warn(
                "Discovery sees the inner validation rows. Inner scores can be optimistic. "
                "Report outer metrics and use a penalties grid to repeat discovery inside "
                "each inner split.",
                UserWarning,
                stacklevel=2,
            )
        else:
            discovery = "inner_train"
        score_source = "outer_train_symbolic" if penalties is not None else "inner_cv"
        if callable(criterion):
            score_source = "custom"
        elif discovery == "outer_train":
            score_source = "inner_cv_after_discovery"

        frame = pd.DataFrame(data)
        rng = np.random.default_rng(random_state)
        rows = np.arange(len(frame))
        labels = _labels(folds, rows, frame, rng)
        measurements = {"errors": errors}
        for name in ("correlations", "covariance", "censoring"):
            if name in kwargs:
                measurements[name] = kwargs.pop(name)
        selections, predictions, tuning, candidates = [], [], [], []
        fits, lineage, failures = {}, {}, {}
        search_libraries = WeakSet()

        def train_library(train, key, *, cv=None):
            training = frame.iloc[train]
            lib = self if discover is None else discover(training.copy())
            if not isinstance(lib, EquationLibrary) or lib.target != self.target:
                raise ValueError("discover must return an EquationLibrary with the same target")
            if discover is not None and lib._raw is not None:
                if lib is self or lib in search_libraries:
                    raise ValueError(
                        "discover must repeat the search instead of reusing the original archive"
                    )
                search_libraries.add(lib)
            batch = lib.fit(training, **_subset(measurements, frame, train), **kwargs)
            if cv is not None:
                # The archive's provenance has already been resolved for this split.
                batch._cross_validate(cv, random_state, statistics=False)
            lineage[key] = batch.lineage
            lineage[key].attrs["training_positions"] = tuple(map(int, train))
            errors = dict(batch.failures)
            for name, result in batch.fits.items():
                if not result.converged:
                    errors[name] = result.diagnostics["message"]
            errors.update(batch.cv_failures)
            if errors:
                failures[key] = errors
            return batch

        def predict(winner, test):
            return winner.predict(frame.iloc[test], **_subset(measurements, frame, test))

        for fold in pd.unique(labels):
            train, test = rows[labels != fold], rows[labels == fold]
            inner = _labels(inner_folds, train, frame, rng)
            penalty = None
            if penalties is None:
                batch = train_library(train, (fold, None), cv=inner)
                eligible = {k: fit for k, fit in batch.fits.items() if fit.cv is not None}
                ranked = rank(eligible, criterion, maximize=maximize, comparison=comparison)
            else:
                losses = np.zeros(len(penalties))
                for part in pd.unique(inner):
                    valid = train[inner == part]
                    subset = train_library(train[inner != part], (fold, part))
                    cache = {}
                    for i, value in enumerate(penalties):
                        chosen = subset.rank("symbolic", penalty=value, comparison=comparison).iloc[0]
                        name = chosen["id"]
                        if name not in cache:
                            cache[name] = predict(subset[name], valid).nll.to_numpy().sum()
                        losses[i] += cache[name]
                        tuning.append(
                            dict(
                                fold=fold,
                                inner_fold=part,
                                penalty=value,
                                id=name,
                                predictors=chosen.predictors,
                                same_inputs=chosen.same_inputs,
                                score_source="inner_validation",
                                n=len(valid),
                                nll=cache[name] / len(valid),
                            )
                        )
                if not np.isfinite(losses).all():
                    raise ValueError(f"Nonfinite inner log loss in fold {fold}")
                penalty = float(penalties[losses.argmin()])
                batch = train_library(train, (fold, None))
                ranked = batch.rank("symbolic", penalty=penalty, comparison=comparison)
            name = ranked.at[0, "id"]
            winner = fits[fold] = batch[name]
            candidates.append(
                ranked[["id", "equation", "score", "predictors", "same_inputs"]].assign(
                    fold=fold, rank=ranked.index + 1, discovery=discovery, score_source=score_source
                )
            )
            report = predict(winner, test)
            predictions.append(report.assign(fold=fold, _position=test))
            selections.append(
                dict(
                    fold=fold,
                    id=name,
                    equation=winner.model.equation,
                    penalty=penalty,
                    score=ranked.at[0, "score"],
                    predictors=ranked.at[0, "predictors"],
                    same_inputs=ranked.at[0, "same_inputs"],
                    discovery=discovery,
                    score_source=score_source,
                    n_train=len(train),
                    n_test=len(test),
                )
            )
        table = pd.concat(predictions).sort_values("_position").drop(columns="_position")
        return NestedResult(
            table,
            _metrics(table),
            pd.DataFrame(selections),
            fits,
            lineage,
            failures,
            pd.DataFrame(tuning),
            pd.concat(candidates, ignore_index=True),
        )


def _labels(folds, rows, frame, rng):
    if isinstance(folds, (int, np.integer)):
        if not 2 <= folds <= len(rows):
            raise ValueError("Fold count must be between two and the training sample size")
        labels = rng.permutation(len(rows)) % folds
    else:
        if isinstance(folds, pd.Series) and not folds.index.equals(frame.index):
            raise ValueError("Fold index differs from data")
        labels = np.asarray(folds)
        if labels.shape != (len(frame),) or pd.isna(labels).any():
            raise ValueError("Supply one nonmissing fold label per input row")
        labels = labels[rows]
    if len(rows) < 3 or len(rows) - pd.Series(labels).value_counts().max() < 2:
        raise ValueError("At least two training rows per fold are required")
    return labels


def _subset(measurements, frame, rows):
    """Slice observation-level fields, preserving scalars and column references."""

    def subset(x, pair=False):
        if pair and isinstance(x, tuple) and len(x) == 2:
            return tuple(subset(v) for v in x)
        if isinstance(x, pd.Series):
            if not x.index.equals(frame.index):
                raise ValueError("Series index differs from data")
            return x.iloc[rows]
        if x is None or np.ndim(x) == 0:
            return x
        values = np.asarray(x)
        if len(values) == 1:
            return values
        if len(values) != len(frame):
            raise ValueError("Measurement arrays must align with input rows")
        return values[rows]

    out = {}
    for key, spec in measurements.items():
        if spec is None or key == "censoring":
            out[key] = subset(spec)
        else:
            out[key] = {k: subset(v, key == "errors") for k, v in spec.items()}
    return out


@dataclass
class NestedResult:
    """Out-of-fold predictions, selection decisions and search provenance."""

    predictions: pd.DataFrame
    metrics: dict
    selections: pd.DataFrame
    fits: dict
    lineage: dict
    failures: dict
    tuning: pd.DataFrame
    candidates: pd.DataFrame

    @property
    def stability(self):
        """Outer selection frequencies by equation text, independent of transient search IDs."""
        eligible = self.candidates.groupby("equation", sort=False).fold.nunique()
        wins = self.selections.equation.value_counts().reindex(eligible.index, fill_value=0)
        return pd.DataFrame(
            dict(
                wins=wins,
                fraction=wins / len(self.selections),
                eligible_folds=eligible,
                fraction_when_eligible=wins / eligible,
            )
        ).sort_values("wins", ascending=False, kind="stable")
