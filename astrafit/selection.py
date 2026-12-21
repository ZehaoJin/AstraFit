"""Compare fits on one common response and identical observations."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import as_bounds, tensor
from .model import Model
from .symbolic import Formula, parameterize, simplify


def _higher(criterion, maximize):
    if maximize is not None:
        return maximize
    return isinstance(criterion, str) and criterion.lower() in (
        "log_evidence",
        "conditional_evidence",
        "log_likelihood",
    )


def rank(results, criterion="bic", *, maximize=None, penalty=0.0, include_failed=False):
    """Return sorted results. Callables receive one FitResult and default to minimizing."""
    if isinstance(results, Results):
        results = results.fits
    items = results.items() if hasattr(results, "items") else enumerate(results)
    rows = []
    common = None
    for label, result in items:
        if common is None:
            common = result
        elif common.model.target != result.model.target or not common.predictions.observed.equals(
            result.predictions.observed
        ):
            raise ValueError("Compare identical responses on the same rows")
        score = result.score(criterion, penalty=penalty)
        if include_failed or (result.converged and np.isfinite(score)):
            rows.append(
                dict(
                    id=label,
                    equation=result.model.equation,
                    fitted_equation=result.fitted_equation,
                    score=score,
                    converged=result.converged,
                    **result.stats,
                )
            )
    if not rows:
        raise ValueError("No eligible results. Check convergence, statistics and criterion")
    return pd.DataFrame(rows).sort_values(
        ["score", "complexity"],
        ascending=[not _higher(criterion, maximize), True],
        kind="stable",
        ignore_index=True,
    )


def pareto_front(results, criterion="bic", **kwargs):
    """Keep nondominated (complexity, score) pairs, retaining exact ties."""
    table = rank(results, criterion, **kwargs)
    direction = -1 if _higher(criterion, kwargs.get("maximize")) else 1
    x, y = table.complexity.to_numpy(), direction * table.score.to_numpy()
    keep = [not ((x <= a) & (y <= b) & ((x < a) | (y < b))).any() for a, b in zip(x, y)]
    return table[keep].sort_values("complexity", ignore_index=True)


def _envelope(rows):
    hull = []
    for complexity, score, label in sorted(rows, key=lambda r: (-r[0], r[1], r[2])):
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

    def __getitem__(self, label):
        return self.fits[label]

    def __len__(self):
        return len(self.fits)

    def rank(self, criterion="bic", **kwargs):
        return rank(self, criterion, **kwargs)

    def pareto_front(self, criterion="bic", **kwargs):
        return pareto_front(self, criterion, **kwargs)

    def cross_validate(self, folds=5, *, random_state=42, statistics=False):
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

    def calibrate(self):
        """Enumerate all winner intervals of -2 log Z_cond + 2 lambda complexity."""
        valid = {label: r.cv for label, r in self.fits.items() if r.cv is not None}
        if not valid:
            raise ValueError("Run cross_validate(statistics=True) before calibration")
        folds = next(iter(valid.values())).predictions.fold
        if not all(cv.predictions.fold.equals(folds) for cv in valid.values()):
            raise ValueError("All models require identical validation folds")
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
                0.0
                if lo == 0
                else ((lo + hi) / 2 if np.isfinite(hi) else lo + max(1.0, lo * 0.01))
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
        return path

    def plot_pareto(self, criterion="bic", *, ax=None, **kwargs):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        table = self.rank(criterion, **kwargs)
        front = self.pareto_front(criterion, **kwargs)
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
                dict(id=label, original=model.equation, template=model.equation)
                for label, model in self.models.items()
            ]
        )

    @classmethod
    def from_pysr(cls, source, *, tie=True, target="y"):
        """Accept a PySR object, equations_ DataFrame, CSV or CSV.gz. No Julia required."""
        table = getattr(source, "equations_", source)
        if isinstance(table, (str, Path)):
            table = pd.read_csv(table)
        if not isinstance(table, pd.DataFrame) or "equation" not in table:
            raise ValueError("Supply a single-output search table with an equation column")
        library = cls([], target=target)
        library._raw = table.copy()
        library._tie = tie
        return library.simplify()

    def simplify(self):
        if self._raw is None:
            # Explicit coefficient names and user-specified priors are part of a model.
            keys = {}
            retained = {}
            records = []
            for label, model in self.models.items():
                key = (
                    simplify(model.equation),
                    repr({k: v for k, v in vars(model).items() if k != "equation"}),
                )
                rep = keys.setdefault(key, label)
                records.append(dict(id=rep, original=model.equation, template=key[0]))
                retained[rep] = self.models[rep]
            self.models = retained
            self.lineage = pd.DataFrame(records)
            return self
        records = []
        keys = {}
        for i, row in self._raw.reset_index(drop=True).drop_duplicates("equation").iterrows():
            item = parameterize(row.equation, tie=self._tie)
            key = item.key
            label = keys.setdefault(key, f"M{len(keys)+1:04d}")
            records.append(
                dict(
                    id=label,
                    source_row=i,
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
        self.models = {
            r.id: Model(
                r.template,
                target=self.target,
                initial=r.initial,
                parameters=list(r.initial),
                complexity=r.complexity,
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

    def fit(self, data, errors=None, *, strict=False, cv=None, **kwargs):
        fits, failures = {}, {}
        columns = pd.DataFrame(data).columns
        if "constraints" in kwargs:
            constraints = as_bounds(kwargs["constraints"])
            if any(set(b.weights) - set(columns) for b in constraints):
                raise ValueError("A shared bound references a missing column")
        for label, model in self.models.items():
            try:
                params = kwargs.copy()
                if "constraints" in params:
                    formula = Formula(model.equation, columns, self.target, model.parameters)
                    active = set(formula.variables)
                    params["constraints"] = [b for b in constraints if set(b.weights) <= active]
                fits[label] = model.fit(data, errors, **params)
            except (
                RuntimeError,
                ArithmeticError,
                ValueError,
                KeyError,
                np.linalg.LinAlgError,
            ) as exc:
                if strict:
                    raise
                failures[label] = str(exc)
        results = Results(fits, failures, self.lineage.copy())
        return results.cross_validate(cv) if cv is not None else results
