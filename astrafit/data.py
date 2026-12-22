"""Observation-level errors, correlations and constraints."""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
import torch

DTYPE = torch.float64


def tensor(x):
    return torch.as_tensor(x, dtype=DTYPE)


def from_arrays(X, y, *, X_err=None, y_err=None, names=None, target="y"):
    """Prepare a fitting table. A tuple (minus, plus) encodes asymmetric widths."""
    values = np.asarray(X, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2:
        raise ValueError("X must have shape (rows, variables)")
    n, d = values.shape
    if names is None:
        names = list(X.columns) if isinstance(X, pd.DataFrame) else [f"x{i}" for i in range(d)]
    names = list(names)
    if len(names) != d or len(set(names)) != d or target in names:
        raise ValueError("Specify one distinct name per predictor")
    if np.shape(y) != (n,):
        raise ValueError("y must have one value per row")
    if isinstance(X, pd.DataFrame) and isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError("X and y indexes differ")
    frame = pd.DataFrame(
        values, columns=names, index=X.index if isinstance(X, pd.DataFrame) else None
    )
    frame[target] = np.asarray(y, dtype=float)
    for bars, keys in [(X_err, names), (y_err, [target])]:
        if bars is None:
            continue
        if isinstance(bars, tuple) and len(bars) == 2:
            inputs = zip(("_std_minus", "_std_plus"), bars)
        else:
            inputs = [("_std", bars)]
        for suffix, part in inputs:
            if isinstance(X, pd.DataFrame) and isinstance(part, (pd.DataFrame, pd.Series)):
                if not part.index.equals(frame.index):
                    raise ValueError("Error bar index differs from data")
                if (
                    bars is X_err
                    and isinstance(part, pd.DataFrame)
                    and not part.columns.equals(X.columns)
                ):
                    raise ValueError("Predictor error columns must match X in order")
            raw = np.asarray(part, dtype=float)
            if len(keys) == 1 and raw.ndim == 1:
                raw = raw[:, None]
            widths = np.broadcast_to(raw, (n, len(keys)))
            for j, name in enumerate(keys):
                if name + suffix in frame:
                    raise ValueError("Error column conflicts with another variable")
                frame[name + suffix] = widths[:, j]
    return frame


@dataclass(frozen=True)
class Bound:
    """lower <= sum(weights[name] * true[name]) <= upper, in data units."""

    weights: dict[str, float] | str
    lower: float = -math.inf
    upper: float = math.inf

    def __post_init__(self):
        if isinstance(self.weights, str):
            object.__setattr__(self, "weights", {self.weights: 1.0})
        if (
            not self.weights
            or not all(map(math.isfinite, self.weights.values()))
            or not any(self.weights.values())
        ):
            raise ValueError("Supply finite linear weights with at least one nonzero term")
        if not self.lower < self.upper or not (
            math.isfinite(self.lower) or math.isfinite(self.upper)
        ):
            raise ValueError("Supply at least one finite limit and lower < upper")


def UpperBound(weights, limit):
    return Bound(weights, upper=limit)


def LowerBound(weights, limit):
    return Bound(weights, lower=limit)


def as_bounds(constraints):
    if constraints is None:
        return ()
    if isinstance(constraints, Bound):
        return (constraints,)
    if isinstance(constraints, dict):
        return tuple(
            Bound(k, -math.inf if v[0] is None else v[0], math.inf if v[1] is None else v[1])
            for k, v in constraints.items()
        )
    constraints = tuple(constraints)
    if not all(isinstance(b, Bound) for b in constraints):
        raise TypeError("constraints must contain Bound objects")
    return tuple(constraints)


def _values(frame, name):
    values = frame[name].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite measurements")
    return values


def _widths(frame, name):
    """Prefer a supplied pair per row, then the symmetric column, then zero."""

    def numbers(key):
        values = frame[key].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any() or (values < 0).any():
            raise ValueError(f"{key} requires nonnegative finite widths")
        return values

    key = name + "_std"
    base = numbers(key) if key in frame else np.zeros(len(frame))
    pairs = [
        (key + a, key + b)
        for a, b in [("_minus", "_plus"), ("_-", "_+")]
        if key + a in frame or key + b in frame
    ]
    if not pairs:
        if np.isnan(base).any():
            raise ValueError(f"Missing {key}. Use 0 for an exact measurement")
        return base, base
    if len(pairs) != 1 or any(k not in frame for k in pairs[0]):
        raise ValueError(f"Supply one complete minus/plus column pair for {name}")
    lo, hi = (numbers(k) for k in pairs[0])
    if (np.isnan(lo) != np.isnan(hi)).any():
        raise ValueError(f"Missing one side of an error bar for {name}")
    lo, hi = np.where(np.isnan(lo), base, lo), np.where(np.isnan(hi), base, hi)
    if np.isnan(lo).any():
        raise ValueError(f"Missing uncertainty for {name}. Use 0 for an exact measurement")
    if ((lo == 0) != (hi == 0)).any():
        raise ValueError(f"{name} requires two positive widths or two zeros")
    return lo, hi


def _array(frame, value):
    if isinstance(value, str):
        return _values(frame, value)
    if isinstance(value, pd.Series) and not value.index.equals(frame.index):
        raise ValueError("Series index differs from data")
    return np.broadcast_to(np.asarray(value, dtype=float), (len(frame),))


def _error(frame, name, spec):
    if spec is None:
        return _widths(frame, name)
    if isinstance(spec, tuple) and len(spec) == 2:
        lo, hi = (_array(frame, v) for v in spec)
    elif not isinstance(spec, str) and np.shape(spec) == (len(frame), 2):
        lo, hi = np.asarray(spec, dtype=float).T
    else:
        lo = hi = _array(frame, spec)
    if (
        not np.isfinite([lo, hi]).all()
        or (lo < 0).any()
        or (hi < 0).any()
        or ((lo == 0) != (hi == 0)).any()
    ):
        raise ValueError(f"{name} requires finite positive widths or two zeros")
    return lo, hi


@dataclass
class Observations:
    frame: pd.DataFrame
    names: tuple
    values: torch.Tensor
    minus: torch.Tensor
    plus: torch.Tensor
    covariance: torch.Tensor
    active: tuple
    has_response: bool = True
    censoring: np.ndarray | None = None

    @classmethod
    def read(
        cls,
        frame,
        names,
        target,
        errors=None,
        correlations=None,
        covariance=None,
        *,
        prediction=False,
        active=None,
        censoring=None,
    ):
        frame = pd.DataFrame(frame)
        if not len(frame) or not frame.columns.is_unique:
            raise ValueError("Supply nonempty data with unique column names")
        has_response = target in frame
        if not has_response:
            if not prediction:
                raise ValueError(f"Missing response {target!r}")
            frame = frame.assign(**{target: 0.0})
        keys = tuple(names) + (target,)
        if set(keys) - set(frame):
            raise ValueError(f"Missing columns: {sorted(set(keys)-set(frame))}")
        errors = {} if errors is None else errors
        unknown = set(errors) - set(frame)
        if unknown:
            raise ValueError(f"Unknown error keys: {sorted(unknown)}")
        values = tensor(np.column_stack([_values(frame, k) for k in keys]))
        bars = [_error(frame, k, errors.get(k)) for k in keys]
        lo, hi = (tensor(np.column_stack(vals)) for vals in zip(*bars))
        wide = torch.maximum(lo, hi)
        S = torch.diag_embed(wide.square())
        seen = set()
        for corr, mapping in [(True, correlations), (False, covariance)]:
            for (a, b), arg in (mapping or {}).items():
                if a not in frame or b not in frame:
                    raise ValueError(f"Unknown measurement pair {a}, {b}")
                if a not in keys or b not in keys:
                    continue
                i, j = sorted((keys.index(a), keys.index(b)))
                if i == j or (i, j) in seen:
                    raise ValueError("Supply each distinct pair once. Variances come from errors")
                seen.add((i, j))
                vals = tensor(_array(frame, arg).copy())
                if not torch.isfinite(vals).all() or (corr and (vals.abs() > 1).any()):
                    raise ValueError("Invalid correlations/covariances")
                if corr:
                    vals = vals * wide[:, i] * wide[:, j]
                conflict = (
                    (lo[:, i] != hi[:, i])
                    | (lo[:, j] != hi[:, j])
                    | (lo[:, i] == 0)
                    | (lo[:, j] == 0)
                )
                if ((vals != 0) & conflict).any():
                    raise ValueError(
                        "Nonzero covariance requires symmetric nonzero bars on that row"
                    )
                S[:, i, j] = S[:, j, i] = vals
        if seen:
            denom = torch.where(wide > 0, wide, 1.0)
            R = S / denom[:, :, None] / denom[:, None, :] + torch.diag_embed((wide == 0).double())
            if (torch.linalg.eigvalsh(R) <= 1e-12).any():
                raise ValueError("Measurement correlation matrix must be positive definite")
        cols = tuple(j for j in range(len(names)) if (hi[:, j] > 0).any())
        if active is not None:
            if set(cols) - set(active):
                raise ValueError("Cannot introduce uncertainty on a predictor trained as exact")
            cols = active
        if censoring is not None:
            if not has_response:
                raise ValueError("Censoring requires observed response thresholds")
            if isinstance(censoring, str):
                if censoring not in frame:
                    raise ValueError("Missing censoring column")
                censoring = frame[censoring]
            if isinstance(censoring, pd.Series) and not frame.index.equals(censoring.index):
                raise ValueError("Censoring index differs from data")
            censoring = np.asarray(censoring)
            if (
                censoring.shape != (len(frame),)
                or pd.isna(censoring).any()
                or not np.isin(censoring, ["upper", "lower", "detected"]).all()
            ):
                raise ValueError("Use one censoring label per row: upper, lower or detected")
            if ((lo[:, -1] != hi[:, -1]) & torch.tensor(censoring != "detected")).any():
                raise ValueError("Censored rows require symmetric response errors")
            censoring = censoring.copy()
        return cls(frame, keys, values, lo, hi, S, cols, has_response, censoring)

    def subset(self, indices):
        return Observations(
            self.frame.iloc[indices],
            self.names,
            self.values[indices],
            self.minus[indices],
            self.plus[indices],
            self.covariance[indices],
            self.active,
            self.has_response,
            None if self.censoring is None else self.censoring[indices],
        )


def limits(obs, constraints, center, scale):
    """Transform constraints to training coordinates and condition on exact columns."""
    names = obs.names[:-1]
    bounds = []
    for b in as_bounds(constraints):
        if not set(b.weights) <= set(names):
            raise ValueError(
                f"Bound uses a predictor outside the equation: {set(b.weights)-set(names)}"
            )
        w = tensor([b.weights.get(k, 0.0) for k in names])
        fixed = ((obs.plus[:, :-1] * w) == 0).all(1)
        observed = obs.values[fixed, :-1] @ w
        if ((observed < b.lower) | (observed > b.upper)).any():
            raise ValueError("An exact observation violates a latent bound")
        h = w[list(obs.active)]
        if h.any():
            w[list(obs.active)] = 0
            shift = obs.values[:, :-1] @ w + center @ h
            bounds.append((h * scale, b.lower - shift, b.upper - shift))
    if len(bounds) > 1:
        H = torch.stack([b[0] for b in bounds])
        if torch.linalg.matrix_rank(H) < len(bounds):
            raise ValueError(
                "Combine parallel limits into one Bound. Require independent contrasts"
            )
        noisy = obs.plus[:, list(obs.active)] > 0
        for mask in noisy.unique(dim=0):
            G = H[:, mask]
            if G.numel() and torch.linalg.matrix_rank(G) < G.any(1).sum():
                raise ValueError("Latent contrasts are dependent after fixing exact cells")
    return bounds
