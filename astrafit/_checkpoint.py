"""Per-fit numerical checkpoints. Rebuild formulas only from the caller's inputs."""

from dataclasses import fields, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import scipy
import sympy
import torch

from .data import tensor
from .engine import Regression
from .inference import Problem, Solution
from .model import FitResult, Model


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _signature(x):
    # Preserve order, tuple vs list (split error bars), and non-string keys.
    if callable(x):
        raise TypeError("Checkpointing does not support domain callbacks or callable priors")
    if is_dataclass(x):
        return [type(x).__qualname__, [[f.name, _signature(getattr(x, f.name))] for f in fields(x)]]
    if isinstance(x, dict):
        return ["mapping", [[_signature(k), _signature(v)] for k, v in x.items()]]
    if isinstance(x, (tuple, list)):
        return [type(x).__name__, [_signature(v) for v in x]]
    if isinstance(x, (pd.Series, pd.DataFrame)):
        hashes = pd.util.hash_pandas_object(x, index=True).values
        dtypes = [str(t) for t in x.dtypes] if isinstance(x, pd.DataFrame) else str(x.dtype)
        return [type(x).__name__, dtypes, _signature(hashes)]
    if isinstance(x, np.ndarray):
        if x.dtype.hasobject:
            return ["array", _signature(x.tolist())]
        return [x.dtype.str, x.shape, hashlib.sha256(x.tobytes()).hexdigest()]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return ["float", x.hex()]
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    raise TypeError(f"Checkpointing does not support {type(x).__name__} or callable priors")


def checkpoint_paths(directory, frame, errors, options, models):
    root = Path(directory)
    sources = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    versions = [sys.version, *(m.__version__ for m in (torch, np, pd, scipy, sympy))]
    batch = _digest(
        [sources, versions, _signature((frame.columns.tolist(), frame, errors, options))]
    )
    paths = {}
    for label, model in models.items():
        if type(model) is not Model:
            raise TypeError("Checkpointing requires standard Model objects")
        key = _digest([batch, _signature(label), _signature(vars(model))])
        paths[label] = root / f"{key}.json"
    root.mkdir(parents=True, exist_ok=True)
    return paths


def _number(value):
    return float(value) if math.isfinite(value) else None


def _matrix(values):
    if values is None:
        return None
    return [[_number(v) for v in row] for row in values]


def save(path, result):
    info = result.diagnostics
    cov = result.covariance.to_numpy()
    payload = dict(
        key=path.stem,
        z=result.coordinates.tolist(),
        hessian=_matrix(result.hessian),
        covariance=_matrix(cov) if np.isfinite(cov).all() else None,
        nll=-result.joint_log_likelihood,
        stats=[[k, _number(v)] for k, v in result.stats.items()],
        ml_estimates=(
            None if result.ml_coefficients is None
            else [list(result.ml_coefficients.values()), result.ml_intrinsic_scatter]
        ),
        gradient=float(info["gradient"]),
        message=info["message"],
        iterations=int(info["iterations"]),
        boundary=bool(info["boundary"]),
        logdet=_number(info["logdet"]),
        warnings=info["warnings"],
        start_solutions=info["start_solutions"],
        start_disagreement=info["start_disagreement"],
        sign_aliases=info["sign_aliases"],
    )
    text = _json(dict(payload=payload, checksum=_digest(payload)))
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(text.encode())
    Path(tmp.name).replace(path)


def restore(path, spec, prepared):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        state = record["payload"]
        if record["checksum"] != _digest(state) or state.pop("key") != path.stem:
            raise ValueError("checksum or run ID mismatch")
        model = Regression(*prepared)
        problem = Problem(model)
        z = tensor(state.pop("z"), device=model.device)
        if z.shape != (problem.size,) or not torch.isfinite(z).all():
            raise ValueError("invalid parameter vector")
        for name, size in (("hessian", problem.size), ("covariance", problem.k)):
            if state[name] is not None:
                state[name] = np.asarray(state[name], dtype=float).reshape(size, size)
        stats = {k: math.nan if v is None else float(v) for k, v in state.pop("stats")}
        ml_estimates = state.pop("ml_estimates")
        warnings = state.pop("warnings")
        modes = dict(
            start_solutions=state.pop("start_solutions", []),
            start_disagreement=state.pop("start_disagreement", None),
            sign_aliases=state.pop("sign_aliases", []),
        )
        if state["logdet"] is None:
            state["logdet"] = math.nan
        fit = Solution(z=z, args=problem.decode(z)[0], success=True, **state)
        result = FitResult(spec, model, problem, fit, stats, [], ml_estimates=ml_estimates)
        if not math.isclose(-result.joint_log_likelihood, fit.nll, abs_tol=1e-8, rel_tol=1e-10):
            raise ValueError("joint likelihood mismatch")
        result.diagnostics["warnings"] = list(warnings)
        result.diagnostics.update(modes)
        return result
    except (TypeError, KeyError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"Invalid checkpoint {path}. Use resume=False to refit. {exc}") from exc
