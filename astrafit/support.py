"""Disjoint interval strata and fixed integration rules for physical domains."""

from collections.abc import Mapping
from itertools import product
import math
from numbers import Real
import weakref

import torch

from .data import limits, validate_contrasts
from .integration import LOG2PI, cholesky, interval, prior_gate, proposals, truncated


def exclusions(value, names):
    """Canonical open holes. Touching holes must retain their shared endpoint."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("exclude must map predictor names to lists of open intervals")
    result = {}
    for name, pairs in value.items():
        if name not in names:
            raise ValueError(f"exclude refers to unknown equation predictor {name!r}")
        if not isinstance(pairs, (list, tuple)):
            raise ValueError(f"Use exclude={{{name!r}: [(lower, upper)]}}")
        holes = []
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"Expected (lower, upper) pairs in exclude for {name}")
            if any(
                x is not None and (isinstance(x, bool) or not isinstance(x, Real)) for x in pair
            ):
                raise ValueError("Use numbers or None for exclusion limits")
            lo = -math.inf if pair[0] is None else float(pair[0])
            hi = math.inf if pair[1] is None else float(pair[1])
            if not lo < hi:
                raise ValueError(f"exclude requires lower < upper for {name}")
            holes.append((lo, hi))
        merged = []
        for lo, hi in sorted(holes):
            if merged and lo < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        if merged:
            result[name] = tuple(merged)
    return result


def predicate(fn, names, raw):
    """Run trusted user code only on detached copies, checking common contract errors."""

    def call(points):
        inputs = points.detach().clone()
        columns = dict(zip(names, inputs.unbind(-1)))
        try:
            mask = fn(columns)
        except KeyError as exc:
            raise ValueError(
                f"domain references unknown predictor {exc}. Available: {names}"
            ) from exc
        except Exception as exc:
            raise ValueError(f"domain failed on named PyTorch predictors: {exc}") from exc
        if not torch.equal(inputs, points):
            raise ValueError("domain must not mutate its predictor tensors")
        if not torch.is_tensor(mask) or mask.dtype != torch.bool or mask.layout != torch.strided:
            raise ValueError("domain must return a Boolean PyTorch tensor")
        if mask.device != raw.device:
            raise ValueError(f"domain must return a tensor on {raw.device}")
        if mask.shape != points.shape[:-1]:
            raise ValueError(f"domain must preserve predictor shape {tuple(points.shape[:-1])}")
        return mask.clone()

    with torch.no_grad():
        mask = call(raw)
        # A predicate is pointwise. Sample a different batch layout as well as
        # checking repeatability. No finite probe can prove callback purity.
        probe = raw.reshape(-1, len(names))[:64].flip(0)
        if not torch.equal(mask, call(raw)) or not torch.equal(
            mask.flatten()[:64].flip(0), call(probe)
        ):
            raise ValueError("domain must be deterministic, vectorized and pointwise")
    return mask


def prepare(m):
    """Intersect axis limits before constructing the positive-volume strata."""
    o, names = m.options, m.formula.variables
    holes = o.exclude or {}
    axes = {}
    for name, pairs in holes.items():
        j = names.index(name)
        exact = m.data.plus[:, j] == 0
        x = m.x[:, j]
        for lo, hi in pairs:
            if (exact & (x > lo) & (x < hi)).any():
                raise ValueError(f"An exact {name} observation is inside excluded ({lo}, {hi})")
        if j in m.cols:
            axes[name] = [-math.inf, math.inf]
    if not m.d:
        if o.domain is not None and not predicate(o.domain, names, m.x).all():
            raise ValueError("An exact observation violates domain. Check values and units")
        return None
    if not axes and o.domain is None:
        return None

    other = []
    for b in o.constraints:
        terms = [(k, v) for k, v in b.weights.items() if v]
        if len(terms) == 1 and terms[0][0] in axes and set(b.weights) <= set(names):
            name, weight = terms[0]
            lo, hi = sorted((b.lower / weight, b.upper / weight))
            axes[name] = [max(axes[name][0], lo), min(axes[name][1], hi)]
            x = m.x[:, names.index(name)]
            fixed = m.data.plus[:, names.index(name)] == 0
            if (fixed & ((x < lo) | (x > hi))).any():
                raise ValueError(f"An exact {name} observation violates a latent bound")
        else:
            other.append(b)
    linear = limits(m.data, other, m.center, m.scale, columns=m.cols)
    choices = []
    for name, (lower, upper) in axes.items():
        j = names.index(name)
        k = m.cols.index(j)
        left = lower
        ranges = []
        for lo, hi in holes[name]:
            if left < min(lo, upper):
                ranges.append((left, min(lo, upper)))
            left = max(left, hi)
        if left < upper:
            ranges.append((left, upper))
        if not ranges:
            raise ValueError(f"Empty continuous support for {name} after constraints and exclude")
        # Exact observations can also sit on isolated allowed endpoints.
        # A zero-variance projection contributes mass one in just one stratum.
        owner = torch.zeros_like(m.y, dtype=torch.long)
        for i, (lo, hi) in enumerate(ranges):
            owner[(m.x[:, j] >= lo) & (m.x[:, j] <= hi)] = i
        axis = []
        for i, (lo, hi) in enumerate(ranges):
            if lo == -math.inf and hi == math.inf:
                continue
            ends = [(v - m.center[k]).expand(m.n) for v in (lo, hi)]
            axis.append(((m.eye[k] * m.scale[k], *ends), ~m._exact[:, k] | (owner == i)))
        if axis:
            choices.append(axis)
    if math.prod(map(len, choices)) > 64:
        raise ValueError(
            "More than 64 allowed interval combinations. Simplify exclude or use domain"
        )
    cells = []
    for selection in product(*choices):
        bounds = [b for b, _ in selection] + linear
        valid = torch.ones_like(m.y, dtype=torch.bool)
        for _, mask in selection:
            valid &= mask
        finite = [(bool(lo.isfinite().all()), bool(hi.isfinite().all())) for _, lo, hi in bounds]
        cells.append((bounds, finite, valid))
    try:
        validate_contrasts(m.data, cells[0][0], m.cols)
    except ValueError:
        # The original linear restrictions were checked by limits(). Adding
        # exclusion axes can make a projection redundant (also on individual
        # rows). Apply the linear cuts to fixed points in that case. Both
        # integrals still test *all* bounds in original units.
        if not linear or not choices:
            raise
        cells = [(b[: len(choices)], f[: len(choices)], ok) for b, f, ok in cells]
        return Region(m, cells, fixed=True)
    return Region(m, cells, fixed=o.domain is not None)


class Region:
    def __init__(self, model, cells, fixed):
        self.m = weakref.proxy(model)
        self.fixed = fixed
        self.cells = cells

    def gate(self, mu, cov):
        parts = [
            prior_gate(mu, cov, bounds, self.m.grid, finite=finite)
            for bounds, finite, _ in self.cells
        ]
        return torch.logsumexp(torch.stack(parts), 0)

    def probabilities(self, mean, variance):
        return torch.stack(
            [
                interval(mean, variance, lo, hi, finite=finite[0])[0].masked_fill(~valid, -math.inf)
                for [(_, lo, hi)], finite, valid in self.cells
            ]
        )

    def moments(self, mean, cov, *, anchor=False):
        """Exact first two moments for a union of intervals on one projection."""
        results = []
        for [bound], finite, valid in self.cells:
            p, u, V = truncated(mean, cov, bound, finite=finite[0])
            results.append((p.masked_fill(~valid, -math.inf), u, V))
        logp, means, covs = [torch.stack(column) for column in zip(*results)]
        if anchor:
            return means[logp.argmax(0), torch.arange(len(mean), device=mean.device)]
        p = logp.softmax(0)[..., None]
        u = (p * means).sum(0)
        delta = (means - u).unsqueeze(-1)
        V = (p[..., None] * (covs + delta @ delta.mT)).sum(0)
        return logp.logsumexp(0), u, V

    def draw(self, mean, cov, *, prior=False):
        """One full Sobol rule per stratum, summing integrals rather than averaging strata."""
        m = self.m
        points, weights = [], []
        for bounds, finite, valid in self.cells:
            draws, logw = proposals(
                m.z, mean, cov, bounds, m.grid, None if prior else m._correction, finite=finite
            )
            if not prior:
                logw = logw.masked_fill(~valid[:, None], -math.inf)
            points.append(draws)
            weights.append(logw)
        return torch.cat(points, 1), torch.cat(weights, 1) - math.log(m.options.samples)

    def restrict(self, draws, logw, *, prior=False):
        m = self.m
        raw = m.physical(draws, prior=prior)
        ok = torch.isfinite(logw) & raw.isfinite().all(-1)
        for name, holes in (m.options.exclude or {}).items():
            x = raw[..., m.formula.variables.index(name)]
            for lo, hi in holes:
                ok &= (x <= lo) | (x >= hi)
        for b in m.options.constraints:
            value = sum(raw[..., m.formula.variables.index(k)] * v for k, v in b.weights.items())
            ok &= (value >= b.lower) & (value <= b.upper)
        if m.options.domain is not None:
            ok &= predicate(m.options.domain, m.formula.variables, raw)
        if not ok.any(1).all():
            row = int((~ok.any(1)).nonzero()[0, 0])
            if not prior and m._exact[row].all():
                raise ValueError(f"Exact observation at row {row} violates domain")
            kind = "population" if prior else "measurement"
            raise ValueError(
                f"No allowed {kind} nodes at row {row}. Check domain and support, "
                "use constraints/exclude for narrow cuts or increase samples"
            )
        logw = logw.masked_fill(~ok, -math.inf)
        # Even zero-weight terms go through the equation and its derivatives.
        # Substitute a feasible node before evaluation, retaining zero weight.
        replacement = draws[torch.arange(m.n, device=m.device), logw.argmax(1)]
        return torch.where(ok[..., None], draws, replacement[:, None]), logw


class LowSupport(ValueError):
    """The fixed proposal no longer resolves the selected population."""


def log_normal(x, mu, cov):
    root = cholesky(cov)
    z = torch.linalg.solve_triangular(root, (x - mu).mT, upper=False)
    return -0.5 * (len(mu) * LOG2PI + z.square().sum(1)) - root.diag().log().sum()


def effective(logw):
    return logw.softmax(1).square().sum(1).reciprocal()


class FixedRule:
    """Cache points and selection masks independently of the fitted population.

    For a fitted normal, reweight both integrals by p_theta(z) / p_ref(z).
    For a fixed mixture stratify by component as well as interval, incorporating
    the *original* mixing weights before either normalization.
    """

    def __init__(self, region):
        m = region.m
        self.fixed = m.mixture is not None
        if self.fixed:
            w, means, covs = m.mixture
            components = zip(w.log(), means, covs)
        else:
            components = [(0.0, torch.zeros_like(m.center), m.eye)]
        prior, rows = [], []
        for weight, mu, cov in components:
            z, logw = region.draw(mu.expand(m.n, -1), cov.expand(m.n, -1, -1), prior=True)
            prior.append((z, logw + weight))
            base, mean, post = m.gaussian(mu, cov)
            z, logw = region.draw(mean, post)
            rows.append((z, logw + weight + base[:, None]))

        def combine(parts, is_prior):
            z, logw = region.restrict(*(torch.cat(xs, 1) for xs in zip(*parts)), prior=is_prior)
            if not is_prior:
                score = logw - 0.5 * (z - m.z[:, None]).square().sum(2)
                self.anchor = z[torch.arange(m.n, device=m.device), score.argmax(1)]
            if not self.fixed:
                logw = logw - log_normal(z, torch.zeros_like(m.center), m.eye)
            return z, logw

        self.prior = combine(prior, True)
        self.rows = combine(rows, False)

    def weights(self, rule, mu, cov):
        z, logw = rule
        return logw if self.fixed else logw + log_normal(z, mu, cov)

    def mass(self, mu, cov):
        logw = self.weights(self.prior, mu, cov)
        return logw.logsumexp(1), effective(logw)

    def integrate(self, mu, cov):
        mass, prior_ess = self.mass(mu, cov)
        logw = self.weights(self.rows, mu, cov)
        ess = torch.minimum(prior_ess, effective(logw))
        if not (ess >= 4 - 1e-10).all():
            raise LowSupport(
                "Too little domain support (effective samples below 4). "
                "Increase samples or express narrow cuts with constraints/exclude"
            )
        return self.rows[0], logw - mass[:, None]
