"""Pairs bootstrap, joint Metropolis-Hastings and predictive simulation."""

from collections.abc import Mapping
from dataclasses import replace
from itertools import combinations
from numbers import Real

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri
from scipy.stats import rankdata, truncnorm

from .data import Observations, tensor
from .engine import InvalidTangent, Regression
from .inference import Problem, SCATTER
from .integration import cholesky


def _count(value, name, minimum):
    if not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _quantiles(table, level):
    if not 0 < level < 1:
        raise ValueError("Use a level strictly between zero and one")
    tail = (1 - level) / 2
    bounds = table.quantile([tail, 0.5, 1 - tail]).T
    bounds.columns = ["lower", "median", "upper"]
    return bounds


def _physical(m, states, index):
    """Convert all draws to physical units before transferring the summary to pandas."""
    scatter = torch.stack([state[1] for state in states])
    columns = {}
    for i, name in enumerate(m.formula.params):
        if name in m.options.fixed:
            columns[name] = torch.full_like(scatter, float(m.options.fixed[name]))
        else:
            columns[name] = torch.stack([state[0][i] for state in states])
    columns[SCATTER] = scatter
    if m.d and isinstance(m.options.population, str):
        names = [m.formula.variables[j] for j in m.cols]
        mu = torch.stack([state[2] for state in states])
        cov = torch.stack([state[3] for state in states])
        width = cov.diagonal(dim1=-2, dim2=-1).sqrt()
        means = m.center + m.scale * mu
        sd = m.scale * width
        for i, name in enumerate(names):
            columns[f"population_mean[{name}]"] = means[:, i]
            columns[f"population_sd[{name}]"] = sd[:, i]
            if m.options.population in ("full", "joint"):
                for j in range(i):
                    columns[f"population_corr[{name},{names[j]}]"] = (
                        cov[:, i, j] / (width[:, i] * width[:, j])
                    )
    samples = torch.stack(list(columns.values()), dim=1).detach().cpu().numpy()
    return pd.DataFrame(samples, columns=list(columns), index=index)


class Draws:
    """Physical parameter draws and diagnostics for one specified equation."""

    def __init__(self, method, engine, states, index, diagnostics):
        self.method, self.diagnostics = method, diagnostics
        self._engine, self._states = engine, states
        self.samples = _physical(engine, states, index)

    def intervals(self, level=0.95):
        """Equal-tail posterior credible intervals or percentile bootstrap intervals."""
        return _quantiles(self.samples, level)

    def scatter_upper_limit(self, level=0.95):
        """One-sided posterior quantile of free scatter, in response units.

        Check chain diagnostics and prior sensitivity before interpretation.
        A continuous positive prior does not assign mass to exact zero.
        """
        if self.method != "posterior" or self._engine.options.fixed_scatter is not None:
            raise ValueError("An upper limit requires posterior draws with free scatter")
        if not 0 < level < 1:
            raise ValueError("Use a level strictly between zero and one")
        return float(self.samples[SCATTER].quantile(level))

    def plot(self, parameter=SCATTER, *, ax=None):
        """Show separate posterior traces or a bootstrap histogram."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 3), layout="constrained")
        values = self.samples[parameter]
        if self.method == "posterior":
            for chain, sample in values.groupby(level="chain"):
                ax.plot(sample.to_numpy(), label=f"Chain {chain}", alpha=0.75, lw=0.8)
            ax.legend()
            ax.set(xlabel="Retained draw", ylabel=parameter)
        else:
            ax.hist(values, bins="auto", color="#097662")
            ax.set(xlabel=parameter, ylabel="Refits")
        return ax

    def predictive_interval(
        self,
        data,
        errors=None,
        *,
        level=0.95,
        kind="measured",
        correlations=None,
        covariance=None,
        seed=42,
    ):
        """Pointwise quantiles with a fresh conditional response per parameter draw."""
        if kind not in ("signal", "true", "measured"):
            raise ValueError("kind must be 'signal', 'true' or 'measured'")
        m = self._engine
        obs = Observations.read(
            data,
            m.formula.variables,
            m.data.names[-1],
            errors,
            correlations,
            covariance,
            prediction=True,
            active=m.data.active,
        )
        pred = Regression(m.formula, obs, m.options, training=m)
        # Use a separate stream even if the same seed is used for parameter draws.
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2**32 - 1,)))
        # Stage a bounded number of complete draws for each device-to-host copy.
        values = np.empty((len(self._states), pred.n))
        block = max(1, min(256, 1_000_000 // pred.n))
        for i in range(0, len(self._states), block):
            batch = self._states[i : i + block]
            predictions = [_predict_one(pred, s, kind, rng, as_tensor=True) for s in batch]
            values[i : i + block] = torch.stack(predictions).cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite predictive draw. Check the equation domain")
        intervals = _quantiles(pd.DataFrame(values), level)
        intervals.index = obs.frame.index
        return intervals


def _latent(m, mu, cov, rng):
    """Draw a true predictor vector per row given the measured predictors."""
    if m.options.integration in ("normal_grid", "adaptive"):
        # The grid integrates a continuous, unrestricted Gaussian.
        _, mean, C = m.gaussian(mu, cov)
        nodes = weights = None
    else:
        _, mean, C, _, _, nodes, weights = m.hosts(mu, cov)
    if nodes is not None:
        # Draw independently across rows from the same weighted rule as the fit.
        if not torch.isfinite(weights.logsumexp(1)).all():
            raise ValueError("Invalid latent importance weights")
        cdf = weights.exp().cumsum(1)
        uniforms = tensor(rng.random((m.n, 1)), device=m.device)
        idx = (cdf < uniforms).sum(1).clamp_max(nodes.shape[1] - 1)
        return nodes[torch.arange(m.n, device=m.device), idx]

    fixed = C.diagonal(dim1=-2, dim2=-1) == 0
    root = cholesky(C + torch.diag_embed(fixed.double()))
    standard = tensor(rng.normal(size=(m.n, m.d, 1)), device=m.device)
    noise = (root @ standard).squeeze(-1).masked_fill(fixed, 0)
    if m.bounds:
        # Replace only the constrained projection with a truncated normal.
        h, lo, hi = m.bounds[0]
        v = C @ h
        sd = (v @ h).clamp_min(0).sqrt()
        if m.region is not None:
            probs = m.region.probabilities(mean @ h, v @ h).softmax(0)
            u = tensor(rng.random(m.n), device=m.device)
            cell = (probs.cumsum(0) <= u).sum(0).clamp_max(len(probs) - 1)
            rows = torch.arange(m.n, device=m.device)
            lo, hi = [torch.stack([b[0][j] for b, _, _ in m.region.cells])[cell, rows]
                      for j in (1, 2)]
        ix = sd > 0
        offset = mean[ix] @ h
        a, b = ((end[ix] - offset) / sd[ix] for end in (lo, hi))
        # SciPy handles the extreme-tail truncated quantile on the host.
        limits = torch.stack((a, b)).detach().cpu().numpy()
        t = tensor(truncnorm.ppf(rng.random(len(a)), *limits), device=m.device)
        noise[ix] += ((t - (noise[ix] @ h) / sd[ix]) / sd[ix])[:, None] * v[ix]
    return mean + noise


def _predict_one(m, state, kind, rng, *, as_tensor=False):
    if m.parts:
        parts = [_draw_response(part, state, kind, rng) for part in m.parts]
        response = torch.cat(parts).index_select(0, m._order)
    else:
        response = _draw_response(m, state, kind, rng)
    response = response.detach()
    return response if as_tensor else response.cpu().numpy()


def _draw_response(m, state, kind, rng):
    """Keep predictor and response calculations on the selected device.

    NumPy owns the seeded random stream on both CPU and CUDA.
    """
    coeff, s, mu, cov = state
    if m.mixture and mu is None and m.fixed_rule is None:
        logw, means, covs = m.component_prior()
        hosts = torch.stack([m.hosts(a, b)[0] for a, b in zip(means, covs)])
        cumulative = torch.softmax(hosts + logw, 0).cumsum(0)
        uniforms = tensor(rng.random(m.n), device=m.device)
        index = (cumulative < uniforms).sum(0).clamp_max(len(means) - 1)
        samples = torch.stack(
            [_draw_response(m, (coeff, s, a, b), kind, rng) for a, b in zip(means, covs)]
        )
        return samples[index, torch.arange(m.n, device=m.device)]
    minus, plus = m.ym, m.yp
    if not m.d:
        y = m.formula(m.x, coeff)
    else:
        latent = _latent(m, mu, cov, rng)
        offset = latent - m.z
        if m.options.integration == "tangent" and not m.affine:
            f, g = m.tangent(coeff)
            y = f + (g * offset).sum(1)
        else:
            y = m._at(latent[:, None, :], coeff).squeeze(1)
        if kind == "measured":
            y = y - (m.beta * offset).sum(1)
            minus, plus = ((w.square() - m.removed).clamp_min(0).sqrt() for w in (minus, plus))
    y = y.detach()
    if kind == "signal":
        return y
    intrinsic = rng.normal(size=m.n)
    if m.options.robust is not None:
        probability, ratio = m.options.robust
        intrinsic[rng.random(m.n) < probability] *= ratio
    if kind == "true":
        return y + s * tensor(intrinsic, device=m.device)
    # The two-piece measurement kernel is defined on true minus observed.
    noise = np.stack((intrinsic, rng.random(m.n), abs(rng.normal(size=m.n))))
    intrinsic, uniform, magnitude = tensor(noise, device=m.device)
    left = uniform * (minus + plus) < minus
    return y + s * intrinsic + magnitude * torch.where(left, minus, -plus)


def bootstrap(result, n_resamples=500, *, seed=42):
    """Refit complete observations sampled with replacement under the original estimator."""
    _count(n_resamples, "n_resamples", 2)
    if not result.converged:
        raise ValueError("Bootstrap requires a converged fit")
    m = result._engine
    options = replace(m.options, statistics=False)
    rng = np.random.default_rng(seed)
    states, kept, failures, boundaries = [], [], {}, []
    for i in range(n_resamples):
        indices = rng.integers(m.n, size=m.n)
        try:
            fit = result.model._fit(m.formula, m.data.subset(indices), options)
            if not fit.converged:
                raise RuntimeError(fit.diagnostics["message"])
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            failures[i] = str(exc)
            continue
        if fit.diagnostics["boundary"]:
            boundaries.append(i)
        coeff, s, mu, cov = fit._args
        if m.d and isinstance(options.population, str):
            # Each refit standardizes its own x. Store all states in the parent frame.
            source = fit._engine
            mu = (source.center + source.scale * mu - m.center) / m.scale
            ratio = source.scale / m.scale
            cov = cov * torch.outer(ratio, ratio)
        states.append((coeff, s, mu, cov))
        kept.append(i)
    if len(states) < 2:
        raise RuntimeError(
            f"Fewer than two successful bootstrap refits. First error: {next(iter(failures.values()))}"
        )
    warnings = []
    if failures:
        warnings.append("Failed refits were excluded. Percentile intervals may be biased")
    if boundaries:
        warnings.append("Some bootstrap fits reached a boundary")
    diagnostics = dict(
        requested=n_resamples,
        successful=len(states),
        failures=failures,
        boundaries=boundaries,
        seed=seed,
        warnings=warnings,
    )
    return Draws("bootstrap", m, states, pd.Index(kept, name="resample"), diagnostics)


def _log_density(problem, point):
    """Log posterior with respect to Lebesgue measure on optimizer coordinates."""
    if np.any(point < problem.low) or np.any(point > problem.high):
        return -np.inf
    z = tensor(point, device=problem.m.device)
    try:
        value = -problem.objective(z, True)
        if problem.nc:
            # The LKJ prior in Problem is a density in free correlations.
            _, logdet = problem.decode(z)
            value = value + (problem.d + 1) * logdet / 2
        value = float(value.detach())
    except (ArithmeticError, torch.linalg.LinAlgError, InvalidTangent):
        return -np.inf
    return value if np.isfinite(value) else -np.inf


def _proposal(result, problem):
    return _proposal_root(problem, result.coordinates, result.hessian)


def _proposal_root(problem, x, H):
    """Local covariance preconditioner with a diagonal fallback near a boundary."""
    if H is not None and np.isfinite(H).all():
        try:
            return np.linalg.cholesky(np.linalg.inv((H + H.T) / 2))
        except np.linalg.LinAlgError:
            pass
    # Estimate coordinate scales from the distance for a drop of one log unit.
    ref = _log_density(problem, x)
    widths = []
    for i in range(len(x)):
        direction = 1 if problem.high[i] - x[i] >= x[i] - problem.low[i] else -1
        step = min(max(1, abs(x[i])), 0.5 * (problem.high[i] - problem.low[i]))
        for _ in range(40):
            trial = x.copy()
            trial[i] += direction * step
            if _log_density(problem, trial) > ref - 1:
                break
            step *= 0.5
        widths.append(step)
    return np.diag(widths)


def _student_log_kernel(white):
    """Unnormalized multivariate Student density, seven degrees of freedom."""
    return -0.5 * (7 + len(white)) * np.log1p((white @ white) / 7)


class _ModeProposal:
    """Frozen equal mixture of multivariate Student-t proposals in optimizer coordinates."""

    def __init__(self, centers, roots):
        self.centers = np.asarray(centers)
        self.roots = np.asarray(roots)
        self.inverse = np.linalg.inv(self.roots)
        self.log_volume = np.log(self.roots.diagonal(axis1=1, axis2=2)).sum(1)

    def components(self, x):
        # Only the common Student normalizer and uniform mixing constant cancel.
        white = np.einsum("mij,...mj->...mi", self.inverse, x[..., None, :] - self.centers)
        distance = np.sum(white ** 2, axis=-1)
        return -0.5 * (7 + x.shape[-1]) * np.log1p(distance / 7) - self.log_volume

    def propose(self, point, rng):
        j = rng.integers(len(self.centers))
        noise = rng.normal(size=len(point)) / np.sqrt(rng.chisquare(7) / 7)
        trial = self.centers[j] + self.roots[j] @ noise
        # The reverse move can originate from *any* component. A ratio using
        # only j or only the two nearest modes would bias their relative masses.
        old, new = np.logaddexp.reduce(self.components(np.stack((point, trial))), axis=1)
        return trial, old - new


def _mode_seeds(result, problem, mode_starts, warnings):
    """Explore additional basins without changing the fitted model or its evidence."""
    base = result.coordinates
    if mode_starts is not None:
        if not isinstance(mode_starts, (list, tuple)) or not mode_starts:
            raise ValueError("mode_starts must be a nonempty list of coefficient mappings")
        for number, initial in enumerate(mode_starts):
            if not isinstance(initial, Mapping) or not initial or set(initial) - set(problem.free):
                raise ValueError(f"mode_starts must specify free coefficients from {problem.free}")
            point = base.copy()
            for name, value in initial.items():
                i = problem.free.index(name)
                if (not isinstance(value, Real) or isinstance(value, bool)
                        or not np.isfinite(value) or not problem.low[i] <= value <= problem.high[i]):
                    raise ValueError(f"Invalid mode_starts value for {name}. Check bounds")
                point[i] = value
            yield f"mode_starts[{number}]", point

    # Reconstruct the coefficient and scatter coordinates recorded by starts=.
    # The population begins at the original MAP and is reoptimized jointly.
    for solution in result.diagnostics["start_solutions"]:
        point = base.copy()
        for i, name in enumerate(problem.free):
            point[i] = solution["coefficients"][name]
        if problem.fit_scatter:
            point[problem.k - 1] = np.log(solution["intrinsic_scatter"])
        yield f"fit start {solution['start']}", point

    # Single flips can locate unequal modes even with an asymmetric prior.
    for i, name in enumerate(problem.free):
        if base[i] and problem.low[i] <= -base[i] <= problem.high[i]:
            point = base.copy()
            point[i] *= -1
            yield f"reflection of {name}", point
    aliases = [problem.free.index(name) for name in result.diagnostics["sign_aliases"]]
    if len(aliases) > 4:
        warnings.append("More than four sign aliases. Combined reflections were not enumerated")
    else:
        for count in range(2, len(aliases) + 1):
            for indices in combinations(aliases, count):
                point = base.copy()
                point[list(indices)] *= -1
                yield "combined reflection", point


def _find_modes(result, problem, root, mode_starts, warnings):
    centers, roots = [result.coordinates], [root]
    names = ["fit"]
    failures = []
    for source, point in _mode_seeds(result, problem, mode_starts, warnings):
        try:
            fit = problem.solve(point, regularize=True)
            center = fit.z.detach().cpu().numpy()
            if not fit.success or not np.isfinite(_log_density(problem, center)):
                failures.append(source)
                continue
            # Collapse optimizer noise in local posterior units. This changes
            # the proposal only, never the target or a sample's importance.
            if any(np.linalg.norm(np.linalg.solve(L, center - x)) < 0.01
                   for x, L in zip(centers, roots)):
                continue
            factor = _proposal_root(problem, center, fit.hessian)
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError):
            failures.append(source)
            continue
        centers.append(center)
        roots.append(factor)
        names.append(source)
    if failures:
        warnings.append("Some mode searches failed. Inspect failed_mode_starts and retry")
    if len(centers) == 1 and (result.diagnostics["sign_aliases"] or
                              result.diagnostics["start_disagreement"]):
        warnings.append("Competing fits remain unresolved. Supply alternative mode_starts")
    summaries = []
    for source, center in zip(names, centers):
        (coeff, scatter, _, _), _ = problem.decode(tensor(center, device=problem.m.device))
        summaries.append(dict(
            source=source, coefficients=dict(zip(problem.m.formula.params, map(float, coeff))),
            intrinsic_scatter=float(scatter), log_density=_log_density(problem, center),
        ))
    return _ModeProposal(centers, roots), dict(mode_centers=summaries, failed_mode_starts=failures)


def _mode_diagnostics(labels, count, warnings):
    """Check retained allocations separately from continuous-parameter mixing."""
    occupancy = [(labels == j).mean(axis=1) for j in range(count)]
    switches = np.count_nonzero(np.diff(labels, axis=1), axis=1)
    rhat, ess = [], []
    if count > 1:
        if np.any(np.asarray(occupancy) == 0) or np.any(switches < 2):
            warnings.append("Some chains did not visit every candidate mode or switched too rarely")
        half = labels.shape[1] // 2
        split = np.vstack((labels[:, :half], labels[:, -half:]))
        for j in range(count):
            r, e = _chain_stats((split == j).astype(float))
            rhat.append(float(r))
            ess.append(float(e))
        if max(rhat) > 1.01 or min(ess) < 400:
            warnings.append("Mode occupancy has split R-hat above 1.01 or ESS below 400")
    return dict(mode_occupancy=np.array(occupancy).T.tolist(), mode_switches=switches.tolist(),
                mode_rhat=rhat, mode_ess=ess)


def _refresh_proposal(history):
    """Estimate location and shape once during warmup in preconditioned coordinates."""
    # Shrink toward the curvature approximation to retain support in directions
    # that happened to move very little during this chain's warmup.
    d = history.shape[1]
    location = 0.85 * history.mean(axis=0)
    shape = 0.8 * np.atleast_2d(np.cov(history.T)) + 0.2 * np.eye(d)
    if np.isfinite(location).all() and np.isfinite(shape).all():
        try:
            factor = np.linalg.cholesky(shape)
            return location, factor, np.linalg.inv(factor)
        except np.linalg.LinAlgError:
            pass
    return np.zeros(d), np.eye(d), np.eye(d)


def _scatter_proposal(problem, center, root):
    """A fixed histogram proposal on the entire bounded log-scatter axis.

    Evaluate a slice through the MAP once per fit. This slice only guides
    proposals. The acceptance ratio uses the target at the live coefficients
    and population parameters, even in the far tails of the proposal.
    """
    j = problem.k - 1
    low, high = problem.low[j], problem.high[j]
    # Resolve narrow peaks near the mode, with coarser bins in the tails.
    scale = np.clip(np.linalg.norm(root[j]), 1e-8, 1.0)
    count = int(np.ceil(np.log1p((high - low) / (2.5 * scale)) / 0.08))
    offsets = 2.5 * scale * np.expm1(0.08 * np.arange(count))
    grid = center[j] + np.r_[-offsets[:0:-1], offsets]
    edges = np.r_[low, grid[(grid > low) & (grid < high)], high]
    widths = np.diff(edges)
    z = center.copy()
    scores = np.empty_like(widths)
    for i, mid in enumerate(edges[:-1] + 0.5 * widths):
        z[j] = mid
        scores[i] = _log_density(problem, z)
    # Mix with a uniform proposal so even zero-density bin midpoints
    # (e.g. a custom prior's support gap) cannot remove reachable states.
    masses = widths / (high - low)
    peak = np.max(scores)
    if np.isfinite(peak):
        weights = widths * np.exp(scores - peak)
        masses = 0.97 * (weights / weights.sum()) + 0.03 * masses
    cdf = np.cumsum(masses)
    cdf[-1] = 1.0
    axis = np.linalg.solve(root, np.eye(len(center))[j])
    return j, edges, cdf, np.log(masses / widths), axis


def _scatter_step(problem, point, current, white, proposal, rng):
    """Independence Metropolis within Gibbs, changing only log scatter."""
    j, edges, cdf, log_q, axis = proposal
    old = min(len(cdf) - 1, np.searchsorted(edges, point[j], side="right") - 1)
    new = np.searchsorted(cdf, rng.random(), side="right")
    trial = point.copy()
    trial[j] = rng.uniform(edges[new], edges[new + 1])
    # Use the actual point's bin if rounding landed exactly on an edge.
    new = min(len(cdf) - 1, np.searchsorted(edges, trial[j], side="right") - 1)
    logp = _log_density(problem, trial)
    if np.log1p(-rng.random()) < logp - current + log_q[old] - log_q[new]:
        return trial, logp, white + axis * (trial[j] - point[j]), True
    return point, current, white, False


def _chain(problem, center, root, draws, warmup, rng, *, mixed, scatter=None, modes=None):
    d = len(center)
    point, current = center, _log_density(problem, center)
    white = np.zeros(d)
    for attempt in range(50):
        jitter = rng.normal(size=d)
        trial = center + (2 * 0.9**attempt) * (root @ jitter)
        logp = _log_density(problem, trial)
        if np.isfinite(logp):
            point, current = trial, logp
            white = (2 * 0.9**attempt) * jitter
            break
    scale = 2.38 / np.sqrt(d)
    target = 0.44 if d == 1 else 0.234
    retained = np.empty((draws, d))
    accepted = local_steps = 0
    global_draws = global_accepts = scatter_accepts = 0
    refresh = warmup // 2 if mixed and modes is None and warmup >= max(200, 30 * d) else 0
    history = np.empty((refresh, d))
    location, factor, inverse = np.zeros(d), np.eye(d), np.eye(d)
    for i in range(warmup + draws):
        if refresh and i == refresh:
            location, factor, inverse = _refresh_proposal(history[refresh // 5 :])
        # Mix two separately reversible transitions. Kernel selection is
        # independent of the state. Only the local proposal is symmetric.
        independent = mixed and rng.random() < 0.7
        correction = 0.0
        if independent and modes is not None:
            trial, correction = modes.propose(point, rng)
            proposed = np.linalg.solve(root, trial - center)
        elif independent:
            noise = rng.normal(size=d) / np.sqrt(rng.chisquare(7) / 7)
            proposed = location + factor @ noise
            trial = center + root @ proposed
            correction = _student_log_kernel(inverse @ (white - location))
            correction -= _student_log_kernel(noise)
        else:
            noise = rng.normal(size=d)
            proposed = white + scale * noise
            if mixed and modes is None:
                trial = center + root @ proposed
            else:
                trial = point + scale * (root @ noise)
        logp = _log_density(problem, trial)
        accept = np.log1p(-rng.random()) < logp - current + correction
        if accept:
            point, current, white = trial, logp, proposed
        if scatter is not None:
            point, current, white, moved = _scatter_step(
                problem, point, current, white, scatter, rng
            )
            scatter_accepts += int(i >= warmup and moved)
        if i < warmup:
            if i < refresh:
                history[i] = white
            if not independent:
                scale *= np.exp((float(accept) - target) / (local_steps + 10) ** 0.6)
                local_steps += 1
        else:
            retained[i - warmup] = point
            accepted += int(accept)
            global_draws += int(independent)
            global_accepts += int(independent and accept)
    counts = dict(
        independence_proposed=global_draws, independence_accepted=global_accepts,
        local_proposed=draws - global_draws, local_accepted=accepted - global_accepts,
        proposal_refresh=refresh,
        scatter_proposed=draws if scatter is not None else 0, scatter_accepted=scatter_accepts,
    )
    return retained, accepted / draws, scale, counts


def _chain_stats(x):
    """Split-chain variance ratio and positive, monotone paired autocorrelation ESS."""
    n = x.shape[1]
    within = x.var(axis=1, ddof=1).mean()
    total = within * (n - 1) / n + x.mean(axis=1).var(ddof=1)
    if within <= 0 or total <= 0:
        return np.inf, 0.0
    spectrum = np.fft.rfft(x - x.mean(axis=1, keepdims=True), n=2 * n)
    acov = np.fft.irfft(np.abs(spectrum) ** 2, n=2 * n)[:, :n].mean(axis=0) / n
    rho = 1 - (within - acov) / total
    rho[0] = 1
    pairs = rho[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    pairs = np.maximum(np.minimum.accumulate(pairs), 0)
    return np.sqrt(total / within), x.size / max(1.0, 2 * pairs.sum() - 1)


def _diagnose(values):
    half = values.shape[1] // 2
    split = np.vstack((values[:, :half], values[:, -half:]))

    def normal(x):
        ranks = rankdata(x).reshape(x.shape)
        return ndtri((ranks - 0.375) / (ranks.size + 0.25))

    rhat, bulk = _chain_stats(normal(split))
    folded = _chain_stats(normal(np.abs(split - np.median(split))))[0]
    tail = min(
        _chain_stats((split <= q).astype(float))[1] for q in np.quantile(split, [0.05, 0.95])
    )
    return max(rhat, folded), bulk, tail


def sample_posterior(
    result, draws=1000, *, warmup=500, chains=4, seed=42, sampler="blocked", mode_starts=None
):
    """Sample all free parameters with independent preconditioned Metropolis chains."""
    for value, name, minimum in [(chains, "chains", 2), (warmup, "warmup", 0), (draws, "draws", 8)]:
        _count(value, name, minimum)
    if sampler not in ("blocked", "mixed", "random_walk", "multimodal"):
        raise ValueError("sampler must be 'blocked', 'mixed', 'random_walk' or 'multimodal'")
    if mode_starts is not None and sampler != "multimodal":
        raise ValueError("mode_starts requires sampler='multimodal'")
    if result.estimator != "map" or not result.converged:
        raise ValueError("Posterior sampling requires a converged MAP fit")
    m = result._engine
    problem = Problem(m)
    if not problem.size:
        raise ValueError("Posterior sampling requires at least one free parameter")
    if not np.isfinite(_log_density(problem, result.coordinates)):
        raise ValueError("Nonfinite initial posterior density")
    root = _proposal(result, problem)
    warnings, labels, extra = [], [], {}
    if m.options.integration == "adaptive" and (result.diagnostics.get("adaptive_limit_rows")
                                                 or result.diagnostics["grid_tail_risk_rows"]):
        warnings.append("Unresolved adaptive integration at the fitted parameters. "
                        "Check the likelihood before interpreting draws")
    modes = None
    if sampler == "multimodal":
        modes, extra = _find_modes(result, problem, root, mode_starts, warnings)
    elif result.diagnostics["sign_aliases"] or result.diagnostics["start_disagreement"]:
        warnings.append(
            "Fit diagnostics indicate competing solutions. Chains start near one fit and "
            "may miss other modes. Compare separate starts before interpreting intervals"
        )
    scatter = None
    if sampler in ("blocked", "multimodal") and problem.fit_scatter:
        scatter = _scatter_proposal(problem, result.coordinates, root)
    states, rates, scales, moves = [], [], [], []
    for i, stream in enumerate(np.random.SeedSequence(seed).spawn(chains)):
        center = result.coordinates
        if modes is not None:
            # Initial basins alternate across chains. The proposal mixture stays
            # fixed. Use the common root for the blocked scatter step's axis.
            center = modes.centers[i % len(modes.centers)]
        chain, rate, scale, counts = _chain(
            problem, center, root, draws, warmup, np.random.default_rng(stream),
            mixed=sampler != "random_walk", scatter=scatter, modes=modes,
        )
        if modes is not None:
            # Measure changes in visited states, not the proposal component.
            labels.append(modes.components(chain).argmax(axis=1))
        # Transfer the retained draws once per chain, leaving the proposal
        # generator and acceptance test on the host for reproducible seeding.
        states.extend(problem.decode(z)[0] for z in tensor(chain, device=m.device))
        rates.append(rate)
        scales.append(scale)
        moves.append(counts)
    index = pd.MultiIndex.from_product([range(chains), range(draws)], names=["chain", "draw"])
    if modes is not None:
        extra.update(_mode_diagnostics(np.asarray(labels), len(modes.centers), warnings))
    diag = dict(
        warmup=warmup,
        chains=chains,
        draws=draws,
        seed=seed,
        acceptance=rates,
        proposal_scale=scales,
        sampler=sampler,
        moves=moves,
        rhat={},
        ess_bulk={},
        ess_tail={},
        warnings=warnings,
        **extra,
    )
    output = Draws("posterior", m, states, index, diag)
    fixed = set(m.options.fixed)
    if m.options.fixed_scatter is not None:
        fixed.add(SCATTER)
    for name, column in output.samples.items():
        if name in fixed:
            continue
        stats = _diagnose(column.to_numpy().reshape(chains, draws))
        for key, value in zip(("rhat", "ess_bulk", "ess_tail"), stats):
            diag[key][name] = float(value)
    # Independent jumps matching a Gaussian-like mode may legitimately have
    # near-unit acceptance. Check for an underscaled local walk separately.
    high = (any(m["local_accepted"] > 0.8 * m["local_proposed"] for m in moves)
            if modes is not None else any(r > 0.8 for r in rates))
    if high or any(r < 0.1 for r in rates):
        warnings.append("Unusual acceptance rate. Inspect chain traces")
    if any(v > 1.01 for v in diag["rhat"].values()):
        warnings.append("Split R-hat above 1.01. Check for unmixed chains")
    if any(v < 400 for key in ("ess_bulk", "ess_tail") for v in diag[key].values()):
        warnings.append("Bulk or tail effective sample size below 400. Run longer chains")
    diag["converged"] = not warnings
    return output
