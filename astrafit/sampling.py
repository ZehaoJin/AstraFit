"""Pairs bootstrap, joint random-walk Metropolis and predictive simulation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri
from scipy.stats import rankdata, truncnorm

from .data import Observations, tensor
from .engine import InvalidTangent, Regression
from .inference import Problem, SCATTER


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


def _physical(m, args):
    coeff, s, mu, cov = args
    row = dict(zip(m.formula.params, map(float, coeff)))
    row[SCATTER] = float(s)
    if m.d and isinstance(m.options.population, str):
        names = [m.formula.variables[j] for j in m.cols]
        width = cov.diag().sqrt()
        for i, name in enumerate(names):
            row[f"population_mean[{name}]"] = float(m.center[i] + m.scale[i] * mu[i])
            row[f"population_sd[{name}]"] = float(m.scale[i] * width[i])
            if m.options.population == "full":
                for j in range(i):
                    row[f"population_corr[{name},{names[j]}]"] = float(
                        cov[i, j] / (width[i] * width[j])
                    )
    return row


class Draws:
    """Physical parameter draws and diagnostics for one specified equation."""

    def __init__(self, method, engine, states, index, diagnostics):
        self.method, self.diagnostics = method, diagnostics
        self._engine, self._states = engine, states
        self.samples = pd.DataFrame([_physical(engine, s) for s in states], index=index)

    def intervals(self, level=0.95):
        """Equal-tail posterior credible intervals or percentile bootstrap intervals."""
        return _quantiles(self.samples, level)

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
        values = np.stack([_predict_one(pred, state, kind, rng) for state in self._states])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite predictive draw. Check the equation domain")
        intervals = _quantiles(pd.DataFrame(values), level)
        intervals.index = obs.frame.index
        return intervals


def _latent(m, mu, cov, rng):
    """Draw a true predictor vector per row given the measured predictors."""
    _, mean, C, _, _, nodes, weights = m.hosts(mu, cov)
    if nodes is not None:
        # Draw independently across rows from the same weighted rule as the fit.
        if not torch.isfinite(weights.logsumexp(1)).all():
            raise ValueError("Invalid latent importance weights")
        cdf = weights.exp().cumsum(1)
        idx = (cdf < tensor(rng.random((m.n, 1)))).sum(1).clamp_max(nodes.shape[1] - 1)
        return nodes[torch.arange(m.n), idx]

    fixed = C.diagonal(dim1=-2, dim2=-1) == 0
    root = torch.linalg.cholesky(C + torch.diag_embed(fixed.double()))
    noise = (root @ tensor(rng.normal(size=(m.n, m.d, 1)))).squeeze(-1).masked_fill(fixed, 0)
    if m.bounds:
        # Replace only the constrained projection with a truncated normal.
        h, lo, hi = m.bounds[0]
        v = C @ h
        sd = (v @ h).clamp_min(0).sqrt()
        ix = sd > 0
        offset = mean[ix] @ h
        a, b = ((end[ix] - offset) / sd[ix] for end in (lo, hi))
        t = tensor(truncnorm.ppf(rng.random(len(a)), a.numpy(), b.numpy()))
        noise[ix] += ((t - (noise[ix] @ h) / sd[ix]) / sd[ix])[:, None] * v[ix]
    return mean + noise


def _predict_one(m, state, kind, rng):
    if m.parts:
        return np.concatenate([_predict_one(p, state, kind, rng) for p in m.parts])[m.order]
    coeff, s, mu, cov = state
    if m.mixture and mu is None:
        logw, means, covs = m.component_prior()
        hosts = torch.stack([m.hosts(a, b)[0] for a, b in zip(means, covs)])
        cumulative = torch.softmax(hosts + logw, 0).cumsum(0)
        index = (cumulative < tensor(rng.random(m.n))).sum(0).clamp_max(len(means) - 1)
        samples = np.stack(
            [_predict_one(m, (coeff, s, a, b), kind, rng) for a, b in zip(means, covs)]
        )
        return samples[index.numpy(), np.arange(m.n)]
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
    y = y.detach().numpy()
    if kind != "signal":
        intrinsic = float(s) * rng.normal(size=m.n)
        robust = m.options.robust
        if robust is not None:
            probability, ratio = robust
            intrinsic[rng.random(m.n) < probability] *= ratio
        y = y + intrinsic
    if kind == "measured":
        # The two-piece measurement kernel is defined on true minus observed.
        left = rng.random(m.n) * (minus + plus).numpy() < minus.numpy()
        y = y + abs(rng.normal(size=m.n)) * np.where(left, minus.numpy(), -plus.numpy())
    return y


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
    z = tensor(point)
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
    """Local covariance preconditioner with a diagonal fallback near a boundary."""
    H = result.hessian
    if H is not None and np.isfinite(H).all():
        try:
            return np.linalg.cholesky(np.linalg.inv((H + H.T) / 2))
        except np.linalg.LinAlgError:
            pass
    # Estimate coordinate scales from the distance for a drop of one log unit.
    x = result.coordinates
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


def _chain(problem, center, root, draws, warmup, rng):
    d = len(center)
    point, current = center, _log_density(problem, center)
    for attempt in range(50):
        trial = center + (2 * 0.9**attempt) * (root @ rng.normal(size=d))
        logp = _log_density(problem, trial)
        if np.isfinite(logp):
            point, current = trial, logp
            break
    scale = 2.38 / np.sqrt(d)
    target = 0.44 if d == 1 else 0.234
    retained = np.empty((draws, d))
    accepted = 0
    for i in range(warmup + draws):
        trial = point + scale * (root @ rng.normal(size=d))
        logp = _log_density(problem, trial)
        accept = np.log1p(-rng.random()) < logp - current
        if accept:
            point, current = trial, logp
        if i < warmup:
            # Robbins-Monro updates stop completely before retaining draws.
            scale *= np.exp((float(accept) - target) / (i + 10) ** 0.6)
        else:
            retained[i - warmup] = point
            accepted += int(accept)
    return retained, accepted / draws, scale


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


def sample_posterior(result, draws=1000, *, warmup=500, chains=4, seed=42):
    """Sample all free parameters with independent preconditioned Metropolis chains."""
    for value, name, minimum in [(chains, "chains", 2), (warmup, "warmup", 0), (draws, "draws", 8)]:
        _count(value, name, minimum)
    if result.estimator != "map" or not result.converged:
        raise ValueError("Posterior sampling requires a converged MAP fit")
    m = result._engine
    problem = Problem(m)
    if not problem.size:
        raise ValueError("Posterior sampling requires at least one free parameter")
    if not np.isfinite(_log_density(problem, result.coordinates)):
        raise ValueError("Nonfinite initial posterior density")
    root = _proposal(result, problem)
    states, rates, scales = [], [], []
    for stream in np.random.SeedSequence(seed).spawn(chains):
        chain, rate, scale = _chain(
            problem, result.coordinates, root, draws, warmup, np.random.default_rng(stream)
        )
        states.extend(problem.decode(tensor(z))[0] for z in chain)
        rates.append(rate)
        scales.append(scale)
    index = pd.MultiIndex.from_product([range(chains), range(draws)], names=["chain", "draw"])
    warnings = []
    diag = dict(
        warmup=warmup,
        chains=chains,
        draws=draws,
        seed=seed,
        acceptance=rates,
        proposal_scale=scales,
        rhat={},
        ess_bulk={},
        ess_tail={},
        warnings=warnings,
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
    if any(r < 0.1 or r > 0.8 for r in rates):
        warnings.append("Unusual acceptance rate. Inspect chain traces")
    if any(v > 1.01 for v in diag["rhat"].values()):
        warnings.append("Split R-hat above 1.01. Check for unmixed chains")
    if any(v < 400 for key in ("ess_bulk", "ess_tail") for v in diag[key].values()):
        warnings.append("Bulk or tail effective sample size below 400. Run longer chains")
    diag["converged"] = not warnings
    return output
