"""Analytic Gaussian updates and differentiable, constrained importance integration."""

import math
import torch
from scipy.stats import qmc
from .data import tensor

LOG2PI = math.log(2 * math.pi)
logcdf = torch.special.log_ndtr


def normal_logpdf(residual, variance):
    return -0.5 * (LOG2PI + variance.log() + residual.square() / variance)


def response_logpdf(residual, variance, minus, plus):
    """Exact convolution of intrinsic Gaussian noise with a two-piece normal.

    residual = predicted true mean - observed. For each half, complete the
    square in the true response and integrate over that half-line.
    """
    plain = normal_logpdf(residual, variance + minus.square())
    # With no intrinsic or propagated variance the kernel itself is exact.
    split = (minus != plus) & (variance == 0)
    if split.any():
        a, b, r = minus[split], plus[split], residual[split]
        plain = plain.clone()
        plain[split] = (2 / (a + b)).log() - 0.5 * (
            LOG2PI + (r / torch.where(r < 0, a, b)).square()
        )
    mixed = (minus != plus) & ~split
    if not mixed.any():
        return plain
    r, v, left, right = (a[mixed] for a in (residual, variance, minus, plus))

    def part(sigma, sign):
        total = v + sigma.square()
        return (
            (2 * sigma / (left + right)).log()
            + normal_logpdf(r, total)
            + logcdf(sign * r * sigma / (v * total).sqrt())
        )

    out = plain.clone()
    out[mixed] = torch.logsumexp(torch.stack([part(left, -1), part(right, 1)]), 0)
    return out


def _quantile(target):
    """Inverse standard normal CDF for log probabilities, including extreme tails."""
    z = torch.special.ndtri(target.clamp(min=-680, max=-1e-16).exp())
    tail = target < -680
    if tail.any():
        t = target[tail]
        x = -(-2 * t).sqrt()
        for _ in range(4):
            log_cdf = logcdf(x)
            x = x - (log_cdf - t) * (0.5 * (LOG2PI + x.square()) + log_cdf).exp()
        z = z.clone()
        z[tail] = x
    return z


def nodes(d, count, seed):
    if not isinstance(count, int) or count < 2 or count & (count - 1):
        raise ValueError("samples must be a power of 2 >= 2")
    grid = qmc.Sobol(2 * d, scramble=True, seed=seed).random_base2(count.bit_length() - 1)
    u = tensor(grid).clamp(1e-15, 1 - 1e-15)
    return torch.special.ndtri(u[:, :d]), u[:, d:]


def interval(mean, variance, lower, upper):
    """Return log probability and standardized limits. Zero variance is deterministic."""
    fixed = variance <= 0
    sd = variance.masked_fill(fixed, 1.0).sqrt()
    a = (lower - mean) / sd if torch.isfinite(lower).all() else None
    b = (upper - mean) / sd if torch.isfinite(upper).all() else None
    if a is None:
        logp = logcdf(b)
    elif b is None:
        logp = logcdf(-a)
    else:
        flip = a > 0
        hi, lo = torch.where(flip, -a, b), torch.where(flip, -b, a)
        u = logcdf(hi)
        logp = u + (-(logcdf(lo) - u).expm1()).log()
    return logp.masked_fill(fixed, 0.0), a, b, sd


def truncated(mean, cov, bound):
    """P(bound), conditional mean and covariance via a scalar projection."""
    h, lower, upper = bound
    v = cov @ h
    var = v @ h
    prob, a, b, sd = interval(mean @ h, var, lower, upper)
    direction = v / sd[..., None]

    def ratio(x):
        if x is None:
            return 0.0, 0.0
        pdf = (-0.5 * (LOG2PI + x.square()) - prob).exp()
        return pdf, x * pdf

    pa, aa = ratio(a)
    pb, bb = ratio(b)
    shift = pa - pb
    delta = aa - bb - shift.square()
    return (
        prob,
        mean + shift[..., None] * direction,
        cov + delta[..., None, None] * direction[..., None] * direction[..., None, :],
    )


def _simulate(mean, cov, bounds, grid, *, prior=False):
    """Sequential Gaussian projections. Track each truncation probability in the weight."""
    base, uniforms = grid
    fixed = cov.diagonal(dim1=-2, dim2=-1) == 0
    root = torch.linalg.cholesky(cov + torch.diag_embed(fixed.double()))
    noise = None if prior else (base @ root.mT).masked_fill(fixed[:, None, :], 0.0)
    m = mean[:, None, :]
    logw = mean.new_zeros((len(mean), len(base)))
    for i, (h, lower, upper) in enumerate(bounds):
        v = cov @ h
        var = v @ h
        logp, a, b, sd = interval(m @ h, var[:, None], lower[:, None], upper[:, None])
        logw = logw + logp
        if prior and i == len(bounds) - 1:
            break
        u = uniforms[:, i]
        if a is None:
            t = _quantile(logp + u.log())
        elif b is None:
            t = -_quantile(logp + u.log())
        else:
            flip = a > 0
            left = torch.where(flip, -b, a)
            # Mirror the same quantile on reflection. logsumexp also avoids
            # overflowing second derivatives for widely separated tail limits.
            quantile = torch.where(flip, 1 - u, u)
            t = _quantile(
                torch.logsumexp(
                    torch.stack([logcdf(left).expand_as(logw), logp + quantile.log()]), 0
                )
            )
            t = torch.where(flip, -t, t)
        unit = v / sd
        m = m + t[:, :, None] * unit[:, None, :]
        if noise is not None:
            noise = noise - ((noise @ h) / sd)[:, :, None] * unit[:, None, :]
        cov = cov - unit[:, :, None] * unit[:, None, :]
    return (None if prior else m + noise), logw


def logavg(weights):
    return torch.logsumexp(weights, 1) - math.log(weights.shape[1])


def prior_gate(mu, T, bounds, grid):
    if not bounds:
        return 0.0
    if len(bounds) == 1:
        h, lo, hi = bounds[0]
        return interval(mu @ h, h @ T @ h, lo, hi)[0]
    n = len(bounds[0][1])
    _, w = _simulate(mu.expand(n, -1), T.expand(n, -1, -1), bounds, grid, prior=True)
    return logavg(w)


def proposals(z, mean, cov, bounds, grid, minus, plus):
    """Use the wider Gaussian for each split bar, then correct its density."""
    draws, logw = _simulate(mean, cov, bounds, grid)
    if (minus != plus).any():
        # Coordinates with asymmetric bars are independent of other measurement errors.
        active = minus != plus
        left = torch.where(active, minus, 1.0)[:, None, :]
        right = torch.where(active, plus, 1.0)[:, None, :]
        wide = torch.maximum(left, right)
        diff = draws - z[:, None, :]
        side = torch.where(diff < 0, left, right)
        logw = logw + (
            (2 * wide / (left + right)).log()
            - 0.5 * ((diff / side).square() - (diff / wide).square())
        ).sum(2)
    return draws, logw
