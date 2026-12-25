"""Analytic Gaussian updates and differentiable, constrained importance integration."""

import math
import torch
from scipy.stats import qmc
from .data import DTYPE, tensor

LOG2PI = math.log(2 * math.pi)
NORMAL_LIMIT = 12.0
logcdf = torch.special.log_ndtr


def normal_logpdf(residual, variance):
    return -0.5 * (LOG2PI + variance.log() + residual.square() / variance)


def response_logpdf(residual, variance, minus, plus, *, split_rows=None, allow_zero=True):
    """Exact convolution of intrinsic Gaussian noise with a two-piece normal.

    residual = predicted true mean - observed. For each half, complete the
    square in the true response and integrate over that half-line.
    """
    if split_rows is None:
        # Standalone calls can have different widths at each array element.
        # Fitted models cache the row indices once for all draws and steps.
        args = torch.broadcast_tensors(residual, variance, minus, plus)
        rows = (args[2] != args[3]).reshape(-1).nonzero().flatten()
        flat = response_logpdf(*(a.reshape(-1) for a in args), split_rows=rows)
        return flat.reshape(args[0].shape)
    plain = normal_logpdf(residual, variance + minus.square())
    if not split_rows.numel():
        return plain
    r, v, left, right = (a.index_select(0, split_rows) for a in (residual, variance, minus, plus))
    # Evaluate the split kernel directly at zero variance. Keep inactive
    # branches finite so that both first and second derivatives remain valid.
    if allow_zero:
        exact = v == 0
        kernel = (2 / (left + right)).log() - 0.5 * (
            LOG2PI + (r / torch.where(r < 0, left, right)).square()
        )
        v = v.masked_fill(exact, 1.0)
        r = r.masked_fill(exact, 0.0)

    def part(sigma, sign):
        total = v + sigma.square()
        return (
            (2 * sigma / (left + right)).log()
            + normal_logpdf(r, total)
            + logcdf(sign * r * sigma / (v * total).sqrt())
        )

    convolved = torch.logsumexp(torch.stack([part(left, -1), part(right, 1)]), 0)
    if allow_zero:
        convolved = torch.where(exact, kernel, convolved)
    return plain.index_copy(0, split_rows, convolved)


def _quantile(target):
    """Inverse standard normal CDF for log probabilities, including extreme tails."""
    z = torch.special.ndtri(target.clamp(min=-680, max=-1e-16).exp())
    tail = target < -680
    if not target.is_cuda and not tail.any():
        return z
    # Avoid a device synchronization and a dynamically sized gather on CUDA.
    t = target.clamp_max(-680) if target.is_cuda else target[tail]
    x = -(-2 * t).sqrt()
    for _ in range(4):
        log_cdf = logcdf(x)
        x = x - (log_cdf - t) * (0.5 * (LOG2PI + x.square()) + log_cdf).exp()
    if target.is_cuda:
        return torch.where(tail, x, z)
    return z.masked_scatter(tail, x)


def nodes(d, count, seed, *, device=None):
    if not isinstance(count, int) or count < 2 or count & (count - 1):
        raise ValueError("samples must be a power of 2 >= 2")
    grid = qmc.Sobol(2 * d, scramble=True, seed=seed).random_base2(count.bit_length() - 1)
    u = tensor(grid, device=device).clamp(1e-15, 1 - 1e-15)
    return torch.special.ndtri(u[:, :d]), u[:, d:]


def normal_grid(count, *, device=None, method="normal_grid"):
    """Midpoint rule for a standard normal, uniform in z instead of its CDF.

    A narrow response far from the predictor mean can be well beyond all
    inverse-CDF Sobol nodes. Use an equally spaced rule out to 12 SD in both
    directions. Normalize the weights for a constant signal. The predictor
    marginal itself is computed analytically.
    """
    if not isinstance(count, int) or count < 64 or count & (count - 1):
        raise ValueError(f"{method} samples must be a power of 2 >= 64")
    z = torch.arange(count, device=device, dtype=DTYPE)
    z = ((z + 0.5) * (2 / count) - 1) * NORMAL_LIMIT
    return z[:, None], torch.log_softmax(-0.5 * z.square(), dim=0)


def interval(mean, variance, lower, upper, *, finite=None):
    """Return log probability and standardized limits. Zero variance is deterministic."""
    fixed = variance <= 0
    sd = variance.masked_fill(fixed, 1.0).sqrt()
    if finite is None:
        finite = torch.isfinite(lower).all(), torch.isfinite(upper).all()
    a = (lower - mean) / sd if finite[0] else None
    b = (upper - mean) / sd if finite[1] else None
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


def truncated(mean, cov, bound, *, finite=None):
    """P(bound), conditional mean and covariance via a scalar projection."""
    h, lower, upper = bound
    v = cov @ h
    var = v @ h
    prob, a, b, sd = interval(mean @ h, var, lower, upper, finite=finite)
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


def cholesky(cov):
    """Return nonfinite CUDA trials to the solver without waiting for factorization status."""
    if not cov.is_cuda:
        return torch.linalg.cholesky(cov)
    if cov.shape[-1] == 1:
        return cov.sqrt()
    root, info = torch.linalg.cholesky_ex(cov, check_errors=False)
    return root.masked_fill((info != 0)[..., None, None], math.nan)


def _simulate(mean, cov, bounds, grid, *, prior=False, finite=None):
    """Sequential Gaussian projections. Track each truncation probability in the weight."""
    base, uniforms = grid
    noise = None
    if not prior:
        fixed = cov.diagonal(dim1=-2, dim2=-1) == 0
        root = cholesky(cov + torch.diag_embed(fixed.double()))
        noise = (base @ root.mT).masked_fill(fixed[:, None, :], 0.0)
    m = mean[:, None, :]
    logw = mean.new_zeros((len(mean), len(base)))
    for i, (h, lower, upper) in enumerate(bounds):
        v = cov @ h
        var = v @ h
        logp, a, b, sd = interval(
            m @ h,
            var[:, None],
            lower[:, None],
            upper[:, None],
            finite=finite[i] if finite is not None else None,
        )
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


def prior_gate(mu, T, bounds, grid, *, finite=None):
    if not bounds:
        return 0.0
    if len(bounds) == 1:
        h, lo, hi = bounds[0]
        return interval(mu @ h, h @ T @ h, lo, hi, finite=finite[0] if finite else None)[0]
    n = len(bounds[0][1])
    _, w = _simulate(
        mu.expand(n, -1), T.expand(n, -1, -1), bounds, grid, prior=True, finite=finite
    )
    return logavg(w)


def split_correction(minus, plus):
    """Cache the measurement-only factors of the proposal density ratio."""
    active = minus != plus
    if not active.any():
        return None
    left = torch.where(active, minus, 1.0)[:, None, :]
    right = torch.where(active, plus, 1.0)[:, None, :]
    wide = torch.maximum(left, right)
    return left, right, wide, (2 * wide / (left + right)).log()


def proposals(z, mean, cov, bounds, grid, correction, *, finite=None):
    """Use the wider Gaussian for each split bar, then correct its density."""
    draws, logw = _simulate(mean, cov, bounds, grid, finite=finite)
    if correction is not None:
        left, right, wide, log_ratio = correction
        diff = draws - z[:, None, :]
        side = torch.where(diff < 0, left, right)
        logw = logw + (log_ratio - 0.5 * ((diff / side).square() - (diff / wide).square())).sum(2)
    return draws, logw
