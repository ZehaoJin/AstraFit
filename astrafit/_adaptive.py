"""Adaptive Gaussian expectations for one unrestricted latent coordinate."""

import math

import torch

from .integration import LOG2PI, NORMAL_LIMIT


# Positive half of the embedded Gauss 7 / Kronrod 15 rule on [-1, 1].
# Every other node (starting at index 1 of the full rule) is a Gauss node.
_POSITIVE = (
    .20778495500789847, .40584515137739717, .58608723546769113,
    .74153118559939444, .86486442335976907, .94910791234275852, .99145537112081264,
)
_KRONROD = (
    .20948214108472783, .20443294007529889, .19035057806478541, .16900472663926790,
    .14065325971552592, .10479001032225018, .06309209262997855, .02293532201052922,
)
_GAUSS = (.41795918367346939, .38183005050511894, .27970539148927667, .12948496616886969)


def _symmetric(like, weights):
    return like.new_tensor(weights[:0:-1] + weights).log()


class AdaptiveNormal:
    """Choose panels independently by row and replay the mesh with autograd."""

    def __init__(self, grid):
        count = len(grid)
        nodes = tuple(-x for x in reversed(_POSITIVE)) + (0.,) + _POSITIVE
        self.x = grid.new_tensor(nodes)
        self.probes = grid.new_tensor((-1., *nodes, 1.))
        self.kronrod = _symmetric(grid, _KRONROD)
        self.gauss = _symmetric(grid, _GAUSS)
        panels = count // 16
        self.half = NORMAL_LIMIT / panels
        self.center = (torch.arange(panels, dtype=grid.dtype, device=grid.device)
                       + 0.5 - panels / 2) * (2 * self.half)
        self.rounds = 20 + int(math.log2(panels))

    def _estimate(self, evaluate, sigma, center, half):
        # Also probe panel boundaries. A thin peak between quadrature nodes
        # may be missed by BOTH rules. Force refinement across a rapid passage
        # through y until the signal step is smaller than a response SD.
        z = center[..., None] + half[..., None] * self.probes
        residual, parts = evaluate(z.flatten(1))
        r = residual.view_as(z)
        lo, hi = r[..., :-1], r[..., 1:]
        width = sigma[:, None, None]
        crossing = ((torch.minimum(lo, hi) <= width) &
                    (torch.maximum(lo, hi) >= -width) &
                    ((hi - lo).abs() > width)).any(-1)

        log_f = parts.view_as(z)[..., 1:-1] - 0.5 * (LOG2PI + z[..., 1:-1].square())
        high = torch.logsumexp(log_f + self.kronrod, 2) + half.log()
        low = torch.logsumexp(log_f[..., 1::2] + self.gauss, 2) + half.log()
        # log |K-G|, retaining precision when the two integrals agree.
        delta = torch.maximum(high, low) + (-torch.expm1(-(high - low).abs())).log()
        delta = delta.masked_fill((high == low), -math.inf)
        return high, delta, crossing

    @torch.no_grad()
    def _mesh(self, evaluate, sigma, exact):
        # The discrete choice of dyadic panels is detached. For a chosen
        # mesh their endpoints in standardized coordinates are constants.
        center = self.center.expand(len(sigma), -1)
        half = torch.full_like(center, self.half)
        value, error, crossing = self._estimate(evaluate, sigma, center, half)
        for step in range(self.rounds + 1):
            total = torch.logsumexp(value, 1)
            ratio = torch.logsumexp(error, 1) - total
            need = ((ratio > math.log(1e-10)) | crossing.any(1)) & ~exact
            if step == self.rounds or not bool(need.any()):
                break

            # Split the four highest-priority panels per unresolved row.
            # Each panel has at most half its parent's width. Inactive rows
            # keep all previous panels and acquire only zero-weight padding.
            priority = error.masked_fill(crossing, math.inf)
            index = priority.topk(4, dim=1).indices
            mid = center.gather(1, index)
            radius = 0.5 * half.gather(1, index)
            children = torch.cat((mid - radius, mid + radius), 1)
            widths = torch.cat((radius, radius), 1)
            estimates = self._estimate(evaluate, sigma, children, widths)

            def update(old, new, padding):
                left, right = new.chunk(2, dim=1)
                left = torch.where(need[:, None], left, old.gather(1, index))
                right = torch.where(need[:, None], right, padding)
                return torch.cat((old.scatter(1, index, left), right), 1)

            center = update(center, children, mid)
            half = update(half, widths, 0.)
            value = update(value, estimates[0], -math.inf)
            error = update(error, estimates[1], -math.inf)
            crossing = update(crossing, estimates[2], False)
        return center, half, torch.nn.functional.softplus(ratio).masked_fill(exact, 0.), need

    def integrate(self, evaluate, sigma, exact):
        center, half, error, limited = self._mesh(evaluate, sigma, exact)
        z = center[..., None] + half[..., None] * self.x
        log_weight = self.kronrod + half.log()[..., None] - 0.5 * (LOG2PI + z.square())
        _, parts = evaluate(z.flatten(1))
        masses = parts + log_weight.flatten(1)
        count = 15 * (half > 0).sum(1)
        return masses, parts[:, 0], {
            "adaptive_log_error": error,
            "adaptive_nodes": count.masked_fill(exact, 0),
            "adaptive_limit": limited,
        }
