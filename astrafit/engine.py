"""Latent multivariate normal regression in training-standardized coordinates."""

import ast
import math
from functools import cached_property
import numpy as np
import pandas as pd
import torch

from ._adaptive import AdaptiveNormal
from .data import as_bounds, tensor, limits, DTYPE
from .population import GaussianMixture, combine_reports
from .support import FixedRule, prepare
from .integration import (
    LOG2PI,
    NORMAL_LIMIT,
    cholesky,
    interval,
    logavg,
    nodes,
    normal_grid,
    normal_logpdf,
    prior_gate,
    proposals,
    response_logpdf,
    split_correction,
    truncated,
)


class InvalidTangent(ValueError):
    """A trial parameter left the differentiable region of an equation."""


class Regression:
    def __init__(self, formula, data, options, training=None):
        self.device = torch.device(options.device)
        self.data = data = data.to(self.device)
        self.formula, self.options = formula, options
        self.x, self.y = data.values[:, :-1], data.values[:, -1]
        self.ym, self.yp = data.minus[:, -1], data.plus[:, -1]
        self.n = len(self.y)
        if data.has_response and options.fixed_scatter == 0 and (self.ym == 0).any():
            raise ValueError("fixed_scatter=0 requires positive response errors on every row")
        # Measurement activity stays separate from the population's coordinates.
        # The zero rows of S below condition exactly on W. The joint Gaussian
        # therefore supplies p(X | W) without changing W or adding a noise floor.
        fixed_population = isinstance(options.population, GaussianMixture)
        joint = options.population == "joint" or (
            fixed_population and set(options.population.names) == set(formula.variables)
        )
        if joint and not data.active:
            raise ValueError("Joint predictor populations require a noisy predictor")
        self.cols = list(range(len(formula.variables))) if joint else list(data.active)
        self.exact_covariates = tuple(
            name for j, name in enumerate(formula.variables) if j not in data.active
        )
        self.models_exact = joint and bool(self.exact_covariates)
        self._columns = torch.as_tensor(self.cols, dtype=torch.long, device=self.device)
        self.d = d = len(self.cols)
        self._split_rows = (self.ym != self.yp).nonzero().flatten()
        self.censored = None
        if data.censoring is not None:
            labels = data.censoring
            self.censored = tensor(
                np.select([labels == "upper", labels == "lower"], [-1.0, 1.0], 0.0),
                device=self.device,
            )
            self._censored_rows = torch.as_tensor(
                np.flatnonzero(labels != "detected"), dtype=torch.long, device=self.device
            )
        self.mixture = None
        if fixed_population:
            w, means, covs = options.population.components(
                [formula.variables[j] for j in self.cols], device=self.device
            )
        self.parts = []
        self.region = None
        self.fixed_rule = None
        if (options.exclude or options.domain is not None) and options.integration == "tangent":
            raise ValueError("Use integration='quadrature' with exclude or domain")
        self.affine = formula.affine(data.active)
        if options.integration not in ("tangent", "quadrature", "normal_grid", "adaptive"):
            raise ValueError("integration must be 'tangent', 'quadrature', 'normal_grid' or 'adaptive'")
        self.gaussian_grid = options.integration in ("normal_grid", "adaptive")
        self.adaptive = None
        if self.gaussian_grid and not self.adaptive_eligible:
            raise ValueError(
                f"{options.integration} requires one noisy predictor, symmetric predictor errors "
                "and unrestricted support. Use integration='quadrature' for other cases"
            )
        if not d:
            self.bounds = limits(data, options.constraints, None, None)
            prepare(self)
            self.grid = None
            return
        x = self._active_x = self.x.index_select(1, self._columns)
        self.eye = torch.eye(d, dtype=DTYPE, device=self.device)
        if training is None:
            self.center, self.scale = x.mean(0), x.std(0)
            if fixed_population:
                self.scale = torch.where(self.scale > 0, self.scale, covs[0].diag().sqrt())
            refs = []
            defaults = torch.stack((self.center, self.scale), 1).tolist()
            for i, j in enumerate(self.cols):
                name = formula.variables[j]
                ref = options.reference.get(name, defaults[i])
                if not np.isfinite(ref).all() or ref[1] <= 0:
                    raise ValueError(
                        f"Set reference={{'{name}': (center, positive_scale)}} for constant noisy data"
                    )
                refs.append(ref)
            refs = tensor(refs, device=self.device)
            self.scale = torch.where(self.scale == 0, refs[:, 1], self.scale)
            self.location = (refs[:, 0] - self.center) / self.scale
            self.ratio = refs[:, 1] / self.scale
        else:
            self.center, self.scale = training.center, training.scale
        self.z = (x - self.center) / self.scale
        if fixed_population:
            self.mixture = (
                w,
                (means - self.center) / self.scale,
                covs / torch.outer(self.scale, self.scale),
            )
        self.jac = self.scale.log().sum()
        self.xm = data.minus.index_select(1, self._columns) / self.scale
        self.xp = data.plus.index_select(1, self._columns) / self.scale
        self._exact = self.xm == 0
        self._correction = split_correction(self.xm, self.xp)
        block = data.covariance.index_select(1, self._columns)
        self.S = block.index_select(2, self._columns) / torch.outer(self.scale, self.scale)
        if options.exclude or options.domain is not None:
            self.region = prepare(self)
        self.bounds = (self.region.cells[0][0] if self.region is not None else
                       limits(data, options.constraints, self.center, self.scale, columns=self.cols))
        # Each linear bound is finite on the same sides for every row.
        # Cache these decisions outside the repeated likelihood evaluations.
        self._finite = [
            (bool(torch.isfinite(lo).all()), bool(torch.isfinite(hi).all()))
            for _, lo, hi in self.bounds
        ]
        numerical = (self.xm != self.xp).any(1)
        if self.bounds:
            numerical |= self.ym != self.yp
            if self.censored is not None:
                numerical |= self.censored != 0
        fixed_points = self.region is not None and self.region.fixed
        if (len(self.bounds) > 1 or fixed_points
                or (not self.affine and options.integration != "tangent")):
            numerical[:] = True
        numerical = numerical.cpu().numpy()
        self.grid = None
        if numerical.any():
            self.grid = (
                normal_grid(options.samples, device=self.device, method=options.integration)
                if self.gaussian_grid
                else nodes(d, options.samples, options.seed, device=self.device)
            )
            if options.integration == "adaptive":
                self.adaptive = AdaptiveNormal(self.grid[0])
        if fixed_points:
            self.fixed_rule = FixedRule(self.region)
        if numerical.any() and not numerical.all() and self.region is None:
            # The two blocks use identical population coordinates and priors.
            # A split bar on one row must not change the accuracy for other rows.
            indices = [np.flatnonzero(mask) for mask in (~numerical, numerical)]
            self.order = np.argsort(np.concatenate(indices))
            self._order = torch.as_tensor(self.order, dtype=torch.long, device=self.device)
            self.parts = [
                Regression(formula, data.subset(idx), options, training=self) for idx in indices
            ]
        # Gaussian measurement errors in x can be correlated with those in y.
        # Condition y noise on the x measurement residual before marginalization.
        cross = block[:, :, -1] / self.scale
        safe = self.S + torch.diag_embed(self._exact.double())
        self.beta = torch.linalg.solve(safe, cross.unsqueeze(-1)).squeeze(-1)
        self.removed = (self.beta * cross).sum(1)

    def physical(self, z, *, prior=False):
        raw = self.x[:, None, :].expand(-1, z.shape[1], -1).clone()
        values = self.center + self.scale * z
        raw[:, :, self._columns] = values if prior else torch.where(
            self._exact[:, None, :], self._active_x[:, None, :], values
        )
        return raw

    def _at(self, z, coeff):
        return self.formula(self.physical(z), coeff)

    @cached_property
    def anchor(self):
        """Feasible expansion points under a reference N(0,I) in training units."""
        if self.region is not None:
            if self.fixed_rule is not None:
                return self.physical(self.fixed_rule.anchor[:, None])[:, 0]
            else:
                _, mean, cov = self.gaussian(torch.zeros_like(self.center), self.eye)
                if self.grid is None:
                    z = self.region.moments(mean, cov, anchor=True)
                    return self.physical(z[:, None])[:, 0]
                draws, logw = self.region.restrict(*self.region.draw(mean, cov))
            score = logw - .5 * (draws - self.z[:, None]).square().sum(2)
            z = draws[torch.arange(self.n, device=self.device), score.argmax(1)]
            return self.physical(z[:, None])[:, 0]
        if not self.bounds:
            return self.x
        mean = self.hosts(torch.zeros_like(self.center), self.eye, moments=True)[3]
        x = self.x.clone()
        x[:, self._columns] = torch.where(
            self._exact, self._active_x, self.center + self.scale * mean
        )
        return x

    def tangent(self, coeff):
        x = self.anchor.detach().requires_grad_(True)
        f = self.formula(x, coeff, active=self.data.active)
        # Simplification may leave only exact inputs, as in z + 0*x.
        g = (torch.autograd.grad(f.sum(), x, create_graph=True, allow_unused=True)[0]
             if f.requires_grad else None)
        g = (torch.zeros_like(x) if g is None else g).index_select(1, self._columns)
        if not torch.isfinite(g).all():
            raise InvalidTangent(
                "Nonfinite tangent derivative. Check the domain or use integration='quadrature'"
            )
        # Re-express the same line relative to measured x for noise conditioning.
        return f + (g * (self.x - x).index_select(1, self._columns)).sum(1), g * self.scale

    def gaussian(self, mu, T):
        A = T + self.S
        L = cholesky(A)
        if L.is_cuda:
            # Avoid a checked CUDA inverse per optimizer step.
            if self.d == 1:
                inv = A.reciprocal()
            else:
                root_inv = torch.linalg.solve_triangular(L, self.eye.expand_as(L), upper=False)
                inv = root_inv.mT @ root_inv
        else:
            inv = torch.cholesky_inverse(L)
        delta = self.z - mu
        alpha = (inv @ delta.unsqueeze(-1)).squeeze(-1)
        base = (
            -0.5
            * (
                self.d * LOG2PI
                + 2 * L.diagonal(dim1=-2, dim2=-1).log().sum(1)
                + (delta * alpha).sum(1)
            )
            - self.jac
        )
        # The S-based update preserves exact cells. Joseph form avoids cancellation.
        m = self.z - (self.S @ alpha.unsqueeze(-1)).squeeze(-1)
        B = self.S @ inv
        K = self.eye - B
        C = B @ T @ B.mT + K @ self.S @ K.mT
        C = (C + C.mT) * 0.5
        return base, m, C

    def hosts(self, mu, T, *, moments=False):
        if self.fixed_rule is not None:
            draws, logw = self.fixed_rule.integrate(mu, T)
            return self._weighted(draws, logw, moments)
        base, m, C = self.gaussian(mu, T)
        if self.grid is not None and self.gaussian_grid:
            # A fixed rule in standardized coordinates preserves derivatives
            # through the conditional location and scale. Exact cells have
            # zero variance, so exclude their square roots from autograd.
            z, logw = self.grid
            sd = C[:, 0].masked_fill(self._exact, 1.0).sqrt().masked_fill(self._exact, 0.0)
            draws = m[:, None, :] + sd[:, None, :] * z
            return base, m, C, m, C, draws, logw.expand(self.n, -1)
        if self.region is not None:
            base = base - self.region.gate(mu, T)
            if self.grid is not None:
                draws, logw = self.region.restrict(*self.region.draw(m, C))
                return self._weighted(draws, logw + base[:, None], moments)
            logp, mean, post = self.region.moments(m, C)
            return base + logp, m, C, mean, post, None, None
        base = base - prior_gate(mu, T, self.bounds, self.grid, finite=self._finite)
        draws = weights = None
        if self.grid is not None:
            draws, logw = proposals(
                self.z, m, C, self.bounds, self.grid, self._correction, finite=self._finite
            )
            weights = torch.log_softmax(logw, dim=1)
            host = base + logavg(logw)
            if moments:
                p = weights.exp()[:, :, None]
                mean = m + ((draws - m[:, None, :]) * p).sum(1)
                diff = draws - mean[:, None, :]
                post = diff.mT @ (diff * p)
            else:
                mean = post = None
        elif self.bounds:
            logp, mean, post = truncated(m, C, self.bounds[0], finite=self._finite[0])
            host = base + logp
        else:
            host, mean, post = base, m, C
        return host, m, C, mean, post, draws, weights

    def _weighted(self, draws, logw, moments):
        weights = logw.log_softmax(1)
        mean = post = None
        if moments:
            p = weights.exp().unsqueeze(-1)
            mean = self.z + ((draws - self.z[:, None]) * p).sum(1)
            diff = draws - mean[:, None]
            post = diff.mT @ (diff * p)
        return logw.logsumexp(1), None, None, mean, post, draws, weights

    def support_diagnostics(self, mu, T):
        if self.region is None:
            return {}
        prior_ess = None
        if self.fixed_rule is not None:
            gate, ess = self.fixed_rule.mass(mu, T)
            prior_ess = float(ess.min())
        elif self.mixture:
            w, means, covs = self.mixture
            gates = torch.stack([self.region.gate(m, c) for m, c in zip(means, covs)])
            gate = torch.logsumexp(w.log()[:, None] + gates, 0)
        else:
            gate = self.region.gate(mu, T)
        return dict(min_log_allowed_mass=float(gate.min()),
                    min_population_effective_samples=prior_ess,
                    support_strata=len(self.region.cells))

    def host_loss(self, mu, T):
        if self.parts:
            return sum(part.host_loss(mu, T) for part in self.parts)
        if self.mixture and self.fixed_rule is None:
            weights, means, covs = self.component_prior()
            hosts = torch.stack([self.hosts(m, c)[0] for m, c in zip(means, covs)])
            return -torch.logsumexp(weights + hosts, 0).sum()
        return -self.hosts(mu, T)[0].sum()

    def component_prior(self):
        """After a physical cut, each component is weighted by its surviving mass."""
        w, means, covs = self.mixture
        weights = w.log()[:, None]
        if self.bounds:
            gates = torch.stack(
                [
                    self.region.gate(m, c) if self.region is not None else
                    prior_gate(m, c, self.bounds, self.grid, finite=self._finite)
                    for m, c in zip(means, covs)
                ]
            )
            weights = torch.log_softmax(weights + gates, dim=0)
        return weights, means, covs

    def _response(self, residual, variance, minus, plus):
        density = response_logpdf(
            residual,
            variance,
            minus,
            plus,
            split_rows=self._split_rows,
            allow_zero=self.options.fixed_scatter == 0,
        )
        if self.censored is None or not self._censored_rows.numel():
            return density
        rows = self._censored_rows
        signs = self.censored.index_select(0, rows).reshape(-1, *([1] * (residual.ndim - 1)))
        sd = (variance.index_select(0, rows) + minus.index_select(0, rows).square()).sqrt()
        z = signs * residual.index_select(0, rows) / sd
        return density.index_copy(0, rows, torch.special.log_ndtr(z))

    def evaluate(self, coeff, s, mu=None, T=None, *, report=False):
        """Return per-row joint and conditional log densities, then optional forecasts."""
        if self.parts:
            results = [part.evaluate(coeff, s, mu, T, report=report) for part in self.parts]
            joint, cond = (
                torch.cat([res[j] for res in results]).index_select(0, self._order) for j in (0, 1)
            )
            if not report:
                return joint, cond
            combined = {
                key: pd.concat([res[2][key] for res in results]).iloc[self.order]
                for key in ("predictions", "latent_means", "latent_sd")
            }
            combined["min_effective_samples"] = results[1][2]["min_effective_samples"]
            return joint, cond, combined
        mixture = self.mixture is not None and self.fixed_rule is None
        if not mixture and self.options.robust is None:
            return self._component(coeff, s, mu, T, report=report)[:-1]
        if mixture:
            logw, means, covs = self.component_prior()
        else:
            logw, means, covs = self.y.new_zeros((1, 1)), [mu], [T]
        scales = [(0.0, s)]
        if self.options.robust is not None:
            prob, ratio = self.options.robust
            scales = [(math.log1p(-prob), s), (math.log(prob), s * ratio)]
        results, weights = [], []
        # Robust widths share the same predictor integral. The expansion
        # point and its gradient also do not depend on the mixture component.
        tangent = None
        if self.d and (self.affine or self.options.integration == "tangent") and not (
            self.region is not None and self.grid is not None
        ):
            tangent = self.tangent(coeff)
        for w, m, c in zip(logw, means, covs):
            hosts = self.hosts(m, c, moments=report) if self.d else None
            for extra, width in scales:
                results.append(
                    self._component(
                        coeff, width, m, c, report=report, hosts=hosts, tangent=tangent
                    )
                )
                weights.append(w + extra)
        host = torch.stack([r[-1] for r in results]) + torch.stack(weights)
        joint = torch.logsumexp(torch.stack([r[0] for r in results]) + torch.stack(weights), 0)
        cond = joint - torch.logsumexp(host, 0)
        if not report:
            return joint, cond
        combined = combine_reports(results, torch.softmax(host, 0), cond)
        # Flag a possible singularity or unresolved peak in any component.
        # This conservative check can include components with small mass.
        forecasts = [r[2]["predictions"] for r in results]
        combined["predictions"]["response_ess"] = np.minimum.reduce(
            [p.response_ess.to_numpy() for p in forecasts]
        )
        combined["predictions"]["moment_risk"] = np.maximum.reduce(
            [p.moment_risk.to_numpy() for p in forecasts]
        )
        for field in ("grid_tail_risk", "adaptive_nodes", "adaptive_log_error", "adaptive_limit"):
            if field in forecasts[0]:
                combined["predictions"][field] = np.maximum.reduce(
                    [p[field].to_numpy() for p in forecasts]
                )
        return joint, cond, combined

    def _adaptive_likelihood(self, coeff, s2, m, C):
        """Integrate the response conditional on the Gaussian predictor reading."""
        sd = C[:, 0].masked_fill(self._exact, 1.).sqrt().masked_fill(self._exact, 0.)
        variance = s2 - self.removed[:, None]
        sigma = (variance[:, 0] + torch.minimum(self.ym, self.yp).square()).sqrt()

        def evaluate(z):
            x = m[:, None, :] + sd[:, None, :] * z[..., None]
            offset = x - self.z[:, None, :]
            err = self._at(x, coeff) - (self.beta[:, None, :] * offset).sum(2) - self.y[:, None]
            return err, self._response(
                err, variance.expand_as(err),
                self.ym[:, None].expand_as(err), self.yp[:, None].expand_as(err),
            )

        masses, pinned, info = self.adaptive.integrate(evaluate, sigma, self._exact[:, 0])
        cond = torch.where(self._exact[:, 0], pinned, torch.logsumexp(masses, dim=1))
        return cond, masses, info

    def _component(self, coeff, s, mu, T, *, report, hosts=None, tangent=None):
        s2 = s.square()
        if not self.d:
            pred = self.formula(self.x, coeff)
            cond = (
                self._response(pred - self.y, s2.expand_as(pred), self.ym, self.yp)
                if self.data.has_response
                else torch.zeros_like(pred)
            )
            if not report:
                return cond, cond, torch.zeros_like(cond)
            return (
                cond,
                cond,
                self._report(pred, pred, s2.expand_as(pred), self.x, None, None, cond),
                torch.zeros_like(cond),
            )

        if hosts is None:
            hosts = self.hosts(mu, T, moments=report)
        host, m, C, mean, post, draws, weights = hosts
        direct = draws is not None and self.options.integration != "tangent" and (
            not self.affine or self.region is not None
        )
        if not direct:
            f, g = self.tangent(coeff) if tangent is None else tangent
            slope = g - self.beta
        if draws is None:
            # Response mean conditional on x, before the optional physical cut.
            u = f + (slope * (m - self.z)).sum(1)
            v = (C @ slope.unsqueeze(-1)).squeeze(-1)
            projected = (slope * v).sum(1)
            if not self.data.has_response:
                cond = torch.zeros_like(u)
            elif self.bounds:
                h, lo, hi = self.bounds[0]
                V = s2 + self.ym.square() - self.removed + projected
                residual = self.y - u
                c = v @ h
                w = (C @ h) @ h
                def log_gate(mean, variance):
                    if self.region is not None:
                        return self.region.probabilities(mean, variance).logsumexp(0)
                    return interval(mean, variance, lo, hi, finite=self._finite[0])[0]

                gate = log_gate(m @ h, w)
                updated = log_gate(m @ h + c * residual / V, w - c.square() / V)
                cond = normal_logpdf(residual, V) + updated - gate
            else:
                cond = self._response(u - self.y, s2 + projected - self.removed, self.ym, self.yp)
        elif self.adaptive is not None and self.data.has_response:
            cond, masses, info = self._adaptive_likelihood(coeff, s2, m, C)
            if report:
                # Forecasts condition on x alone. The mesh selected using y
                # belongs exclusively to scoring and response diagnostics.
                signal = self._at(draws, coeff)
                offset = draws - self.z[:, None, :]
                measured = signal - (self.beta[:, None, :] * offset).sum(2)
        else:
            offset = draws - self.z[:, None, :]
            signal = (
                self._at(draws, coeff) if direct else f[:, None] + (g[:, None, :] * offset).sum(2)
            )
            measured = signal - (self.beta[:, None, :] * offset).sum(2)
            if self.data.has_response:
                err = measured - self.y[:, None]
                parts = self._response(
                    err,
                    (s2 - self.removed[:, None]).expand_as(err),
                    self.ym[:, None].expand_as(err),
                    self.yp[:, None].expand_as(err),
                )
                masses = parts + weights
                cond = torch.logsumexp(masses, dim=1)
            else:
                cond = torch.zeros_like(self.y)

        joint = host + cond
        if not report:
            return joint, cond, host
        if draws is None:
            true = f + (g * (mean - self.z)).sum(1)
            predicted = f + (slope * (mean - self.z)).sum(1)
            spread = ((post @ slope.unsqueeze(-1)).squeeze(-1) * slope).sum(1)
        else:
            p = weights.exp()
            true = (p * signal).sum(1)
            predicted = (p * measured).sum(1)
            spread = (p * (measured - predicted[:, None]).square()).sum(1)
        latent = self.x.clone()
        latent[:, self._columns] = torch.where(
            self._exact, self._active_x, self.center + self.scale * mean
        )
        var = s2 - self.removed + spread
        result = self._report(true, predicted, var, latent, post, weights, cond)
        predictions = result["predictions"]
        if draws is not None and self.data.has_response:
            # Normalize conditional *response* contributions. These weights
            # must never be used for forecasts, which condition on x alone.
            prob = torch.softmax(masses.detach(), dim=1)
            count = prob.square().sum(1).reciprocal()
            count = count.masked_fill(self._exact.all(1), 0.0)
            predictions["response_ess"] = count.cpu().numpy()
            if self.adaptive is not None:
                for name, values in info.items():
                    predictions[name] = values.double().cpu().numpy()
            if self.gaussian_grid:
                # Bound the omitted tails by their Gaussian probability
                # times a bound on the response density (or event probability).
                # This cannot detect unresolved peaks *inside* the grid.
                variance = s2.detach() + torch.minimum(self.ym, self.yp).square() - self.removed
                peak = -0.5 * (LOG2PI + variance.log())
                peak = peak + (self.ym != self.yp).double() * math.log(2)
                if self.censored is not None:
                    peak = peak.masked_fill(self.censored != 0, 0.0)
                tail = math.log(math.erfc(NORMAL_LIMIT / math.sqrt(2)))
                uncertain = (peak + tail - cond.detach()) > math.log(1e-6)
                flag = uncertain & ~self._exact.all(1)
                predictions["grid_tail_risk"] = flag.double().cpu().numpy()
        if not self.affine:
            risk = self._pole_risk()
            if direct and weights.shape[1] >= 32:
                # Indicate when one node contributes more than half the
                # variance. Ignore round-off on nearly constant signals.
                contribution = p.detach() * (measured.detach() - predicted.detach()[:, None]).square()
                scale = torch.maximum(predicted.detach().abs(), measured.detach().abs().amax(1))
                tol = (64 * torch.finfo(DTYPE).eps * scale).square()
                risk |= (spread.detach() > tol) & (contribution.amax(1) > 0.5 * spread.detach())
            predictions["moment_risk"] = risk.double().cpu().numpy()
        if not direct and not self.affine:
            # Local check only. A finite probe set cannot exclude poles.
            w, V = torch.linalg.eigh(post.detach())
            step = V.mT * w.clamp_min(0).sqrt().unsqueeze(-1)
            probes = mean[:, None, :] + torch.cat([torch.zeros_like(step[:, :1]), step, -step], 1)
            approx = f[:, None] + ((probes - self.z[:, None, :]) * g[:, None, :]).sum(2)
            discrepancy = (self._at(probes, coeff) - approx).abs().amax(1)
            sd = result["predictions"].measured_sd.to_numpy()
            result["predictions"]["tangent_error"] = np.divide(
                discrepancy.detach().cpu().numpy(), sd, where=sd > 0, out=np.zeros_like(sd)
            )
        if self._divergent_reciprocal():
            # The conditional density is positive arbitrarily close to zero.
            # Finite midpoint estimates cannot define these moments. Keep
            # the response likelihood and exact-predictor rows available.
            noisy = (~self._exact[:, 0]).cpu().numpy()
            predictions.loc[noisy, ["true_mean", "measured_mean", "measured_sd"]] = np.nan
        return joint, cond, result, host

    def _divergent_reciprocal(self):
        """Only certify a simple pole with known support, never infer cancellation."""
        node = self.formula.tree
        if (self.d != 1 or len(self.formula.variables) != 1 or self.region is not None
                or not isinstance(node, ast.BinOp)):
            return False
        if isinstance(node.op, ast.Div):
            if not isinstance(node.left, ast.Constant) or not node.left.value:
                return False
            base = node.right
        elif isinstance(node.op, ast.Pow):
            power = node.right
            if not (isinstance(power, ast.UnaryOp) and isinstance(power.op, ast.USub)
                    and isinstance(power.operand, ast.Constant) and power.operand.value == 1):
                return False
            base = node.left
        else:
            return False
        return (isinstance(base, ast.Name) and base.id == self.formula.variables[0]
                and all(b.lower <= 0 <= b.upper for b in as_bounds(self.options.constraints)))

    def _pole_risk(self):
        """Screen possible poles without evaluating the equation at a cut."""
        risk = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        if self.formula.tree is None:
            return risk
        active = {self.formula.variables[j]: i for i, j in enumerate(self.cols)}
        for node in ast.walk(self.formula.tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                scope = node.right
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and node.right.value >= 0:
                    continue
                scope = node.left
            elif isinstance(node, ast.Call) and node.func.id == "tan":
                scope = node
            else:
                continue
            # For a simple reciprocal, a bound strictly away from zero
            # or an open hole containing zero rules out this pole. A bound
            # at zero does not. Compound denominators are screened conservatively.
            if isinstance(scope, ast.Name):
                name = scope.id
                if any(lo < 0 < hi for lo, hi in (self.options.exclude or {}).get(name, ())):
                    continue
                if any(set(b.weights) == {name} and (b.lower > 0 or b.upper < 0)
                       for b in as_bounds(self.options.constraints)):
                    continue
            for item in ast.walk(scope):
                if isinstance(item, ast.Name) and item.id in active:
                    risk |= ~self._exact[:, active[item.id]]
        return risk

    @cached_property
    def adaptive_eligible(self):
        return (
            self.d == 1 and not self.options.constraints and not self.options.exclude
            and self.options.domain is None
            and torch.equal(self.data.minus[:, self.cols[0]], self.data.plus[:, self.cols[0]])
        )

    def population_diagnostics(self, warnings):
        """Screen measured training columns. This cannot identify the latent distribution."""
        kind = "mixture" if self.mixture is not None else self.options.population
        skewness = {}
        flagged = []
        threshold = max(0.75, 3 * math.sqrt(6 / self.n)) if self.n >= 20 else None
        if self.data.active:
            # Use only noisy measurements, including any exact cells within their columns.
            readings = self.x[:, list(self.data.active)]
            centered = readings - readings.mean(0)
            scale = centered.square().mean(0).sqrt()
            skews = (centered / scale.clamp_min(torch.finfo(scale.dtype).tiny)).pow(3).mean(0)
            for j, skew, width in zip(self.data.active, skews.tolist(), scale.tolist()):
                name = self.formula.variables[j]
                skewness[name] = skew if width > 0 and math.isfinite(skew) else None
                if (threshold is not None and skewness[name] is not None and abs(skew) >= threshold
                        and self.mixture is None and not self.bounds and self.region is None):
                    flagged.append(name)
        if flagged:
            warnings.append(
                f"Skewed noisy measurements ({', '.join(flagged)}). A single Gaussian predictor "
                "population can induce apparent curvature. Check measurement errors and compare "
                "a scientifically calibrated GaussianMixture with sensitivity() before interpreting slopes or curvature"
            )
        return dict(
            population=kind if self.d else "none",
            predictor_skewness=skewness,
            skewness_threshold=threshold,
            skewed_predictors=tuple(flagged),
        )

    def integration_diagnostics(self, predictions, warnings):
        """Summarize row checks for a fit or a fixed-parameter comparison."""
        ess = predictions.response_ess.to_numpy()
        contributing = ess[ess > 0]
        low = int((contributing < 4).sum())
        risk = int(predictions.moment_risk.sum())
        tail = int(predictions.grid_tail_risk.sum()) if "grid_tail_risk" in predictions else 0
        checks = dict(
            min_response_effective_samples=float(contributing.min()) if contributing.size else None,
            low_response_rows=low,
            moment_risk_rows=risk,
            grid_tail_risk_rows=tail,
        )
        if "adaptive_limit" in predictions:
            limited = int(predictions.adaptive_limit.sum())
            checks.update(
                max_adaptive_log_error=float(predictions.adaptive_log_error.max()),
                max_adaptive_nodes=int(predictions.adaptive_nodes.max()),
                adaptive_limit_rows=limited,
            )
            if warnings is not None and limited:
                warnings.append(
                    f"Adaptive refinement limit reached on {limited} row(s). Increase samples "
                    "and verify row log scores before interpreting the fit"
                )
        if warnings is None:
            return checks
        recommendation = None
        if self.d and not self.affine:
            # Match the same admissibility rules used to construct the engine.
            recommendation = "adaptive" if self.adaptive_eligible else "quadrature"
        if not self.affine and self.options.integration == "tangent" and self.d:
            method = "tangent+quadrature" if self.grid is not None else "tangent"
            err = predictions.tangent_error.max(skipna=False)
            detail = ("Local error exceeds 0.25 response SD or is unavailable"
                      if not math.isfinite(err) or err > 0.25 else "Small local errors can accumulate")
            warnings.append(
                f"Nonlinear tangent approximation. {detail}. Use check_integration(integration='auto') "
                f"and refit with integration='{recommendation}' before interpreting curvature or rankings"
            )
        elif self.grid is None:
            method = "analytic"
        elif self.parts:
            method = "analytic+quadrature"
        else:
            method = self.options.integration if not self.affine else "quadrature"
        if low:
            warnings.append(
                f"Low response effective sample count on {low} row(s). Check row log scores "
                "with denser integration before comparing or interpreting fits"
            )
        if predictions.measured_sd.isna().any():
            warnings.append(
                "Predictive moments do not exist for this reciprocal at uncertain inputs "
                "whose support reaches zero. Use predictive quantiles and check physical bounds"
            )
        elif risk:
            warnings.append(
                f"Possible pole or unstable predictive moments on {risk} row(s). "
                "Verify the equation domain and compare predictive quantiles before using means or SDs"
            )
        if tail:
            warnings.append(
                f"Normal grid tail bound is large on {tail} row(s). Verify these scores "
                "with a wider independent integration rule"
            )
        return dict(integration_method=method, recommended_integration=recommendation, **checks)

    def _report(self, true, predicted, var, latent, C, weights, cond):
        shift = math.sqrt(2 / math.pi) * (self.ym - self.yp)
        noise = self.ym.square() - self.ym * self.yp + self.yp.square() - shift.square()

        names = self.formula.variables
        ix = self.data.frame.index
        sd = torch.zeros_like(latent)
        if C is not None:
            sd[:, self._columns] = self.scale * C.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
        # Pack row summaries into a single host transfer after likelihood evaluation.
        summary = torch.stack((true, predicted + shift, (var + noise).sqrt(), -cond, self.y), 1)
        values = torch.cat((summary, latent, sd), 1).detach().cpu().numpy()
        forecasts = pd.DataFrame(
            values[:, :5],
            columns=["true_mean", "measured_mean", "measured_sd", "nll", "observed"],
            index=ix,
        )
        forecasts["tangent_error"] = 0.0
        forecasts["response_ess"] = 0.0
        forecasts["moment_risk"] = 0.0
        if not np.isfinite(forecasts.to_numpy()).all() or (
            self.data.has_response and (forecasts.measured_sd <= 0).any()
        ):
            raise FloatingPointError("Invalid prediction. Check the domain of the equation")
        if self.data.censoring is not None:
            forecasts["censoring"] = self.data.censoring
        return dict(
            predictions=forecasts,
            latent_means=pd.DataFrame(values[:, 5 : 5 + len(names)], columns=names, index=ix),
            latent_sd=pd.DataFrame(values[:, 5 + len(names) :], columns=names, index=ix),
            min_effective_samples=(
                None
                if weights is None
                else float((weights.detach().exp().square().sum(1).reciprocal()).min())
            ),
        )
