"""Latent multivariate normal regression in training-standardized coordinates."""

import math
from functools import cached_property
import numpy as np
import pandas as pd
import torch

from .data import tensor, limits, DTYPE
from .population import GaussianMixture, combine_reports
from .integration import (
    LOG2PI,
    interval,
    logavg,
    nodes,
    normal_logpdf,
    prior_gate,
    proposals,
    response_logpdf,
    truncated,
)


class InvalidTangent(ValueError):
    """A trial parameter left the differentiable region of an equation."""


class Regression:
    def __init__(self, formula, data, options, training=None):
        self.formula, self.data, self.options = formula, data, options
        self.x, self.y = data.values[:, :-1], data.values[:, -1]
        self.ym, self.yp = data.minus[:, -1], data.plus[:, -1]
        self.n = len(self.y)
        if data.has_response and options.fixed_scatter == 0 and (self.ym == 0).any():
            raise ValueError("fixed_scatter=0 requires positive response errors on every row")
        self.cols = list(data.active)
        self.d = d = len(self.cols)
        self.censored = None
        if data.censoring is not None:
            self.censored = torch.tensor(
                np.select([data.censoring == "upper", data.censoring == "lower"], [-1.0, 1.0], 0.0)
            )
        fixed_population = isinstance(options.population, GaussianMixture)
        self.mixture = None
        if fixed_population:
            w, means, covs = options.population.components(
                [formula.variables[j] for j in self.cols]
            )
        self.parts = []
        self.affine = formula.affine(self.cols)
        if options.integration not in ("tangent", "quadrature"):
            raise ValueError("integration must be 'tangent' or 'quadrature'")
        if not d:
            self.bounds = limits(data, options.constraints, None, None)
            self.grid = None
            return
        x = self.x[:, self.cols]
        self.eye = torch.eye(d, dtype=DTYPE)
        if training is None:
            self.center, self.scale = x.mean(0), x.std(0)
            if fixed_population:
                self.scale = torch.where(self.scale > 0, self.scale, covs[0].diag().sqrt())
            refs = []
            for i, j in enumerate(self.cols):
                name = formula.variables[j]
                ref = options.reference.get(name, (float(self.center[i]), float(self.scale[i])))
                if not np.isfinite(ref).all() or ref[1] <= 0:
                    raise ValueError(
                        f"Set reference={{'{name}': (center, positive_scale)}} for constant noisy data"
                    )
                if self.scale[i] == 0:
                    self.scale[i] = ref[1]
                refs.append(ref)
            self.location = (tensor(refs)[:, 0] - self.center) / self.scale
            self.ratio = tensor(refs)[:, 1] / self.scale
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
        self.xm = data.minus[:, self.cols] / self.scale
        self.xp = data.plus[:, self.cols] / self.scale
        self.S = data.covariance[:, self.cols, :][:, :, self.cols] / torch.outer(
            self.scale, self.scale
        )
        self.bounds = limits(data, options.constraints, self.center, self.scale)
        numerical = (self.xm != self.xp).any(1)
        if self.bounds:
            numerical |= self.ym != self.yp
            if self.censored is not None:
                numerical |= self.censored != 0
        if len(self.bounds) > 1 or (not self.affine and options.integration == "quadrature"):
            numerical[:] = True
        self.grid = nodes(d, options.samples, options.seed) if numerical.any() else None
        if numerical.any() and not numerical.all():
            # The two blocks use identical population coordinates and priors.
            # A split bar on one row must not change the accuracy for other rows.
            indices = [np.flatnonzero(mask.numpy()) for mask in (~numerical, numerical)]
            self.order = np.argsort(np.concatenate(indices))
            self.parts = [
                Regression(formula, data.subset(idx), options, training=self) for idx in indices
            ]
        # Gaussian measurement errors in x can be correlated with those in y.
        # Condition y noise on the x measurement residual before marginalization.
        cross = data.covariance[:, self.cols, -1] / self.scale
        safe = self.S + torch.diag_embed((self.xm == 0).double())
        self.beta = torch.linalg.solve(safe, cross.unsqueeze(-1)).squeeze(-1)
        self.removed = (self.beta * cross).sum(1)

    def _at(self, z, coeff):
        raw = self.x[:, None, :].expand(-1, z.shape[1], -1).clone()
        raw[:, :, self.cols] = torch.where(
            self.xm[:, None, :] == 0, self.x[:, None, self.cols], self.center + self.scale * z
        )
        return self.formula(raw, coeff)

    @cached_property
    def anchor(self):
        """Feasible expansion points under a reference N(0,I) in training units."""
        if not self.bounds:
            return self.x
        mean = self.hosts(torch.zeros_like(self.center), self.eye, moments=True)[3]
        x = self.x.clone()
        x[:, self.cols] = torch.where(
            self.xm == 0, self.x[:, self.cols], self.center + self.scale * mean
        )
        return x

    def tangent(self, coeff):
        x = self.anchor.detach().requires_grad_(True)
        f = self.formula(x, coeff)
        g = torch.autograd.grad(f.sum(), x, create_graph=True)[0][:, self.cols]
        if not torch.isfinite(g).all():
            raise InvalidTangent(
                "Nonfinite tangent derivative. Check the domain or use integration='quadrature'"
            )
        # Re-express the same line relative to measured x for noise conditioning.
        return f + (g * (self.x - x)[:, self.cols]).sum(1), g * self.scale

    def hosts(self, mu, T, *, moments=False):
        A = T + self.S
        L = torch.linalg.cholesky(A)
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
        base = base - prior_gate(mu, T, self.bounds, self.grid)
        draws = weights = None
        if self.grid is not None:
            draws, logw = proposals(self.z, m, C, self.bounds, self.grid, self.xm, self.xp)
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
            logp, mean, post = truncated(m, C, self.bounds[0])
            host = base + logp
        else:
            host, mean, post = base, m, C
        return host, m, C, mean, post, draws, weights

    def host_loss(self, mu, T):
        if self.parts:
            return sum(part.host_loss(mu, T) for part in self.parts)
        if self.mixture:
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
                [prior_gate(m, c, self.bounds, self.grid) for m, c in zip(means, covs)]
            )
            weights = torch.log_softmax(weights + gates, dim=0)
        return weights, means, covs

    def _response(self, residual, variance, minus, plus):
        density = response_logpdf(residual, variance, minus, plus)
        if self.censored is None:
            return density
        mask = self.censored != 0
        signs = self.censored[mask].reshape(-1, *([1] * (residual.ndim - 1)))
        z = signs * residual[mask] / (variance[mask] + minus[mask].square()).sqrt()
        out = density.clone()
        out[mask] = torch.special.log_ndtr(z)
        return out

    def evaluate(self, coeff, s, mu=None, T=None, *, report=False):
        """Return per-row joint and conditional log densities, then optional forecasts."""
        if self.parts:
            results = [part.evaluate(coeff, s, mu, T, report=report) for part in self.parts]
            joint, cond = (torch.cat([res[j] for res in results])[self.order] for j in (0, 1))
            if not report:
                return joint, cond
            combined = {
                key: pd.concat([res[2][key] for res in results]).iloc[self.order]
                for key in ("predictions", "latent_means", "latent_sd")
            }
            combined["min_effective_samples"] = results[1][2]["min_effective_samples"]
            return joint, cond, combined
        if not self.mixture and self.options.robust is None:
            return self._component(coeff, s, mu, T, report=report)[:-1]
        if self.mixture:
            logw, means, covs = self.component_prior()
        else:
            logw, means, covs = self.y.new_zeros((1, 1)), [mu], [T]
        scales = [(0.0, s)]
        if self.options.robust is not None:
            prob, ratio = self.options.robust
            scales = [(math.log1p(-prob), s), (math.log(prob), s * ratio)]
        results, weights = [], []
        for w, m, c in zip(logw, means, covs):
            for extra, width in scales:
                results.append(self._component(coeff, width, m, c, report=report))
                weights.append(w + extra)
        host = torch.stack([r[-1] for r in results]) + torch.stack(weights)
        joint = torch.logsumexp(torch.stack([r[0] for r in results]) + torch.stack(weights), 0)
        cond = joint - torch.logsumexp(host, 0)
        if not report:
            return joint, cond
        return joint, cond, combine_reports(results, torch.softmax(host, 0), cond)

    def _component(self, coeff, s, mu, T, *, report):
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

        host, m, C, mean, post, draws, weights = self.hosts(mu, T, moments=report)
        direct = draws is not None and self.options.integration == "quadrature" and not self.affine
        if not direct:
            f, g = self.tangent(coeff)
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
                gate = interval(m @ h, w, lo, hi)[0]
                updated = interval(m @ h + c * residual / V, w - c.square() / V, lo, hi)[0]
                cond = normal_logpdf(residual, V) + updated - gate
            else:
                cond = self._response(u - self.y, s2 + projected - self.removed, self.ym, self.yp)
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
                cond = torch.logsumexp(parts + weights, dim=1)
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
        latent[:, self.cols] = torch.where(
            self.xm == 0, self.x[:, self.cols], self.center + self.scale * mean
        )
        var = s2 - self.removed + spread
        result = self._report(true, predicted, var, latent, post, weights, cond)
        if not direct and not self.affine:
            # Local check only. A finite probe set cannot exclude poles.
            w, V = torch.linalg.eigh(post.detach())
            step = V.mT * w.clamp_min(0).sqrt().unsqueeze(-1)
            probes = mean[:, None, :] + torch.cat([torch.zeros_like(step[:, :1]), step, -step], 1)
            approx = f[:, None] + ((probes - self.z[:, None, :]) * g[:, None, :]).sum(2)
            discrepancy = (self._at(probes, coeff) - approx).abs().amax(1)
            sd = result["predictions"].measured_sd.to_numpy()
            result["predictions"]["tangent_error"] = np.divide(
                discrepancy.detach().numpy(), sd, where=sd > 0, out=np.zeros_like(sd)
            )
        return joint, cond, result, host

    def _report(self, true, predicted, var, latent, C, weights, cond):
        shift = math.sqrt(2 / math.pi) * (self.ym - self.yp)
        noise = self.ym.square() - self.ym * self.yp + self.yp.square() - shift.square()

        def array(t):
            return t.detach().numpy()

        names = self.formula.variables
        ix = self.data.frame.index
        forecasts = pd.DataFrame(
            dict(
                true_mean=array(true),
                measured_mean=array(predicted + shift),
                measured_sd=array((var + noise).sqrt()),
                nll=array(-cond),
                observed=array(self.y),
                tangent_error=0.0,
            ),
            index=ix,
        )
        if not np.isfinite(forecasts.to_numpy()).all() or (
            self.data.has_response and (forecasts.measured_sd <= 0).any()
        ):
            raise FloatingPointError("Invalid prediction. Check the domain of the equation")
        if self.data.censoring is not None:
            forecasts["censoring"] = self.data.censoring
        sd = torch.zeros_like(latent)
        if C is not None:
            sd[:, self.cols] = self.scale * C.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
        return dict(
            predictions=forecasts,
            latent_means=pd.DataFrame(array(latent), columns=names, index=ix),
            latent_sd=pd.DataFrame(array(sd), columns=names, index=ix),
            min_effective_samples=(
                None
                if weights is None
                else float((weights.detach().exp().square().sum(1).reciprocal()).min())
            ),
        )
