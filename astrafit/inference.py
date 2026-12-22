"""MAP and ML in the same coordinates, with normalized Laplace evidence."""

from dataclasses import dataclass, field
from typing import Callable
import math

import numpy as np
from scipy.optimize import minimize, least_squares
from scipy.special import betaln, log_ndtr
import torch

from .data import tensor
from .engine import InvalidTangent
from .population import GaussianMixture
from .integration import LOG2PI, normal_logpdf

HESSIAN_TOL = 1.0e-10
SCATTER = "intrinsic_scatter"


class ScatterInterpolationError(ValueError):
    """A free-scatter fit was declined because exact rows can be interpolated."""


def coefficient_jacobian(problem, x, coefficients):
    """Limit vectorized reverse-mode workspaces to at most 256 rows per block."""
    return torch.cat(
        [
            torch.autograd.functional.jacobian(
                lambda c: problem.m.formula(block, problem.coeff(c)), coefficients, vectorize=True
            )
            for block in x.split(256)
        ]
    )


@dataclass(frozen=True)
class Prior:
    """A normalized log density of one physical coefficient (a scalar torch function)."""

    logpdf: Callable


@dataclass
class Options:
    initial: dict = field(default_factory=dict)
    fixed: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)
    priors: dict = field(default_factory=dict)
    reference: dict = field(default_factory=dict)
    constraints: tuple = ()
    eta: float = 2.0
    scatter_median: float = 0.4
    scatter_log_sd: float = 1.0
    scatter_prior: Prior | str | None = None
    fixed_scatter: float | None = None
    population: str | GaussianMixture = "full"
    robust: tuple | None = None
    estimator: str = "map"
    integration: str = "tangent"
    samples: int = 512
    seed: int = 42
    max_iter: int = 600
    starts: int = 1
    prefit: bool = True
    statistics: bool = True

    def __post_init__(self):
        if not isinstance(self.starts, int) or self.starts < 1:
            raise ValueError("starts must be a positive integer")
        if self.fixed_scatter is not None:
            if not math.isfinite(self.fixed_scatter) or self.fixed_scatter < 0:
                raise ValueError("fixed_scatter must be finite and nonnegative")
            if self.scatter_prior is not None:
                raise ValueError("Cannot put a prior on fixed scatter")
        if self.scatter_prior is not None and not isinstance(self.scatter_prior, Prior):
            if not isinstance(self.scatter_prior, str) or self.scatter_prior not in (
                "lognormal",
                "half_cauchy",
            ):
                raise ValueError("scatter_prior must be 'lognormal', 'half_cauchy' or a Prior")
            if self.scatter_prior == "half_cauchy" and self.scatter_log_sd != 1.0:
                raise ValueError("scatter_log_sd only applies to the lognormal scatter prior")
        if any(not math.isfinite(v) for v in self.fixed.values()):
            raise ValueError("Fixed coefficients must be finite")
        if not isinstance(self.max_iter, int) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if self.estimator not in ("map", "ml"):
            raise ValueError("estimator must be 'map' or 'ml'")
        if isinstance(self.population, GaussianMixture):
            if self.reference:
                raise ValueError("Fixed GaussianMixture does not use reference priors")
        elif self.population not in ("full", "diagonal"):
            raise ValueError("population must be 'full', 'diagonal' or a GaussianMixture")
        if self.robust is not None:
            if (
                not isinstance(self.robust, (list, tuple))
                or len(self.robust) != 2
                or not np.isfinite(self.robust).all()
                or not 0 < self.robust[0] < 1
                or self.robust[1] <= 1
                or self.fixed_scatter == 0
            ):
                raise ValueError(
                    "robust requires (0 < probability < 1, ratio > 1) and positive scatter"
                )
        if not np.isfinite([self.eta, self.scatter_median, self.scatter_log_sd]).all() or (
            self.eta <= 1 or self.scatter_median <= 0 or self.scatter_log_sd <= 0
        ):
            raise ValueError("Use eta > 1, a positive scatter_median and a positive scatter_log_sd")


def regular_logdet(H):
    """Return log determinant after diagonal equilibration, rejecting saddles."""
    H = ((H + H.T) / 2).detach().numpy()
    diag = H.diagonal()
    if not np.isfinite(H).all() or np.any(diag <= 0):
        raise ValueError("nonpositive information")
    scaled = H / np.sqrt(np.outer(diag, diag))
    eig = np.linalg.eigvalsh(scaled)
    if eig[0] <= HESSIAN_TOL * eig[-1]:
        raise ValueError("singular posterior information")
    return float(np.log(eig).sum() + np.log(diag).sum())


def log_volume(d, eta):
    """Log integral of det(R)^(eta-1) over all d(d-1)/2 correlations."""
    return sum((d - j - 1) * betaln(0.5, eta + (d - j - 2) / 2) for j in range(d - 1))


def _normalizer(a, b):
    if a > 0:
        a, b = -b, -a
    return log_ndtr(b) + np.log(-np.expm1(log_ndtr(a) - log_ndtr(b)))


class Problem:
    """Optimize free coefficients, log scatter, predictor means, log widths and correlations."""

    def __init__(self, model, *, host=False):
        self.m = m = model
        self.o = o = m.options
        self.host = host
        self.free = tuple(s for s in m.formula.params if s not in o.fixed)
        names = set(self.free)
        bad = (set(o.initial) | set(o.priors) | set(o.bounds)) - names
        if bad or set(o.fixed) - set(m.formula.params) or SCATTER in m.formula.params:
            raise ValueError(
                f"Check coefficient options. Free parameters are {self.free}, {SCATTER} is reserved"
            )
        self.fit_scatter = not host and o.fixed_scatter is None
        self.k = k = 0 if host else len(self.free) + int(self.fit_scatter)
        self.d = d = m.d if isinstance(o.population, str) else 0
        self.nc = d * (d - 1) // 2 if o.population == "full" else 0
        self.size = k + 2 * d + self.nc
        self.ij = tuple(torch.tril_indices(d, d, -1))
        self.low = np.full(self.size, -np.inf)
        self.high = np.full(self.size, np.inf)
        self.penalties = []
        if k:
            for i, name in enumerate(self.free):
                lo, hi = o.bounds.get(name, (None, None))
                lo = -np.inf if lo is None else float(lo)
                hi = np.inf if hi is None else float(hi)
                if not lo < hi:
                    raise ValueError("Bounds must increase. Use fixed for a fixed parameter")
                self.low[i], self.high[i] = lo, hi
                prior = o.priors.get(name, (0.0, 10.0))
                if isinstance(prior, Prior):
                    self.penalties.append(prior)
                else:
                    center, sd = prior
                    if not np.isfinite([center, sd]).all() or sd <= 0:
                        raise ValueError(f"Invalid prior for {name}")
                    self.penalties.append(
                        (center, sd, _normalizer((lo - center) / sd, (hi - center) / sd))
                    )
        if self.fit_scatter:
            # Finite numerical range. A solution on a limit is flagged.
            self.low[k - 1] = math.log(o.scatter_median) - 25
            self.high[k - 1] = math.log(o.scatter_median) + 25
        self.low[k + d : k + 2 * d] = -16
        self.high[k + d : k + 2 * d] = 16

    def coeff(self, z):
        values = {**self.o.fixed, **dict(zip(self.free, z))}
        return [values[k] for k in self.m.formula.params]

    def interpolates_exact_rows(self, start, exact):
        """Screen for a feasible zero residual on fully exact detections.

        Positive-width rows can move the optimizer to a local mode far from
        zero even if exact rows make the likelihood diverge as scatter falls.
        This is a sufficient reason for caution, not a global propriety test.
        """
        m = self.m
        p = len(self.free)
        rows = exact & (m.data.minus[:, :-1] == 0).all(dim=1)
        # An uncertain predictor can have no effect, e.g. x*z at x=0
        # with noisy z. Use the same linear map as the likelihood.
        def deterministic(c):
            _, slopes = m.tangent(self.coeff(c))
            return ((m.xm == 0) | (slopes == 0)).all(dim=1)

        check_slopes = m.d and (m.affine or self.o.integration == "tangent")
        if check_slopes:
            rows |= exact & deterministic(start[:p])
        if not rows.any():
            return False
        x, y = m.anchor[rows], m.y[rows]
        scale = float(y.abs().max()) or 1.0

        def residual(c):
            return ((m.formula(x, self.coeff(tensor(c))) - y) / scale).detach().numpy()

        initial = start[:p].numpy()
        if np.max(np.abs(residual(initial))) <= 1e-12:
            return True
        if not p:
            return False
        try:
            result = least_squares(
                residual, initial, bounds=(self.low[:p], self.high[:p]),
                method="dogbox", x_scale="jac", max_nfev=300, gtol=1e-13,
            )
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError):
            return False
        if np.max(np.abs(result.fun)) > 1e-12:
            return False
        return not check_slopes or bool(deterministic(tensor(result.x))[rows].all())

    def at_scatter_floor(self, solution):
        return self.fit_scatter and float(solution.z[self.k - 1]) <= self.low[self.k - 1] + 1e-6

    def decode(self, z):
        k, d, m = self.k, self.d, self.m
        coeff = [] if self.host else self.coeff(z)
        s = None
        if not self.host:
            s = z[k - 1].exp() if self.fit_scatter else z.new_tensor(self.o.fixed_scatter)
        if not d:
            return (coeff, s, None, None), z.new_zeros(())
        mu = z[k : k + d]
        widths = z[k + d : k + 2 * d].exp()
        root = m.eye.clone()
        if self.nc:
            root[self.ij] = z[k + 2 * d :]
            root = root / torch.linalg.vector_norm(root, dim=1, keepdim=True)
        chol = widths[:, None] * root
        T = chol @ chol.T + 1e-9 * m.eye
        return (coeff, s, mu, T), 2 * root.diag().log().sum()

    def prior_cost(self, z, ld):
        k, d, m, o = self.k, self.d, self.m, self.o
        cost = z.new_zeros(())
        if k:
            for value, prior in zip(z, self.penalties):
                if isinstance(prior, Prior):
                    cost = cost - prior.logpdf(value)
                else:
                    center, sd, normalizer = prior
                    cost = cost - normal_logpdf(value - center, tensor(sd**2)) + normalizer
        if self.fit_scatter:
            log_s = z[k - 1]
            if o.scatter_prior == "half_cauchy":
                # Physical density 2 / [pi A (1 + (s/A)^2)], A = prior median.
                # In u=log(s) the Jacobian gives 1 / [pi cosh(u - log A)].
                t = log_s - math.log(o.scatter_median)
                cost = cost + math.log(math.pi / 2) + torch.logaddexp(t, -t)
            elif o.scatter_prior is None or o.scatter_prior == "lognormal":
                cost = cost - normal_logpdf(
                    log_s - math.log(o.scatter_median), tensor(o.scatter_log_sd**2)
                )
            else:
                cost = cost - o.scatter_prior.logpdf(log_s.exp()) - log_s
        if d:
            cost = cost - normal_logpdf(z[k : k + d] - m.location, (2 * m.ratio).square()).sum()
            cost = cost - normal_logpdf(z[k + d : k + 2 * d] - m.ratio.log(), tensor(1.0)).sum()
            if self.nc:
                cost = cost + log_volume(d, o.eta) - (o.eta - 1) * ld
        return cost

    def objective(self, z, regularize):
        args, ld = self.decode(z)
        loss = self.m.host_loss(*args[2:]) if self.host else -self.m.evaluate(*args)[0].sum()
        return loss + self.prior_cost(z, ld) if regularize else loss

    def start(self):
        k, d, m = self.k, self.d, self.m
        z = np.zeros(self.size)
        if d and self.nc:
            corr = m.z.T @ m.z / m.n
            L = torch.linalg.cholesky(corr + 0.10 * m.eye)
            z[k + 2 * d :] = (L / L.diag()[:, None])[self.ij].numpy()
        if not self.host:
            p = len(self.free)
            for i, name in enumerate(self.free):
                lo, hi = self.low[i], self.high[i]
                default = 1.0
                if not lo < default < hi:
                    default = (
                        (lo + hi) / 2
                        if math.isfinite(lo) and math.isfinite(hi)
                        else (lo + 1 if np.isfinite(lo) else hi - 1)
                    )
                v = self.o.initial.get(name, default)
                if not lo <= v <= hi or not math.isfinite(v):
                    raise ValueError(f"Invalid starting value for {name}")
                z[i] = v

            def residual(x):
                return (m.formula(m.anchor, self.coeff(tensor(x))) - m.y).detach().numpy()

            if self.o.prefit and self.free:
                try:
                    fit = least_squares(
                        residual,
                        z[:p],
                        bounds=(self.low[:p], self.high[:p]),
                        max_nfev=300,
                        x_scale="jac",
                    )
                    if fit.success:
                        z[:p] = fit.x
                except (ArithmeticError, RuntimeError, ValueError):
                    pass
            r = residual(z[:p])
            if not np.isfinite(r).all():
                raise ValueError(
                    "Nonfinite initial prediction. Check the function domain or initial values"
                )
            if self.fit_scatter:
                z[k - 1] = np.log(max(self.o.scatter_median * 0.1, float(np.mean(r * r)) ** 0.5))
        return tensor(z)

    def solve(self, start, *, regularize, curvature=True):
        if not self.size:
            args, _ = self.decode(start)
            nll = float(self.objective(start, False).detach())
            if not math.isfinite(nll):
                raise ValueError("Fixed model has nonfinite likelihood")
            return Solution(
                start,
                args,
                nll,
                True,
                0.0,
                "No free parameters",
                0,
                False,
                -nll if regularize else math.nan,
                0.0,
                np.empty((0, 0)),
                np.empty((0, 0)),
            )
        scale = torch.ones_like(start)
        if not self.host and self.free:
            p = len(self.free)
            jac = coefficient_jacobian(self, self.m.anchor, start[:p])
            y_scale = max(float(self.m.y.std()), float(self.m.ym.median())) or 1.0
            scale[:p] = (jac.square().mean(0).sqrt() / y_scale).clamp(1e-6, 1e10).reciprocal()
            if not torch.isfinite(scale).all():
                raise ValueError("Nonfinite initial derivative. Check equation domain")

        def fun(x):
            step = tensor(x).requires_grad_(True)
            try:
                loss = self.objective(start + scale * step, regularize)
            except InvalidTangent:
                if not np.any(x):
                    raise
                return 1e100, np.zeros_like(x)
            grad = torch.autograd.grad(loss, step)[0]
            if not torch.isfinite(loss) or not torch.isfinite(grad).all():
                return 1e100, np.zeros_like(x)
            return loss.item(), grad.detach().numpy()

        limits = list(
            zip(
                (self.low - start.numpy()) / scale.numpy(),
                (self.high - start.numpy()) / scale.numpy(),
            )
        )
        opt = minimize(
            fun,
            np.zeros(len(start)),
            jac=True,
            bounds=limits,
            method="L-BFGS-B",
            options=dict(gtol=1.0e-7, ftol=1.0e-12, maxcor=35, maxiter=self.o.max_iter, maxls=40),
        )
        z = start + scale * tensor(opt.x)
        args, ld = self.decode(z)
        nll = float(self.objective(z, False).detach())
        if not np.isfinite(nll) or opt.fun >= 1e95:
            raise ValueError("No finite solution. Check initial parameters and the domain")
        low = z.numpy() <= self.low + 1e-8
        high = z.numpy() >= self.high - 1e-8
        gradient = opt.jac.copy()
        gradient[low & (gradient > 0) | high & (gradient < 0)] = 0
        g = float(np.max(np.abs(gradient)))
        ok = bool(opt.success and g < 0.01)
        state = Solution(
            z, args, nll, ok, g, str(opt.message), int(opt.nit), bool((low | high).any())
        )
        if self.fit_scatter and not regularize:
            typical = float(torch.median(self.m.ym))
            if float(args[1]) < 1e-3 * typical:
                state.boundary = True
                state.message += " | scatter effectively zero relative to measurement noise"
        if not ok or not curvature or state.boundary:
            return state
        try:
            H = torch.autograd.functional.hessian(
                lambda t: self.objective(t, regularize), z, vectorize=True
            )
            state.hessian = H.numpy()
            state.logdet = regular_logdet(H)
            if self.k:
                units = np.ones(self.k)
                if self.fit_scatter:
                    units[-1] = float(args[1])
                state.covariance = np.linalg.inv(H.numpy())[: self.k, : self.k] * np.outer(
                    units, units
                )
            if regularize:
                log_jac = (self.d + 1) * float(ld) / 2 if self.nc else 0.0
                state.logZ = -float(opt.fun) + log_jac + 0.5 * (self.size * LOG2PI - state.logdet)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            state.message += f" | curvature: {exc}"
        return state


@dataclass
class Solution:
    z: torch.Tensor
    args: tuple
    nll: float
    success: bool
    gradient: float
    message: str
    iterations: int
    boundary: bool
    logZ: float = math.nan
    logdet: float = math.nan
    hessian: np.ndarray | None = None
    covariance: np.ndarray | None = None
