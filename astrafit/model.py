"""Public interface for single-equation fits and fixed-form cross validation."""

from dataclasses import dataclass, replace
import math
import sys
import warnings as _warnings
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar

from .calibration import scatter_prior_mass
from .data import Observations, as_bounds
from .engine import Regression
from .support import LowSupport, exclusions
from .inference import (
    Options, Prior, Problem, SCATTER, ScatterInterpolationError, coefficient_jacobian,
)
from ._summary import format_summary
from .symbolic import Formula, parameterize


class FitWarning(UserWarning):
    """Review model assumptions or missing candidates before interpreting a fit."""


def _warn_fit(message):
    # Point to the caller across af.fit, Model.fit, and batch wrappers.
    level = 2
    frame = sys._getframe(1)
    while frame and frame.f_globals.get("__package__") == __package__:
        level += 1
        frame = frame.f_back
    _warnings.warn(message, FitWarning, stacklevel=level)


def _alert(result):
    """Emit one short advisory per public fit, never per draw or internal CV refit."""
    d = result.diagnostics
    issues = []
    if d.get("map_ml_disagreement"):
        issues.append("MAP and ML disagree, check centering and priors")
    if d.get("skewed_predictors"):
        issues.append("skewed measurements, check the predictor population")
    if d.get("fixed_exponents"):
        issues.append("imported exponents held fixed, check whether they were estimated")
    if d["exact_covariates"] and d["population_columns"] and not result._engine.models_exact:
        issues.append("exact covariates outside the population, consider population='joint'"
                      + (" with integration='quadrature'" if result._engine.gaussian_grid else ""))
    if d["integration_method"].startswith("tangent"):
        issues.append(f"nonlinear tangent, compare integration='{d['recommended_integration']}'")
    if issues:
        _warn_fit(". ".join(issues) + ". See summary() for guidance.")


def _metrics(df):
    nll = float(df.nll.mean())
    if "censoring" in df:
        df = df[df.censoring == "detected"]
    if not len(df) or df.measured_sd.isna().any():
        return dict(rmse=math.nan, wrmse=math.nan, nll=nll, coverage=math.nan, bias=math.nan)
    e = (df.observed - df.measured_mean).to_numpy()
    sd = df.measured_sd.to_numpy()
    return dict(
        rmse=float(np.sqrt(np.mean(e**2))),
        wrmse=float(np.sqrt(np.average(e**2, weights=sd**-2))),
        nll=nll,
        coverage=float(np.mean(np.abs(e) <= sd)),
        bias=float(e.mean()),
    )


def _vector(values, names):
    if values is None:
        return {}
    if isinstance(values, dict):
        return dict(values)
    return dict(zip(names, values, strict=True))


def _attempt(problem, start, regularize, curvature=True):
    try:
        first = problem.solve(start, regularize=regularize, curvature=curvature)
    except (RuntimeError, ArithmeticError, ValueError):
        first = None
    if first is not None and first.success:
        return first
    retry = problem.start()
    if problem.fit_scatter:
        retry[problem.k - 1] = math.log(problem.o.scatter_median)
    if problem.nc:
        retry[-problem.nc :] = 0.0
    second = problem.solve(retry, regularize=regularize, curvature=curvature)
    if first is not None and not second.success and second.nll > first.nll:
        return first
    return second


def _multistart(problem, start, regularize, curvature, starts):
    """Optional reproducible dispersed starts in the same objective and measure."""
    if problem.o.starts == 1 or not problem.size:
        return _attempt(problem, start, regularize, curvature)
    rng = np.random.default_rng(problem.o.seed)
    candidates = []
    start_cpu = start.detach().cpu().numpy()
    scale = np.maximum(1.0, abs(start_cpu))
    for i in range(problem.o.starts):
        initial = start
        if i:
            z = start_cpu + 0.5 * rng.normal(size=problem.size) * scale
            # Nearby perturbations can all stay on the same side of a
            # coefficient sign ambiguity. Include a feasible reflection.
            if i == 1 and problem.k:
                for j in range(len(problem.free)):
                    flip = -start_cpu[j]
                    if flip and problem.low[j] <= flip <= problem.high[j]:
                        z[j] = flip
            initial = torch.as_tensor(np.clip(z, problem.low, problem.high), device=start.device)
        try:
            fit = problem.solve(initial, regularize=regularize, curvature=False)
            loss = float(problem.objective(fit.z, regularize).detach())
            if math.isfinite(loss):
                candidates.append((fit.success, loss, fit.z))
                if starts is not None and fit.success:
                    starts.append((i + 1, loss, fit.z))
        except (RuntimeError, ArithmeticError, ValueError):
            continue
    if not candidates:
        return _attempt(problem, start, regularize, curvature)
    best = min(candidates, key=lambda v: (not v[0], v[1]))
    fit = _attempt(problem, best[2], regularize, curvature)
    fit.message += f" | {sum(c[0] for c in candidates)}/{problem.o.starts} starts converged"
    return fit


def _solve(problem, start, regularize, curvature=True, *, starts=None):
    """Check direct and auxiliary ML solutions near the scatter boundary.

    The log-scatter gradient is the variance score times 2*s**2. A step
    straight to the numerical floor can therefore pass even a strict
    gradient test at a point with a strong ascent direction in variance.
    """
    fit = _multistart(problem, start, regularize, curvature, starts)
    if regularize or not problem.fit_scatter:
        return fit
    noise = torch.maximum(problem.m.ym, problem.m.yp).median()
    if not problem.at_scatter_floor(fit) and float(fit.args[1]) >= 0.01 * float(noise):
        return fit

    # Scan the actual ML objective at fixed nuisance estimates. This also
    # handles asymmetric, censored, correlated and latent-predictor models
    # without substituting a homoscedastic Gaussian approximation.
    j = problem.k - 1
    trial = fit.z.clone()

    def loss(log_s):
        trial[j] = log_s
        value = float(problem.objective(trial, False).detach())
        return value if math.isfinite(value) else math.inf

    grid = np.linspace(problem.low[j], problem.high[j], 33)
    values = [loss(u) for u in grid]
    best = int(np.argmin(values))
    tolerance = max(1e-7, 64 * math.ulp(fit.nll))
    if values[best] >= fit.nll - tolerance:
        # A numerical lower limit can itself cut off the optimum when the
        # response units are very small compared with scatter_median.
        if (problem.at_scatter_floor(fit)
                and loss(grid[0] - math.log(10)) < fit.nll - tolerance):
            fit.success = False
            fit.message += " | ML scatter floor truncates likelihood. Rescale scatter_median"
        elif not math.isfinite(values[best]):
            fit.success = False
            fit.message += " | ML scatter boundary could not be verified"
        else:
            fit.message += " | ML scatter boundary checked"
        return fit

    # Polish the best slice location, then reoptimize *all* parameters.
    # Retain a failed status if the joint solver loses a demonstrated gain.
    interval = (grid[max(0, best - 1)], grid[min(best + 1, len(grid) - 1)])
    refined = minimize_scalar(loss, bounds=interval, method="bounded", options={"xatol": 1e-9})
    value, trial[j] = min((values[best], grid[best]), (refined.fun, refined.x))
    try:
        retry = _attempt(problem, trial, False, curvature)
        if retry.success and retry.nll <= value + tolerance:
            retry.message += " | restarted after ML scatter boundary check"
            return retry
    except (RuntimeError, ArithmeticError, ValueError):
        pass
    fit.success = False
    fit.message += " | ML scatter boundary check found an unrecovered likelihood gain"
    return fit


def _mode_checks(problem, fit, regularize, starts, warnings):
    """Screen for separated solutions. A clean screen cannot prove uniqueness."""
    m = problem.m

    def loss(z):
        try:
            value = float(problem.objective(z, regularize).detach())
        except (ArithmeticError, RuntimeError, ValueError):
            return math.inf
        return value if math.isfinite(value) else math.inf

    solutions = []
    disagreement = None
    if starts:
        _, best, z = min(starts, key=lambda item: item[1])
        for number, score, point in starts:
            (coeff, scatter, _, _), _ = problem.decode(point)
            solutions.append(dict(
                start=number, objective=score, intrinsic_scatter=float(scatter),
                coefficients=dict(zip(m.formula.params, map(float, coeff))),
            ))
        # A difference in achieved objective or a barrier in optimizer
        # coordinates is a reason to inspect the separate fits.
        if len(starts) > 1:
            disagreement = any(
                score > best + 0.01 or (
                    not torch.allclose(point, z) and loss((point + z) / 2) > score + 1.
                )
                for _, score, point in starts
            )
            if disagreement:
                warnings.append(
                    "Independent starts disagree. Inspect start_solutions and compare predictions "
                    "before using local uncertainty or evidence"
                )
    aliases = []
    if problem.free and fit.success:
        # First check cheap predictions at the anchor. Confirm candidates
        # against the full target, including latent inputs and priors.
        reference = m.formula(m.anchor, fit.args[0])
        for i, name in enumerate(problem.free):
            value = -float(fit.z[i])
            if not value or not problem.low[i] <= value <= problem.high[i]:
                continue
            alternate = fit.z.clone()
            alternate[i] = value
            candidate = m.formula(m.anchor, problem.coeff(alternate))
            if not torch.allclose(reference, candidate, rtol=1e-9, atol=0.):
                continue
            score = loss(fit.z)
            if (abs(loss(alternate) - score) <= 1e-7
                    and loss((alternate + fit.z) / 2) > score + 1.):
                aliases.append(name)
        if aliases:
            warnings.append(
                f"Sign ambiguity for {', '.join(aliases)}. Opposite signs have equal objective "
                "and a worse midpoint. Compare both solutions and their predictions"
            )
    return dict(start_solutions=solutions, start_disagreement=disagreement, sign_aliases=aliases)


def _map_ml_checks(result, warnings):
    """Screen existing fits for sensitivity to priors or different local solutions."""
    if result.estimator != "map" or not result.converged or result.ml_coefficients is None:
        return dict(map_ml_disagreement=None, map_ml_shifts={}, ml_log_likelihood_gain=None)
    # Compare joint log likelihoods. The predictor-only optimum used in the
    # conditional information criteria is a different fitted population.
    gain = result.stats["ml_joint_log_likelihood"] - result.joint_log_likelihood
    shifts = {
        key: (result.coefficients[key] - result.ml_coefficients[key]) / se
        for key, se in result.parameter_errors.items() if math.isfinite(se) and se > 0
    }
    large = [key for key, shift in shifts.items() if abs(shift) >= 2]
    # The likelihood loss also works when a bound prevents computing SEs.
    # These thresholds are prompts for review, not a test of significance.
    disagreement = bool(large) or gain >= 5
    if gain < -max(1e-6, 64 * math.ulp(result.joint_log_likelihood)):
        disagreement = True
        warnings.append(
            "ML found a lower joint likelihood than MAP. Check optimizer starts and "
            "integration accuracy before interpreting AIC/BIC"
        )
    elif disagreement:
        detail = f" Shift of at least two local MAP SEs for {', '.join(large)}." if large else ""
        warnings.append(
            f"MAP and ML disagree.{detail} ML joint log likelihood gain = {gain:.4g}. "
            "Check prior sensitivity, bounds and competing solutions. "
            "For uncentered predictors, consider centering and setting priors in physical units"
        )
    return dict(map_ml_disagreement=disagreement, map_ml_shifts=shifts, ml_log_likelihood_gain=gain)


def _scatter_checks(problem, scatter, predictions, warnings):
    """Separate predictive uncertainty from the intrinsic variance contribution."""
    options = problem.o
    if predictions.measured_sd.isna().any():
        return dict(noise_scale=None, scatter_prior_mass_below_noise=None,
                    scatter_variance_resolution=None, weak_scatter=None)
    intrinsic = scatter**2
    if options.robust is not None:
        probability, ratio = options.robust
        intrinsic *= 1 + probability * (ratio**2 - 1)
    variance = predictions.measured_sd.to_numpy()**2 - intrinsic
    noise = float(np.median(np.sqrt(np.maximum(0., variance))))
    mass = None
    if (problem.fit_scatter and options.estimator == "map" and math.isfinite(noise)
            and not isinstance(options.scatter_prior, Prior)):
        mass = scatter_prior_mass(
            noise, scatter_prior=options.scatter_prior,
            scatter_median=options.scatter_median, scatter_log_sd=options.scatter_log_sd,
        )
    # Compare the core intrinsic variance with twice the approximate SE
    # of a Gaussian variance estimate at the typical predictive scale.
    # This is a screening heuristic, especially with heterogeneous errors,
    # censoring, robust tails or estimated nuisance parameters.
    resolution = weak = None
    if problem.fit_scatter:
        resolution = 2 * math.sqrt(2 / len(predictions)) * (noise**2 + scatter**2)
        weak = scatter <= noise and scatter**2 <= resolution
    if weak:
        warnings.append(
            "Scatter may be hard to resolve. Check prior sensitivity and consider "
            "a one-sided posterior upper limit" if options.estimator == "map" else
            "Scatter may be hard to resolve. Check the likelihood near zero"
        )
    return dict(noise_scale=noise, scatter_prior_mass_below_noise=mass,
                scatter_variance_resolution=resolution, weak_scatter=weak)


def _grid_comparison(fit):
    """Check joint and conditional scores at a common point and several grids."""
    m = fit._engine
    options = m.options
    n, seed = options.samples, options.seed
    minimum = []
    row = total = 0.
    for size, scramble in ((n, seed), (n // 2, seed), (n, seed + 1)):
        if (size, scramble) == (n, seed):
            info = fit.diagnostics
        else:
            alt = replace(options, samples=size, seed=scramble)
            check = Regression(m.formula, m.data, alt, training=fit._engine)
            joint, cond, report = check.evaluate(*fit._args, report=True)
            scores = torch.stack((joint, cond), dim=1).detach().cpu().numpy()
            delta = scores - fit.log_likelihoods.to_numpy()
            if not np.isfinite(delta).all():
                row = total = math.inf
            else:
                row = max(row, float(np.abs(delta).max()))
                total = max(total, float(np.abs(delta.sum(axis=0)).max()))
            info = dict(
                min_effective_samples=report["min_effective_samples"],
                **check.integration_diagnostics(report["predictions"], None),
                **check.support_diagnostics(*fit._args[2:]),
            )
        for key in ("min_effective_samples", "min_response_effective_samples",
                    "min_population_effective_samples"):
            value = info.get(key)
            if value is not None:
                minimum.append(value if math.isfinite(value) else 0.)
    return row, total, min(minimum, default=None)


class Model:
    """Specify one relation. Non-column symbols are fitted, or declare parameters explicitly."""

    def __init__(
        self,
        equation,
        *,
        target="y",
        parameters=None,
        strict_names=False,
        initial=None,
        fixed=None,
        bounds=None,
        priors=None,
        constraints=None,
        exclude=None,
        domain=None,
        complexity=None,
    ):
        self.equation = equation
        self.target = target
        self.parameters = parameters
        self.strict_names = strict_names
        self.initial = initial
        self._search_initial = False
        self.fixed = fixed
        self.bounds = bounds
        self.priors = priors
        self.constraints = constraints
        self.exclude = exclude
        self.domain = domain
        self.complexity = complexity
        self.fixed_exponents = ()
        self.refitted_exponents = ()
        if complexity is not None and (not math.isfinite(complexity) or complexity < 0):
            raise ValueError("Complexity must be a nonnegative finite number")

    @classmethod
    def from_search(cls, equation, *, tie=True, refit_exponents=False, **kwargs):
        """Convert a search equation, optionally estimating fractional powers."""
        item = parameterize(equation, tie=tie, refit_exponents=refit_exponents)
        return cls._from_template(item, **kwargs)

    @classmethod
    def _from_template(cls, item, **kwargs):
        kwargs.setdefault("complexity", item.complexity)
        use_search_seed = "initial" not in kwargs
        kwargs.setdefault("initial", item.initial)
        model = cls(item.equation, parameters=list(item.initial), **kwargs)
        model._search_initial = use_search_seed
        model.fixed_exponents = item.fixed_exponents
        model.refitted_exponents = item.refitted_exponents
        return model

    def _prepare(
        self, data, errors=None, *, correlations=None, covariance=None, censoring=None, **kwargs
    ):
        frame = pd.DataFrame(data)
        if len(frame) < 2:
            raise ValueError("Fit requires at least two rows")
        formula = Formula(
            self.equation,
            frame.columns,
            self.target,
            self.parameters,
            strict_names=kwargs.pop("strict_names", self.strict_names),
        )
        use_search_seed = self._search_initial and "initial" not in kwargs
        for key in ("initial", "fixed", "bounds", "priors", "constraints", "exclude", "domain"):
            if key not in kwargs and getattr(self, key) is not None:
                kwargs[key] = getattr(self, key)
        kwargs["constraints"] = as_bounds(kwargs.get("constraints"))
        kwargs["exclude"] = exclusions(kwargs.get("exclude"), formula.variables)
        if kwargs["exclude"] or kwargs.get("domain") is not None:
            # A local tangent can join disconnected regions through a pole.
            if kwargs.get("integration", "quadrature") == "tangent":
                raise ValueError("Use integration='quadrature' with exclude or domain")
            kwargs.setdefault("integration", "quadrature")
        fixed = kwargs.get("fixed", {})
        free = [name for name in formula.params if name not in fixed]
        kwargs["initial"] = _vector(kwargs.get("initial"), free)
        if use_search_seed:
            # Imported seeds cover every slot. Explicit starts must still name free slots only.
            for name in fixed:
                kwargs["initial"].pop(name, None)
        options = Options(**kwargs)
        obs = Observations.read(
            frame,
            formula.variables,
            self.target,
            errors,
            correlations,
            covariance,
            censoring=censoring,
        )
        return formula, obs, options

    def fit(self, data, errors=None, *, cv=None, device="cpu", **kwargs):
        """Fit the joint model. Set cv to a fold count to include out-of-fold scores."""
        problem = self._prepare(data, errors, device=device, **kwargs)
        result = self._fit(*problem)
        if cv is not None:
            result.cross_validate(cv)
        _alert(result)
        return result

    def cross_validate(self, data, errors=None, *, folds=5, random_state=42, **kwargs):
        return self._cv(*self._prepare(data, errors, **kwargs), folds, random_state)

    def _cv(self, formula, obs, options, folds, random_state):
        n = len(obs.frame)
        if isinstance(folds, (int, np.integer)):
            if not 2 <= folds <= n:
                raise ValueError("Require 2 <= folds <= number of rows")
            labels = np.random.default_rng(random_state).permutation(n) % folds
        else:
            if isinstance(folds, pd.Series) and not folds.index.equals(obs.frame.index):
                raise ValueError("Fold index differs from data")
            labels = np.asarray(folds)
            if labels.shape != (n,) or pd.isna(labels).any() or len(pd.unique(labels)) < 2:
                raise ValueError(
                    "Supply one nonmissing fold ID per observation and at least two folds"
                )
        tables = []
        fitted = {}
        for label in pd.unique(labels):
            train = np.flatnonzero(labels != label)
            test = np.flatnonzero(labels == label)
            if len(train) < 2:
                raise ValueError("At least two training rows per fold are required")
            result = self._fit(formula, obs.subset(train), options)
            if not result.converged:
                raise RuntimeError(
                    f"Optimization failed in fold {label}: {result.diagnostics['message']}"
                )
            fitted[label] = result
            report = result._predict(obs.subset(test))
            tables.append(report["predictions"].assign(fold=label, _position=test))
        predictions = pd.concat(tables).sort_values("_position").drop(columns="_position")
        return CVResult(predictions, fitted, _metrics(predictions))

    def _fit(self, formula, obs, options):
        if obs.censoring is not None and "detected" not in obs.censoring:
            raise ValueError("Fitting requires at least one detected response")
        model = Regression(formula, obs, options)
        joint = Problem(model)
        map_mode = options.estimator == "map"
        start = joint.start()
        exact = model.ym == 0
        if model.censored is not None:
            exact &= model.censored == 0
        check_zero = joint.fit_scatter and bool(exact.any())
        positive_at_zero = map_mode and options.scatter_prior in (
            "half_cauchy", "half_normal", "exponential",
        )
        interpolation = (
            check_zero and (positive_at_zero or not map_mode or options.statistics)
            and joint.interpolates_exact_rows(start, exact)
        )
        if interpolation and (positive_at_zero or not map_mode):
            raise ScatterInterpolationError(
                "Possible interpolation of exact detections. The likelihood can diverge at "
                "zero scatter. Check measurement errors or use MAP with lognormal scatter"
            )
        starts = []
        fit = _solve(joint, start, map_mode, starts=starts)
        stats = {}
        ml_estimates = None
        warnings = []
        if check_zero and (positive_at_zero or not map_mode) and joint.at_scatter_floor(fit):
            raise ValueError(
                "Scatter reached its numerical floor with exact detections. "
                "Check for interpolation or use MAP with lognormal scatter"
            )
        if check_zero and (positive_at_zero or (map_mode and isinstance(options.scatter_prior, Prior))):
            warnings.append(
                "Check posterior propriety near zero if the model can interpolate exact detections"
            )
        if options.statistics:
            host = Problem(model, host=True) if model.d else None
            if map_mode:
                try:
                    baseline = _solve(host, host.start(), True) if host else None
                    xlog = baseline.logZ if baseline else 0.0
                    logZ = fit.logZ - xlog
                    stats.update(
                        joint_log_evidence=fit.logZ,
                        predictor_log_evidence=xlog,
                        log_evidence=logZ,
                        neg2log_evidence=-2 * logZ,
                    )
                    if not np.isfinite(logZ):
                        warnings.append("Conditional Laplace evidence unavailable")
                except (RuntimeError, ArithmeticError, ValueError) as exc:
                    warnings.append(f"Predictor evidence failed: {exc}")
            try:
                if interpolation:
                    raise ValueError("Possible interpolation of exact detections. AIC/BIC unavailable")
                ml = _solve(joint, fit.z, False, False) if map_mode else fit
                if check_zero and joint.at_scatter_floor(ml):
                    raise ValueError("ML scatter reached its floor with exact detections. AIC/BIC unavailable")
                hx = _solve(host, host.start(), False, False) if host else None
                if ml.success and (hx is None or hx.success):
                    dev = 2 * (ml.nll - (hx.nll if hx else 0.0))
                    k = joint.k
                    stats.update(
                        ml_joint_log_likelihood=-ml.nll,
                        ml_predictor_log_likelihood=-hx.nll if hx else 0.0,
                        ml_conditional_deviance=dev,
                        aic=dev + 2 * k,
                        bic=dev + k * math.log(model.n),
                    )
                    ml_estimates = (list(map(float, ml.args[0])), float(ml.args[1]))
                    for candidate, pr in [(ml, joint), (hx, host)]:
                        if candidate is None:
                            continue
                        T = candidate.args[-1]
                        if candidate.boundary or (
                            T is not None and torch.linalg.eigvalsh(T)[0] < 1.0e-7
                        ):
                            warnings.append(
                                "ML boundary or nearly singular population. Interpret AIC/BIC cautiously"
                            )
                            break
                else:
                    warnings.append("ML did not converge. AIC/BIC unavailable")
            except (RuntimeError, ArithmeticError, ValueError) as exc:
                warnings.append(f"ML criteria failed: {exc}")
            for key in (
                "ml_joint_log_likelihood", "ml_predictor_log_likelihood", "ml_conditional_deviance"
            ):
                stats.setdefault(key, math.nan)
        for name in ("aic", "bic", "log_evidence", "neg2log_evidence"):
            stats.setdefault(name, math.nan)
        result = FitResult(self, model, joint, fit, stats, warnings, ml_estimates=ml_estimates)
        result.diagnostics.update(_mode_checks(joint, fit, map_mode, starts, warnings))
        return result


@dataclass
class CVResult:
    predictions: pd.DataFrame
    fits: dict
    metrics: dict


class FitResult:
    """Fit in physical units. The Hessian is in internal optimizer coordinates."""

    def __init__(self, spec, model, problem, fit, stats, warnings, *, ml_estimates=None):
        warnings.extend(model.data.warnings)
        fixed = model.options.fixed
        held = tuple(p for p in spec.refitted_exponents if p in fixed)
        fixed_exponents = spec.fixed_exponents + tuple(float(fixed[p]) for p in held)
        if fixed_exponents:
            values = ", ".join(map(str, fixed_exponents))
            advice = []
            if held:
                advice.append(f"remove {', '.join(held)} from fixed to estimate those powers")
            if spec.fixed_exponents:
                advice.append(
                    "use named powers or refit_exponents=True for fractional literals "
                    "on positive bases"
                )
            warnings.append(
                f"Fixed search exponents ({values}) are excluded from parameter counts "
                f"and uncertainty. If learned on these data, {' and '.join(advice)}. "
                "Repeat discovery inside training folds."
            )
        if model.d and model.exact_covariates and not model.models_exact:
            warnings.append(
                "The predictor population does not condition on exact covariates "
                f"{', '.join(model.exact_covariates)}. If they inform noisy predictors, "
                "compare population='joint' or a calibrated joint mixture."
                + (" Use integration='quadrature' when adding population coordinates."
                   if model.gaussian_grid else "")
            )
        self.model = spec
        self._engine = model
        self.device = str(model.device)
        self._args = fit.args
        self.converged = fit.success
        self.coefficients = {n: float(v) for n, v in zip(model.formula.params, fit.args[0])}
        self.fitted_equation = model.formula.render(self.coefficients)
        self.intrinsic_scatter = float(fit.args[1])
        self.ml_coefficients = self.ml_intrinsic_scatter = None
        if ml_estimates is not None:
            values, self.ml_intrinsic_scatter = ml_estimates
            self.ml_coefficients = dict(zip(model.formula.params, values, strict=True))
        self.hessian = fit.hessian
        self.coordinates = fit.z.detach().cpu().numpy().copy()
        self.complexity = (
            spec.complexity if spec.complexity is not None else model.formula.complexity
        )
        self.estimator = model.options.estimator
        names = list(problem.free) + ([SCATTER] if problem.fit_scatter else [])
        self.covariance = pd.DataFrame(fit.covariance, index=names, columns=names, dtype=float)
        self.standard_errors = pd.Series(np.sqrt(np.diag(self.covariance)), index=names)
        self.scatter_error = float(self.standard_errors.get(SCATTER, 0.0))
        self.parameter_errors = self.standard_errors.drop(SCATTER, errors="ignore").to_dict()
        self.population_mean = self.population_covariance = None
        if model.d:
            mu, T = fit.args[2:]
            cols = [model.formula.variables[j] for j in model.cols]
            if model.mixture:
                w, means, covs = model.mixture
                mu = w @ means
                T = (w[:, None, None] * covs).sum(0) + (means - mu).T @ (w[:, None] * (means - mu))
            self.population_mean = pd.Series(
                (model.center + model.scale * mu).detach().cpu().numpy(), index=cols
            )
            self.population_covariance = pd.DataFrame(
                (T * torch.outer(model.scale, model.scale)).detach().cpu().numpy(),
                index=cols, columns=cols,
            )
        joint, cond, report = model.evaluate(*fit.args, report=True)
        self.predictions = report["predictions"]
        self.latent_means = report["latent_means"]
        self.latent_sd = report["latent_sd"]
        self.log_likelihood = float(cond.detach().sum())
        self.joint_log_likelihood = float(joint.detach().sum())
        self.log_likelihoods = pd.DataFrame(
            dict(joint=joint.detach().cpu().numpy(), conditional=cond.detach().cpu().numpy()),
            index=model.data.frame.index,
        )
        self.stats = dict(
            stats,
            n=model.n,
            k=problem.k,
            complexity=self.complexity,
            intrinsic_scatter=self.intrinsic_scatter,
            log_likelihood=self.log_likelihood,
            joint_log_likelihood=self.joint_log_likelihood,
            **_metrics(self.predictions),
        )
        tangent = float(self.predictions.tangent_error.max(skipna=False))
        ess = report["min_effective_samples"]
        rank = 0
        condition = math.nan
        weak_direction = {}
        if problem.free:

            latent_tensor = (model.anchor if model.region is not None else
                             torch.as_tensor(self.latent_means.to_numpy(), device=model.device))
            jac = coefficient_jacobian(problem, latent_tensor, fit.z[: len(problem.free)])
            if torch.isfinite(jac).all():
                # Normalize columns so that changing coefficient units cannot
                # turn a well-conditioned design into an apparently singular one.
                norms = torch.linalg.vector_norm(jac, dim=0)
                scale = norms.masked_fill(norms == 0, 1.0)
                normalized = jac / scale
                _, sv, vh = torch.linalg.svd(normalized, full_matrices=jac.shape[0] < jac.shape[1])
                rank = int((sv > sv[0] * max(jac.shape) * torch.finfo(jac.dtype).eps).sum())
                condition = float(sv[0] / sv[-1]) if rank == len(problem.free) else math.inf
                if condition > 1e6:
                    direction = vh[-1] / scale
                    weak_direction = dict(
                        zip(problem.free, (direction / direction.abs().max()).tolist())
                    )
            if rank < len(problem.free):
                warnings.append(
                    "Coefficient Jacobian is rank deficient at " +
                    ("supported anchors" if model.region is not None else "predictor posterior means")
                )
            elif condition > 1e6:
                warnings.append("Nearly dependent coefficient effects. Inspect weak_direction")
        if not fit.success:
            warnings.append("Numerical optimizer did not converge")
        if problem.k and fit.covariance is None:
            warnings.append("Local uncertainty unavailable at a boundary or invalid curvature")
        if ess is not None and ess < 0.1 * model.options.samples:
            warnings.append("Low effective sample count. Check integration with more samples")
        support = model.support_diagnostics(*fit.args[2:])
        prior_ess = support.get("min_population_effective_samples")
        if prior_ess is not None and prior_ess < 0.1 * model.options.samples:
            warnings.append("Low population effective sample count. Check support and refit with more samples")
        self.diagnostics = dict(
            device=self.device,
            scatter_prior=(
                "fixed"
                if not problem.fit_scatter
                else (
                    "none"
                    if self.estimator == "ml"
                    else (
                        "custom"
                        if isinstance(model.options.scatter_prior, Prior)
                        else model.options.scatter_prior or "lognormal"
                    )
                )
            ),
            scatter_prior_median=(
                model.options.scatter_median
                if problem.fit_scatter and self.estimator == "map"
                and not isinstance(model.options.scatter_prior, Prior) else None
            ),
            message=fit.message,
            iterations=fit.iterations,
            gradient=fit.gradient,
            coefficient_rank=rank,
            coefficient_condition=condition,
            weak_direction=weak_direction,
            logdet=fit.logdet,
            boundary=fit.boundary,
            affine=model.affine,
            exact_covariates=model.exact_covariates,
            fixed_exponents=fixed_exponents,
            refitted_exponents=tuple(p for p in spec.refitted_exponents if p not in fixed),
            population_columns=tuple(model.formula.variables[j] for j in model.cols),
            max_tangent_error=tangent,
            min_effective_samples=ess,
            integration_samples=model.options.samples if model.grid else 0,
            **support,
            **model.population_diagnostics(warnings),
            **model.integration_diagnostics(self.predictions, warnings),
            **_scatter_checks(problem, self.intrinsic_scatter, self.predictions, warnings),
            **_map_ml_checks(self, warnings),
            warnings=warnings,
        )
        self.cv = None

    def sensitivity(self, scenarios):
        """Refit named prior, start, estimator or integration choices on the same observations."""
        m = self._engine
        rows = []
        for name, changes in scenarios.items():
            allowed = {
                "initial",
                "prefit",
                "starts",
                "priors",
                "scatter_prior",
                "scatter_median",
                "scatter_log_sd",
                "fixed_scatter",
                "reference",
                "eta",
                "estimator",
                "population",
                "integration",
                "samples",
                "seed",
                "robust",
            }
            if set(changes) - allowed:
                raise ValueError(f"Unsupported sensitivity options: {set(changes) - allowed}")
            if changes.get("fixed_scatter") is not None and "scatter_prior" not in changes:
                changes = dict(changes, scatter_prior=None)
            if "initial" in changes:
                free = [name for name in m.formula.params if name not in m.options.fixed]
                changes = dict(changes, initial=_vector(changes["initial"], free))
            options = replace(m.options, statistics=False, **changes)
            result = self.model._fit(m.formula, m.data, options)
            rows.append(
                dict(
                    scenario=name,
                    converged=result.converged,
                    coefficients=result.coefficients,
                    intrinsic_scatter=result.intrinsic_scatter,
                    delta_scatter=result.intrinsic_scatter - self.intrinsic_scatter,
                    joint_log_likelihood=result.joint_log_likelihood,
                    noise_scale=result.diagnostics["noise_scale"],
                    scatter_prior_mass_below_noise=result.diagnostics["scatter_prior_mass_below_noise"],
                    nll=result.stats["nll"],
                    warnings=result.diagnostics["warnings"],
                )
            )
        return pd.DataFrame(rows).set_index("scenario")

    def _predict(self, obs):
        m = self._engine
        pred = Regression(m.formula, obs, m.options, training=m)
        return pred.evaluate(*self._args, report=True)[2]

    def bootstrap(self, n_resamples=500, *, seed=42):
        """Resample complete rows and refit the specified model."""
        from .sampling import bootstrap

        return bootstrap(self, n_resamples, seed=seed)

    def sample_posterior(
        self, draws=1000, *, warmup=500, chains=4, seed=42, sampler="blocked", mode_starts=None
    ):
        """Sample from a MAP fit. Use multimodal with optional coefficient starts to explore modes."""
        from .sampling import sample_posterior

        return sample_posterior(
            self, draws, warmup=warmup, chains=chains, seed=seed, sampler=sampler,
            mode_starts=mode_starts,
        )

    def check_integration(self, *, samples=None, seeds=(42, 73), integration="quadrature"):
        """Compare conditional scores at fixed parameters. 'auto' selects a compatible rule."""
        m = self._engine
        if integration == "auto":
            integration = self.diagnostics["recommended_integration"] or "quadrature"
            if samples is None:
                # A tangent fit may never have needed a grid.
                minimum = 64 if integration == "adaptive" else 2
                target = max(minimum, 2 * int(m.options.samples))
                samples = 1 << (target - 1).bit_length()
        if integration not in ("quadrature", "normal_grid", "adaptive"):
            raise ValueError("Use 'auto', 'quadrature', 'normal_grid' or 'adaptive' for integration checks")
        if integration in ("normal_grid", "adaptive"):
            seeds = (m.options.seed,)
        if samples is None:
            samples = 2 * m.options.samples
        rows = []
        for seed in seeds:
            options = replace(m.options, samples=samples, seed=seed, integration=integration)
            engine = Regression(m.formula, m.data, options, training=m)
            joint, _, report = engine.evaluate(*self._args, report=True)
            alt = report["predictions"]
            rows.append(
                dict(
                    seed=seed,
                    samples=samples if engine.grid else 0,
                    nll=alt.nll.mean(),
                    delta_nll=alt.nll.mean() - self.stats["nll"],
                    max_abs_delta_nll=(alt.nll - self.predictions.nll).abs().max(),
                    max_abs_delta_mean=(alt.measured_mean - self.predictions.measured_mean)
                    .abs()
                    .max(skipna=False),
                    max_abs_delta_sd=(alt.measured_sd - self.predictions.measured_sd)
                    .abs()
                    .max(skipna=False),
                    min_effective_samples=report["min_effective_samples"],
                    **engine.integration_diagnostics(alt, None),
                    **(dict(delta_joint_nll=-float(joint.detach().mean()) + self.joint_log_likelihood / m.n,
                            **engine.support_diagnostics(*self._args[2:]))
                       if engine.region is not None else {}),
                )
            )
        checks = pd.DataFrame(rows)
        # Keep all columns numeric for existing array-based comparisons.
        checks.attrs["integration"] = integration
        return checks

    def refine_integration(self, *, max_samples=8192, tolerance=0.05, total_tolerance=0.5):
        """Refit using doubled Sobol grids until row and total log scores stabilize.

        Compare each solution at fixed parameters to a half-size grid and
        an independently scrambled full grid. The returned fit uses a frozen
        resolution. See diagnostics["integration_refinement"] for the checks.
        Raises RuntimeError if the budget is exhausted without agreement.
        """
        m = self._engine
        if self.cv is not None:
            raise ValueError("Refine on training data only, without cv")
        if m.options.integration not in ("quadrature", "tangent"):
            raise ValueError("Use refine_integration with quadrature or tangent fits")
        if not m.d or (m.affine and m.grid is None):
            raise ValueError("No numerical predictor integration to refine")
        n = m.options.samples
        if (type(n) is not int or n < 2 or n & (n - 1)
                or type(max_samples) is not int or max_samples & (max_samples - 1)
                or max_samples < 2 * n):
            raise ValueError("Use powers of two with max_samples >= 2 * samples >= 4")
        for limit in (tolerance, total_tolerance):
            if (isinstance(limit, bool) or not isinstance(limit, (int, float))
                    or not math.isfinite(limit) or limit <= 0):
                raise ValueError("Each tolerance must be finite and positive")

        history = []
        seed = m.options.seed
        while n < max_samples:
            n *= 2
            options = replace(m.options, integration="quadrature", samples=n)
            try:
                fit = self.model._fit(m.formula, m.data, options)
                row, total, minimum = _grid_comparison(fit)
            except LowSupport as exc:
                # One scramble may miss a narrow allowed region. Retry at
                # a finer resolution without suppressing other model errors.
                history.append(dict(samples=n, passed=False, reason=str(exc)))
                continue
            passed = (fit.converged and row <= tolerance and total <= total_tolerance
                      and (minimum is None or minimum >= 4 - 1.e-10))
            history.append(dict(samples=n, max_row_delta=row, max_total_delta=total,
                                min_ess=minimum, converged=fit.converged,
                                passed=passed))
            if passed:
                fit.diagnostics["integration_refinement"] = dict(
                    tolerance=tolerance, total_tolerance=total_tolerance,
                    seeds=(seed, seed + 1), attempts=history,
                )
                return fit
        raise RuntimeError(f"Integration unresolved at max_samples={max_samples}. "
                           f"Last comparison {history[-1]}")

    def plot_residuals(self, *, ax=None):
        """Plot standardized in-sample residuals against fitted measured means."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        p = self.predictions
        if "censoring" in p:
            p = p[p.censoring == "detected"]
        ax.axhline(0, color="#364353", ls="--", lw=1)
        ax.scatter(
            p.measured_mean,
            (p.observed - p.measured_mean) / p.measured_sd,
            color="#097662",
            alpha=0.7,
        )
        ax.set(xlabel="Predicted measured mean", ylabel="Standardized residual")
        return ax

    def predict(
        self,
        data,
        errors=None,
        *,
        correlations=None,
        covariance=None,
        censoring=None,
        return_latent=False,
    ):
        """Pass new measurement uncertainties with new observations. y is optional."""
        m = self._engine
        obs = Observations.read(
            data,
            m.formula.variables,
            self.model.target,
            errors,
            correlations,
            covariance,
            prediction=True,
            active=m.data.active,
            censoring=censoring,
        )
        report = self._predict(obs)
        if self.model.target not in pd.DataFrame(data):
            report["predictions"].drop(columns=["observed", "nll"], inplace=True)
        return report if return_latent else report["predictions"]

    def cross_validate(self, folds=5, *, random_state=42, statistics=False):
        if "integration_refinement" in self.diagnostics:
            raise ValueError("Use a prespecified resolution for cross-validation. "
                             "The refined grid was selected on all training responses")
        m = self._engine
        self.cv = self.model._cv(
            m.formula, m.data, replace(m.options, statistics=statistics), folds, random_state
        )
        self.stats.update({"cv_" + k: v for k, v in self.cv.metrics.items()})
        return self.cv

    def score(self, criterion="bic", *, penalty=0.0):
        """Return the requested scalar. Custom criteria receive this result."""
        if callable(criterion):
            return float(criterion(self))
        key = criterion.lower()
        key = {
            "conditional_evidence": "log_evidence",
            "bic_i_cond": "neg2log_evidence",
            "bic_cond": "bic",
            "aic_cond": "aic",
            "cv_log_loss": "cv_nll",
        }.get(key, key)
        if key in ("symbolic", "bic_sr", "bic_i_sr"):
            if not np.isfinite(penalty) or penalty < 0:
                raise ValueError("Use a finite nonnegative complexity penalty")
            return self.stats["neg2log_evidence"] + 2 * penalty * self.complexity
        if key not in self.stats:
            raise KeyError(
                f"Unknown metric {criterion!r}. Compute cross-validation before CV metrics"
            )
        return self.stats[key]

    def summary(self):
        """Return a printable string that also displays as tables in Jupyter."""
        return format_summary(self)

    def latex(self, error: bool = False) -> str:
        """Return the fitted equation as LaTeX without math delimiters.

        With error=True, show each free coefficient with its local standard
        error. Fixed coefficients have no error and unavailable errors show N/A.
        """
        return self._engine.formula.latex(
            self.model.target, self.coefficients, self.parameter_errors if error else {}
        )


def fit(
    equation,
    data,
    errors=None,
    *,
    target="y",
    parameters=None,
    parameterize=False,
    tie=True,
    refit_exponents=False,
    device="cpu",
    **kwargs,
):
    """Fit on CPU by default. Request an NVIDIA GPU with device='cuda' or 'cuda:N'."""
    if parameterize:
        if parameters is not None:
            raise ValueError("Numeric search equations infer their own parameter names")
        model = Model.from_search(
            equation, target=target, tie=tie, refit_exponents=refit_exponents
        )
    else:
        if refit_exponents is not False:
            raise ValueError("refit_exponents requires parameterize=True for search equations")
        model = Model(equation, target=target, parameters=parameters)
    return model.fit(data, errors, device=device, **kwargs)


general_fit = fit
