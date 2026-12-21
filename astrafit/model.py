"""Public interface for single-equation fits and fixed-form cross validation."""

from dataclasses import dataclass, replace
import math
import numpy as np
import pandas as pd
import torch

from .data import Observations, as_bounds
from .engine import Regression
from .inference import Options, Problem, SCATTER
from .symbolic import Formula, parameterize


def _metrics(df):
    e = (df.observed - df.measured_mean).to_numpy()
    sd = df.measured_sd.to_numpy()
    return dict(
        rmse=float(np.sqrt(np.mean(e**2))),
        wrmse=float(np.sqrt(np.average(e**2, weights=sd**-2))),
        nll=float(df.nll.mean()),
        coverage=float(np.mean(np.abs(e) <= sd)),
        bias=float(e.mean()),
    )


def _vector(values, names):
    if values is None:
        return {}
    if isinstance(values, dict):
        return dict(values)
    return dict(zip(names, values, strict=True))


def _solve(problem, start, regularize, curvature=True):
    try:
        first = problem.solve(start, regularize=regularize, curvature=curvature)
    except (RuntimeError, ArithmeticError, ValueError):
        first = None
    if first is not None and first.success:
        return first
    retry = problem.start()
    if problem.k:
        retry[problem.k - 1] = math.log(problem.o.scatter_median)
    if problem.nc:
        retry[-problem.nc :] = 0.0
    second = problem.solve(retry, regularize=regularize, curvature=curvature)
    if first is not None and not second.success and second.nll > first.nll:
        return first
    return second


class Model:
    """Specify one relation. Non-column symbols are fitted, or declare parameters explicitly."""

    def __init__(
        self,
        equation,
        *,
        target="y",
        parameters=None,
        initial=None,
        fixed=None,
        bounds=None,
        priors=None,
        constraints=None,
        complexity=None,
    ):
        self.equation = equation
        self.target = target
        self.parameters = parameters
        self.initial = initial
        self.fixed = fixed
        self.bounds = bounds
        self.priors = priors
        self.constraints = constraints
        self.complexity = complexity
        if complexity is not None and (not math.isfinite(complexity) or complexity < 0):
            raise ValueError("Complexity must be a nonnegative finite number")

    @classmethod
    def from_search(cls, equation, *, tie=True, **kwargs):
        item = parameterize(equation, tie=tie)
        kwargs.setdefault("complexity", item.complexity)
        return cls(item.equation, parameters=list(item.initial), initial=item.initial, **kwargs)

    def _prepare(self, data, errors=None, *, correlations=None, covariance=None, **kwargs):
        frame = pd.DataFrame(data)
        if len(frame) < 2:
            raise ValueError("Fit requires at least two rows")
        formula = Formula(self.equation, frame.columns, self.target, self.parameters)
        for key in ("initial", "fixed", "bounds", "priors", "constraints"):
            if key not in kwargs and getattr(self, key) is not None:
                kwargs[key] = getattr(self, key)
        kwargs["constraints"] = as_bounds(kwargs.get("constraints"))
        fixed = kwargs.get("fixed", {})
        free = [name for name in formula.params if name not in fixed]
        kwargs["initial"] = _vector(kwargs.get("initial"), free)
        options = Options(**kwargs)
        obs = Observations.read(
            frame, formula.variables, self.target, errors, correlations, covariance
        )
        return formula, obs, options

    def fit(self, data, errors=None, *, cv=None, **kwargs):
        """Fit the joint model. Set cv to a fold count to include out-of-fold scores."""
        problem = self._prepare(data, errors, **kwargs)
        result = self._fit(*problem)
        if cv is not None:
            result.cross_validate(cv)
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
        model = Regression(formula, obs, options)
        joint = Problem(model)
        map_mode = options.estimator == "map"
        fit = _solve(joint, joint.start(), map_mode)
        stats = {}
        warnings = []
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
                ml = _solve(joint, fit.z, False, False) if map_mode else fit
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
        for name in ("aic", "bic", "log_evidence", "neg2log_evidence"):
            stats.setdefault(name, math.nan)
        return FitResult(self, model, joint, fit, stats, warnings)


@dataclass
class CVResult:
    predictions: pd.DataFrame
    fits: dict
    metrics: dict


class FitResult:
    """Fit in physical units. The Hessian is in internal optimizer coordinates."""

    def __init__(self, spec, model, problem, fit, stats, warnings):
        self.model = spec
        self._engine = model
        self._args = fit.args
        self.converged = fit.success
        self.coefficients = {n: float(v) for n, v in zip(model.formula.params, fit.args[0])}
        self.fitted_equation = model.formula.render(self.coefficients)
        self.intrinsic_scatter = float(fit.args[1])
        self.hessian = fit.hessian
        self.coordinates = fit.z.numpy().copy()
        self.complexity = (
            spec.complexity if spec.complexity is not None else model.formula.complexity
        )
        self.estimator = model.options.estimator
        names = list(problem.free) + [SCATTER]
        self.covariance = pd.DataFrame(fit.covariance, index=names, columns=names, dtype=float)
        self.standard_errors = pd.Series(np.sqrt(np.diag(self.covariance)), index=names)
        self.scatter_error = float(self.standard_errors[SCATTER])
        self.parameter_errors = self.standard_errors.drop(SCATTER).to_dict()
        self.population_mean = self.population_covariance = None
        if model.d:
            mu, T = fit.args[2:]
            cols = [model.formula.variables[j] for j in model.cols]
            self.population_mean = pd.Series((model.center + model.scale * mu).numpy(), index=cols)
            self.population_covariance = pd.DataFrame(
                (T * torch.outer(model.scale, model.scale)).numpy(), index=cols, columns=cols
            )
        joint, cond, report = model.evaluate(*fit.args, report=True)
        self.predictions = report["predictions"]
        self.latent_means = report["latent_means"]
        self.latent_sd = report["latent_sd"]
        self.log_likelihood = float(cond.detach().sum())
        self.joint_log_likelihood = float(joint.detach().sum())
        self.log_likelihoods = pd.DataFrame(
            dict(joint=joint.detach().numpy(), conditional=cond.detach().numpy()),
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
        if problem.free:

            def at_observations(z):
                return model.formula(model.x, problem.coeff(z))

            jac = torch.autograd.functional.jacobian(
                at_observations, fit.z[: problem.k - 1], vectorize=True
            )
            if torch.isfinite(jac).all():
                rank = int(torch.linalg.matrix_rank(jac))
            if rank < len(problem.free):
                warnings.append(
                    "Coefficient Jacobian is rank deficient at the observed predictors"
                )
        if not fit.success:
            warnings.append("Numerical optimizer did not converge")
        if fit.covariance is None:
            warnings.append("Local uncertainty unavailable at a boundary or invalid curvature")
        if tangent > 0.25 or not np.isfinite(tangent):
            warnings.append("Check tangent approximation with integration='quadrature'")
        if ess is not None and ess < 0.1 * model.options.samples:
            warnings.append("Low effective sample count. Check integration with more samples")
        self.diagnostics = dict(
            message=fit.message,
            iterations=fit.iterations,
            gradient=fit.gradient,
            coefficient_rank=rank,
            logdet=fit.logdet,
            boundary=fit.boundary,
            affine=model.affine,
            max_tangent_error=tangent,
            min_effective_samples=ess,
            integration_samples=model.options.samples if model.grid else 0,
            warnings=warnings,
        )
        self.cv = None

    def _predict(self, obs):
        m = self._engine
        pred = Regression(m.formula, obs, m.options, training=m)
        return pred.evaluate(*self._args, report=True)[2]

    def predict(
        self, data, errors=None, *, correlations=None, covariance=None, return_latent=False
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
        )
        report = self._predict(obs)
        if self.model.target not in pd.DataFrame(data):
            report["predictions"].drop(columns=["observed", "nll"], inplace=True)
        return report if return_latent else report["predictions"]

    def cross_validate(self, folds=5, *, random_state=42, statistics=False):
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
        rows = [
            f"AstraFit {self.estimator.upper()} | {self.model.target} = {self.fitted_equation}",
            f"{self.stats['n']} observations  |  converged = {self.converged}",
            "Parameter                   Estimate     Local SE",
        ]
        for name, value in {**self.coefficients, SCATTER: self.intrinsic_scatter}.items():
            error = (
                f"{self.standard_errors[name]:.6g}" if name in self.standard_errors else "fixed"
            )
            rows.append(f"{name:25} {value:11.6g}  {error:>11}")
        rows.append(
            "   ".join(
                f"{key} = {self.stats[key]:.6g}"
                for key in ["rmse", "nll", "aic", "bic", "log_evidence", "cv_nll"]
                if key in self.stats
            )
        )
        rows.extend(f"Warning: {s}" for s in self.diagnostics["warnings"])
        return "\n".join(rows)


def fit(
    equation,
    data,
    errors=None,
    *,
    target="y",
    parameters=None,
    parameterize=False,
    tie=True,
    **kwargs,
):
    """Convenience interface for Model.fit."""
    if parameterize:
        if parameters is not None:
            raise ValueError("Numeric search equations infer their own parameter names")
        model = Model.from_search(equation, target=target, tie=tie)
    else:
        model = Model(equation, target=target, parameters=parameters)
    return model.fit(data, errors, **kwargs)


general_fit = fit
