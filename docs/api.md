# AstraFit 0.1 API guide

All public objects are available from `import astrafit as af`.

## Inputs

`af.from_arrays(X, y, X_err=None, y_err=None, names=None, target="y")`
builds a DataFrame. Supply optional arguments by keyword throughout the library.
A one-dimensional X becomes one column. The default array names are `x0`,
`x1`, …, or the existing DataFrame column names. Supply scalar widths,
arrays shaped like the measurements, or a tuple of two such values for
asymmetric widths. The response is a vector.

```python
data = af.from_arrays(X, y, X_err=(X_lower, X_upper), y_err=0.1)
model = af.Model("a*x0+b*x1+c")
result = model.fit(data)
```

A DataFrame or mapping of columns can also be passed directly. Uncertainty
specifications have the following precedence, independently in every row.

1. An explicit `errors` dictionary entry overrides corresponding error columns.
   Each value is a nonnegative scalar, a column name, a length-N vector, a tuple
   `(minus, plus)` or an N-by-2 array.
2. A complete lower and upper pair of column entries overrides the symmetric
   entry. Both values must be positive or both must be zero.
3. If both entries are blank, use the symmetric entry. If the symmetric column
   is entirely absent the default is zero. A missing fallback in an existing
   symmetric column raises an error.
4. Values must be finite. Clean or mask missing measurements before fitting.
   The same rows must be used when comparing candidate equations.

To specify within-row measurement correlations, use
`correlations={("x0", "x1"): 0.4, ("x0", "y"): rho}`.
For covariances in physical units use `covariance={("x0", "y"): cov_xy}`.
Values can be scalars, columns or vectors. Specify each pair once. The diagonal
comes from the error bars. The noisy submatrix must be positive definite.
A coefficient of correlation with an exact value induces zero covariance.
A nonzero covariance with an asymmetric or exact cell raises an error.
Measurement correlations describe the instruments. The learned population
correlations describe the underlying predictors.

## Specify and fit an equation

`af.Model(equation, target="y", parameters=None, initial=None, fixed=None,
bounds=None, priors=None, constraints=None, complexity=None)` creates an
unfitted specification. `model.fit(data, errors=None, **options)` returns a
`FitResult`. The convenience functions `af.fit(equation, data, ...)` and
`af.general_fit(equation, data, ...)` fit one equation directly.

- Write the right-hand side using Python identifiers, numbers, parentheses,
  unary signs, `+`, `-`, `*`, `/`, `**` or `^`. Functions include
  `log`, `ln`, `log10`, `exp`, `sqrt`, `square`, `cube`, `sin`, `cos`,
  `tan`, `tanh`, and `abs`. Numeric exponents must have magnitude at most
  100. Avoid nested exponents. The parser accepts a restricted grammar.
- All predictor names must be columns. Passing `parameters=["a","b"]`
  declares the coefficient names, including fixed coefficients. Otherwise
  names absent from the table are inferred as coefficients, except missing
  indexed predictors such as `x3` which raise an error.
- Use `fixed={"b": 1.0}` for fixed coefficients and `bounds={"a": (0, None)}`
  for optimization limits. Use a single name in several places to share
  a coefficient. A vector of starting values follows free-parameter order.
  A dictionary such as `initial={"a": 1.5}` avoids any ordering assumption.
- Use `constraints={"bt": (0, 1)}`, a single `af.Bound` or a list of them.
  Example: `af.Bound({"bulge": 1, "total": -1}, upper=0)`.
  `af.LowerBound(weights, limit)` and `af.UpperBound(weights, limit)`
  are convenience constructors. Combine opposite bounds into one interval.
  Active contrasts must be linearly independent after conditioning on exact
  coordinates. Bounds apply to true predictors, including measured values
  inconsistent with a bound if their error allows the required correction.
- `priors={"a": (mean, sd)}` specifies a normal prior, truncated and
  normalized automatically for coefficient bounds. A custom
  `af.Prior(logpdf)` receives a scalar torch tensor in original units.
  Supply a twice-differentiable torch function giving the normalized log density
  over the permitted coefficient interval, including normalization constants.

```python
import math
import torch

# Standard Student t prior with three degrees of freedom
student = af.Prior(lambda a: math.log(2/(math.pi*math.sqrt(3))) - 2*torch.log1p(a*a/3))
model = af.Model("a*x+b", priors={"a": student}, fixed={"b": 0.0})
```

Specify model settings on the model or override them in `fit`. The following
options are supplied to `fit` directly.

| Keyword | Default | Meaning |
|---|---|---|
| `estimator` | `"map"` | Posterior mode, or `"ml"` for maximum likelihood |
| `population` | `"full"` | Learn predictor correlations or set `"diagonal"` |
| `reference` | `{}` | Predictor name to (location, scale) for population priors |
| `eta` | 2 | LKJ shape, greater than one |
| `scatter_median` | 0.4 | Positive prior median in response units |
| `scatter_log_sd` | 1 | Positive prior SD of natural-log scatter |
| `prefit` | True | Initialize coefficients by bounded least squares on measured inputs |
| `max_iter` | 600 | Iteration limit per optimizer start |
| `integration` | `"tangent"` | Local linearization or direct `"quadrature"` |
| `samples`, `seed` | 512, 42 | Sobol sample count (power of two) and scrambling seed |
| `statistics` | True | Fit auxiliary models for comparison criteria |
| `cv` | None | Number of folds or explicit fold labels |
| `errors`, `correlations`, `covariance` | None | Optional measurement specification |

## Results

- Use `result.summary()` as the last expression in a Jupyter cell to display
  the fitted equation, parameter estimates, local standard errors and fit
  statistics. Use `print(result.summary())` for plain text in scripts.
- `coefficients` and `parameter_errors` are dictionaries. `intrinsic_scatter`, `scatter_error`,
  `fitted_equation` and `complexity` are scalar attributes.
- `covariance` is a labeled DataFrame for free coefficients and physical
  scatter, including cross-terms. `standard_errors` is its square-root diagonal.
  `coordinates` and `hessian` use internal optimization coordinates described in
  [the methods](method.md). Fixed coefficients have no uncertainty row.
- `population_mean` and `population_covariance` describe the Gaussian
  population before truncation. `latent_means` and `latent_sd` describe each
  row conditional on predictor measurements alone.
- `predictions` includes `true_mean`, `measured_mean`, `measured_sd`,
  `observed`, `nll` and `tangent_error`. `predict(new_data, errors=...)`
  accepts new rows with or without the response. Resupply errors and
  correlations for the new data. Entirely exact training columns must
  stay exact. Set `return_latent=True` to obtain the full prediction report.
- `log_likelihoods` contains per-row joint and conditional values.
  `log_likelihood` is the sum of conditional log densities at the fitted
  parameters. `joint_log_likelihood` includes the predictor likelihood.
  `stats` contains scores, sample size `n`, response parameter count `k`,
  ML components and evidence terms when computed.
- `diagnostics` includes the solver message, scaled gradient, iteration count,
  boundary and curvature diagnostics, coefficient Jacobian rank at the observed
  inputs, tangent discrepancy, integration sample count and warnings.

### LaTeX equations

`result.latex()` returns the fitted mean equation as a Python string, including
the response name and equals sign. The string omits math delimiters so you can
paste it into an equation environment or pass it to Jupyter's `Math`.

```python
print(result.latex())            # Copy the LaTeX source
print(result.latex(error=True))  # Include coefficient uncertainties
```

With `error=True`, each free coefficient appears as **(estimate ± standard error)**
using the local standard error in `result.parameter_errors`. Shared coefficients
carry the same error wherever they appear. Fixed coefficients have no error
term. An unavailable standard error appears as `N/A`. Estimates and errors use
up to six significant digits.

Report intrinsic scatter and its uncertainty separately with
`result.intrinsic_scatter` and `result.scatter_error`.

In Jupyter, `Math` renders the LaTeX string as an equation.

```python
from IPython.display import Math, display

display(Math(result.latex(error=True)))
```

## Search archives, ranking and validation

`af.simplify(text)` performs symbolic simplification with fixed numbers.
`af.parameterize(text, tie=True)` returns a `Template` with `equation`,
`initial`, `complexity`, `original` and canonical `key`. Numeric literals
become adjustable coefficients except in exponents. Equal magnitudes share
a slot by default. Set `tie=False` for independent occurrences.
`af.deduplicate(strings)` picks simple representatives. `af.complexity(text)`
counts expression nodes before simplification. `Model.from_search` or
`af.fit(text, data, parameterize=True)` fits a raw numeric expression.

`af.EquationLibrary` accepts a list or labeled dictionary of expressions or
models. `EquationLibrary.from_pysr(source)` reads a single-output estimator,
table, CSV or compressed CSV. Required column `equation`, optional
`complexity` and `loss`. Identical source strings keep their first occurrence.
Representatives are chosen by original complexity, loss and row order.
The converter collapses scalar groups and certain redundant offsets, and
checks coefficient permutations for up to five slots. This is a heuristic
for template identity. It cannot establish global equivalence, domain
equivalence or parameter identifiability. Review `library.lineage` and call
`library.validate_templates(data)` before batch fitting. The latter checks
predictions at initialization, independently of loss metadata.

`fits = library.fit(data, **options)` returns fits keyed by ID. It retains
exceptions in `fits.failures`, or raises immediately with `strict=True`.
A shared bound applies only when all its predictors are present in the
candidate. Inspect each result's warnings before scientific selection.
`fits.rank(criterion)` excludes failed optimization and nonfinite scores by
default. `fits.pareto_front(criterion)` returns nondominated rows by complexity
and score. `fits.plot_pareto(criterion)` returns a Matplotlib axis.
The standalone `af.rank` and `af.pareto_front` accept dictionaries of results.

| Criterion | Default direction |
|---|---|
| `aic`, `bic`, `neg2log_evidence`, `symbolic` | minimize |
| `log_evidence` (alias `conditional_evidence`), `log_likelihood` | maximize |
| `nll`, `rmse`, `wrmse`, `intrinsic_scatter` | minimize |
| `cv_nll`, `cv_rmse`, `cv_wrmse` after validation | minimize |
| Function of one FitResult | minimize unless `maximize=True` |

Use `fits.rank("symbolic", penalty=0.2)` to add a complexity penalty.
`bias` and `coverage` are descriptive. Define a custom score if targeting
a particular value. A criterion can access all result attributes.

`result.cross_validate(folds=5, random_state=42)` fits each training sample
independently. Supply a label vector to reuse predefined folds. The
`CVResult` contains out-of-fold predictions, metrics and a dictionary of
training fits keyed by fold label. `fits.cross_validate(..., statistics=True)`
runs this for a batch and computes training evidence. Inspect
`fits.cv_failures`. Call `path = fits.calibrate()` to enumerate every distinct
complexity penalty interval and choose the one minimizing validation log loss.
The chosen interval is marked in `path.chosen`.
