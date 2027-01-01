# AstraFit 1.4.2 API guide

Import the public API with `import astrafit as af`. Choose an entry point based on what you already have.

| Starting point | Call | Result |
|---|---|---|
| Arrays and error bars | [`af.from_arrays(X, y)`](#inputs) | A table ready to fit |
| A table and an equation | [`af.fit(equation, data)`](#specify-and-fit-an-equation) | Coefficients, scatter and diagnostics |
| A reusable specification | [`af.Model(equation)`](#specify-and-fit-an-equation) | A model you can fit to several datasets |
| Multiple equations or a PySR archive | [`af.EquationLibrary`](#search-archives-ranking-and-validation) | A collection you can fit and rank |
| An existing fit | [`result.predict(new_data)`](#results) | Predictions for new observations |

For a complete example, run [your first fit](../GUIDE.md#your-first-fit).

## Inputs

`af.from_arrays(X, y, *, X_err=None, y_err=None, names=None, target="y")`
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

AstraFit also accepts a DataFrame or a mapping of columns directly. Here the catalog reports two measurements in each row, with nonstandard names for their uncertainties.

```python
import astrafit as af

catalog = {
    "mass": [1.2, 1.8, 2.3, 3.0, 3.6, 4.1],
    "radius": [2.0, 2.4, 3.1, 3.3, 4.2, 4.3],
    "dm": [0.1, 0.2, 0.1, 0.1, 0.2, 0.2],
    "dr": [0.2, 0.1, 0.2, 0.1, 0.2, 0.1],
}
result = af.fit(
    "a + b*mass", catalog, target="radius",
    errors={"mass": "dm", "radius": "dr"},
)
print(result.summary())
```

Here `dm` is in mass units and `dr` is in radius units. The fitted slope is about 0.82. With only six observations, the summary warns that intrinsic scatter is hard to resolve and the maximum likelihood solution is near a boundary. Check [prior sensitivity](scatter-priors.md) before using the scatter estimate.

AstraFit records likely unused error headers such as `x_err` and `sigma_x` in
`result.diagnostics["warnings"]`. Map them explicitly, for example
`errors={"x": "x_err"}`. It never guesses the intended error scale. Asymmetric
widths describe true minus measured residuals under the two-piece model.
Check the catalog convention before using quoted percentiles as widths.

AstraFit resolves uncertainties independently in each row.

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

`af.Model(equation, *, target="y", parameters=None, strict_names=False, initial=None, fixed=None,
bounds=None, priors=None, constraints=None, exclude=None, domain=None, complexity=None)` creates an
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
  indexed predictors such as `x3` and `x_3` which raise an error. Explicitly
  declare such a name to use it as a coefficient. With `strict_names=True`
  on Model or fit, every symbol must be a column or a declared parameter.
- Use `fixed={"b": 1.0}` for fixed coefficients and `bounds={"a": (0, None)}`
  for optimization limits. Use a single name in several places to share
  a coefficient. A vector of starting values follows free-parameter order.
  A dictionary such as `initial={"a": 1.5}` avoids any ordering assumption.
- Use `constraints={"bt": (0, 1)}`, a single `af.Bound` or a list of them.
  Example: `af.Bound({"bulge": 1, "total": -1}, upper=0)`.
  `af.LowerBound(weights, limit)` and `af.UpperBound(weights, limit)`
  are convenience constructors. Combine opposite bounds into one interval.
  Active contrasts must be linearly independent after conditioning on exact
  coordinates. A noisy reading may lie outside these limits. An exact
  value must be compatible with the constraints.
- `exclude={"x": [(None, -1), (0.4, 0.6)]}` removes open intervals in
  physical predictor units. Endpoints remain eligible. The same mapping
  works on a model, a fit or an equation library.
- `domain=physical_domain` takes a trusted function on a dictionary of
  predictor tensors and returns a Boolean tensor with the same shape and
  device as one predictor. Use only equation predictors and fixed constants.
  All three rules intersect. The [domain guide](domains.md) shows
  how to enter them in the [fit builder](../website/README.md) or in Python.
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
| `device` | `"cpu"` | CPU, the current NVIDIA GPU (`"cuda"`) or a visible GPU index (`"cuda:0"`) |
| `estimator` | `"map"` | Posterior mode, or `"ml"` for maximum likelihood |
| `population` | `"full"` | Learn correlations among noisy predictors, use `"diagonal"` for independent ones, `"joint"` to include exact covariates, or a fixed mixture |
| `reference` | `{}` | Predictor name to (location, scale) for population priors |
| `eta` | 2 | LKJ shape, greater than one |
| `scatter_median` | 0.4 | Positive prior median in response units |
| `scatter_log_sd` | 1 | Positive prior SD of natural-log scatter |
| `prefit` | True | Initialize coefficients by bounded least squares on feasible inputs |
| `max_iter`, `starts` | 600, 1 | Iteration limit and number of starts |
| `fixed_scatter`, `scatter_prior` | None | Known scatter or a prior (`"lognormal"`, `"exponential"`, `"half_normal"`, `"half_cauchy"`, or `af.Prior`) |
| `robust` | None | Contamination probability and width ratio |
| `censoring` | None | Event labels or column name |
| `integration` | `"tangent"` | Local linearization, direct `"quadrature"` or deterministic `"normal_grid"` or `"adaptive"` for one noisy predictor with symmetric errors and unrestricted support. With exclude or domain, quadrature is selected automatically and explicit tangent is rejected |
| `samples`, `seed` | 512, 42 | Sobol sample count (power of two) and scrambling seed |
| `statistics` | True | Fit auxiliary models for comparison criteria |
| `cv` | None | Number of folds or explicit fold labels |
| `errors`, `correlations`, `covariance` | None | Optional measurement specification |

With noisy and exact predictors together, inspect
`result.diagnostics["population_columns"]` and
`result.diagnostics["exact_covariates"]`. Use `population="joint"` to
include the latter in the learned Gaussian population. This needs at
least one noisy predictor. Exact values still have zero measurement
error and must remain exact when predicting. Review the
[mixed predictor assumptions](method.md#mixing-noisy-and-exact-predictors).

## CPU and NVIDIA CUDA

Existing calls run on CPU. No GPU runtime is required for CPU use. For an
NVIDIA GPU, install a CUDA-enabled build of PyTorch appropriate for your
driver in the target environment. Check `torch.cuda.is_available()` there.
The same AstraFit package supports both devices.

```python
import torch

print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

If this prints `False`, keep `device="cpu"` while you check your PyTorch installation. If it prints `True`, use `device="cuda"` for the current GPU or choose an index as below. Run the example from a source checkout or save the [sample CSV](../examples/synthetic_data.csv) under `examples/`.

```python
import astrafit as af
import pandas as pd

data = pd.read_csv("examples/synthetic_data.csv")
result = af.fit(
    "(a + b*x_1) * exp(-c*x_2**2) + d*x_3", data,
    constraints={"x_3": (0, 1)}, bounds={"c": (0, None)},
    integration="quadrature", device="cuda:0",
)
print(result.device, result.intrinsic_scatter, result.scatter_error)
```

Pass `device` to `af.fit`, `af.general_fit`, `model.fit`, `model.cross_validate`,
`library.fit` or `library.nested_validate`. The index is relative to the devices
visible to PyTorch. `"cuda"` resolves to the current GPU at fit time. Check
`result.device` or `result.diagnostics["device"]` for the resolved string.
Unsupported devices, unavailable CUDA and invalid indices raise an error.
AstraFit never silently falls back to CPU.

Predictions, integration checks, sensitivity refits, bootstrap fits, posterior
likelihoods and validation folds inherit the fit device. Return tables remain
ordinary pandas objects. Write custom priors using differentiable operations on
the supplied tensor. Use `a.new_tensor(...)` for constants that must share
its dtype and device. Keep `n_jobs=1` initially. Concurrent candidate fits
share the requested GPU and increase peak memory. Checkpoints are keyed by
resolved device. An existing CPU fit will be refitted when requesting CUDA.

Run `python examples/quickstart.py --device cuda` for model comparison.
Follow the [benchmark setup](../benchmarks/README.md) and
[device comparison](method.md#device-execution) to measure elapsed time
and numerical agreement on your hardware.

## Results

A fit may converge and still depend strongly on modeling choices. Read
`print(result.summary())` and `result.diagnostics["warnings"]`. A public
fit can also emit `af.FitWarning` (a subclass of `UserWarning`) for large
MAP–ML differences, pronounced skewness in noisy measurements, fixed
search powers, omitted exact covariates or a nonlinear tangent.
Repeated Python warnings can be grouped or filtered. The result retains
the details, including on checkpoint restore.

- Use `result.summary()` as the last expression in a Jupyter cell to display
  the fitted equation, parameter estimates, local standard errors and fit
  statistics. Use `print(result.summary())` for plain text in scripts.
- `coefficients` and `parameter_errors` are dictionaries. `intrinsic_scatter`, `scatter_error`,
  `fitted_equation` and `complexity` are scalar attributes.
- `ml_coefficients` and `ml_intrinsic_scatter` give the ML estimates used
  for AIC and BIC, or `None` when unavailable. For a MAP fit these can differ
  from the displayed equation and scatter. Check `map_ml_disagreement` in
  `diagnostics`, the signed `map_ml_shifts` in local MAP standard errors and
  the joint `ml_log_likelihood_gain` in nats. The flag is `None` without a
  usable comparison, including when `statistics=False`.
  See [checking prior sensitivity](method.md#checking-prior-sensitivity).
- `covariance` is a labeled DataFrame for free coefficients and physical
  scatter, including cross-terms. `standard_errors` is its square-root diagonal.
  `coordinates` and `hessian` use internal optimization coordinates described in
  [the methods](method.md). Fixed coefficients have no uncertainty row.
- `population_mean` and `population_covariance` describe the Gaussian
  population before truncation. `latent_means` and `latent_sd` describe each
  row conditional on predictor measurements alone.
- `predictions` includes `true_mean`, `measured_mean`, `measured_sd`,
  `observed`, `nll`, `tangent_error`, `response_ess` and `moment_risk`.
  A zero response count means the check did not apply. Inspect low positive
  counts, possible divergent moments and any `grid_tail_risk` flag. `predict(new_data, errors=...)`
  accepts new rows with or without the response. Resupply errors and
  correlations for the new data. Entirely exact training columns must
  stay exact. Set `return_latent=True` to obtain the full prediction report.
- `log_likelihoods` contains per-row joint and conditional values.
  `log_likelihood` is the sum of conditional log densities at the fitted
  parameters. `joint_log_likelihood` includes the predictor likelihood.
  `stats` contains scores, sample size `n`, response parameter count `k`,
  ML components and evidence terms when computed.
- `diagnostics` includes the solver message, scaled gradient, iteration count,
  boundary and curvature diagnostics, coefficient Jacobian rank at fitted
  latent means or supported anchors, tangent discrepancy, integration sample count and warnings.
  For restricted fits, inspect `support_strata`, `min_log_allowed_mass`,
  `min_effective_samples` and `min_population_effective_samples` when available.
  See [numerical checks](domains.md#numerical-checks) for how to interpret these values.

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
`af.parameterize(text, tie=True, refit_exponents=False)` returns a `Template`
with `equation`, `initial`, `complexity`, `original`, `fixed_exponents`,
`refitted_exponents` and canonical `key`. Nonzero numeric literals become
adjustable coefficients outside exponents by default. Literal zero stays fixed.
Use named coefficients for an adjustable integer exponent or an initial value of zero.
For `(2*x)**2` the amplitude remains a square. Equal magnitudes share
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

If a search estimated a fractional power from these rows, consider
`af.EquationLibrary.from_pysr(source, refit_exponents=True)`. This option
also works in `af.parameterize`, `af.deduplicate`, `Model.from_search` and
`af.fit(..., parameterize=True)`. It frees noninteger literal powers on
predictor expressions. Provide a positive base and inspect the lineage.
Refitting a power cannot account for the rest of a search. Repeat discovery
inside training folds for performance estimates. See the
[worked example](comparison.md#check-templates-and-score-direction).

`fits = library.fit(data, **options)` returns fits keyed by ID. It retains
exceptions in `fits.failures`, or raises immediately with `strict=True`.
A shared bound applies only when all its predictors are present in the
candidate. Inspect each result's warnings before scientific selection.
`fits.rank(criterion)` excludes failed optimization and nonfinite scores by
default. `fits.pareto_front(criterion)` returns nondominated rows by complexity
and score. `fits.plot_pareto(criterion)` returns a Matplotlib axis.
The standalone `af.rank` and `af.pareto_front` accept dictionaries of results.

`estimator` labels the displayed equation. `score_basis` distinguishes ML,
Laplace, cross-validation, custom and fitted-parameter scores. Check
`population`, `skewed_predictors`, `integration_method`,
`recommended_integration`, `map_ml_disagreement`, `fixed_exponents` and
`refitted_exponents` for each candidate. Each row carries its own `warnings`
tuple and `n_warnings`. Use `table.attrs["omitted"]` for IDs and reasons
behind `n_omitted`. With `include_failed=True`, unconverged fits or
unavailable scores can appear, while exceptions without a result remain
in `fits.failures`. For cross-validation, inspect the individual training
fits as well. Row diagnostics describe the full-data fit.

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

## Scatter and prior sensitivity

Use `fixed_scatter=0.12` to remove scatter from the free parameters.
Zero is supported with positive response uncertainties on every row,
including split errors. Forecasts without observed responses also support
zero widths. Fixed scatter has zero `scatter_error` and no covariance row.

Pass no prior or `scatter_prior="lognormal"`
for the default lognormal. With `scatter_prior="half_cauchy"`, the physical
scale equals `scatter_median`, and `scatter_log_sd` must be left at its default.
The resolved family is in `result.diagnostics["scatter_prior"]`. See the
[prior guide](scatter-priors.md) for help choosing a scale.

Set `prior = af.calibrate_scatter(0.2, probability=0.95, family="half_normal")`
to place 95% of prior mass below 0.2 response units. Use the resulting
keywords with `af.fit(equation, data, **prior)` or in `result.sensitivity`.
Inspect the mass below any nonnegative value with
`af.scatter_prior_mass(0.02, **prior)`. The built-in physical median appears
in `result.diagnostics["scatter_prior_median"]`. Only lognormal allows a
nondefault `scatter_log_sd`. Choose the scale independently of the sample.

With free scatter, the likelihood can diverge near zero when an equation
passes exactly through every detection with zero-width errors on both the
predictors and response. A numerical check for such interpolation respects
coefficient bounds and excludes censored rows. It also checks for zero
propagated predictor error in affine and tangent fits. If it finds a match, ML and
fits with a named exponential, half-normal or half-Cauchy prior raise `ValueError`. Lognormal MAP can still fit,
and returns `NaN` for AIC and BIC. This conservative check also applies in
each training fold and bootstrap refit. It cannot certify posterior
propriety for arbitrary nonlinear equations or user-defined priors.

Use `scatter_prior=af.Prior(logpdf)` for a normalized prior on positive
physical scatter. By default the prior is lognormal. A custom prior replaces
that density, with `scatter_median` retained for initialization and numerical limits.

```python
table = result.sensitivity({
    "smaller scale": {"scatter_median": 0.1},
    "wider": {"scatter_prior": "lognormal", "scatter_log_sd": 2.0},
    "likelihood": {"estimator": "ml"},
})
print(table[["converged", "intrinsic_scatter", "delta_scatter", "nll"]])
```

Each row refits the same observations from scratch without auxiliary
statistics. Compare coefficients and scatter across scientifically
plausible choices. In-sample NLL alone cannot calibrate a prior.

## Inference and diagnostics

`result.diagnostics["predictor_skewness"]` maps each noisy training column
to its standardized third central moment, or `None` for a constant column.
For at least 20 rows the screening threshold is the larger of 0.75 and
`3*sqrt(6/n)` in absolute value. `skewed_predictors` lists columns meeting
this threshold under an unrestricted fitted Gaussian population. This
heuristic uses observed measurements. Selection, measurement errors and
outliers can affect it. It cannot identify the latent distribution or
rule out a symmetric mixture. Compare `result.sensitivity({"external":
{"population": mixture}})` with a [calibrated alternative](observation.md#calibrated-predictor-mixtures)
before attributing curvature to a physical effect.

Set `starts=3` for additional seeded optimizer starts, including auxiliary
fits. The solver prefers converged starts and minimizes the same objective
among them. Extra starts cannot guarantee a global optimum. Review
`diagnostics["message"]` and compare parameter values under different seeds.
Inspect `start_solutions`, `start_disagreement` and `sign_aliases` before
trusting one optimum. A chain can stay near a single sign even when there
is another equally plausible solution. Review `noise_scale` and
`scatter_prior_mass_below_noise` when scatter is hard to resolve.
`weak_scatter` screens the fitted scatter against this noise and
`scatter_variance_resolution`, an approximate variance threshold.
Both are unavailable for fixed scatter or undefined predictive variance.
This warning alone cannot establish a detection or rule one out.

For nonlinear equations, check `integration_method`, `low_response_rows`,
`grid_tail_risk_rows` and `moment_risk_rows`. A stable log likelihood alone
cannot establish that a predictive mean or variance exists. Use a justified
physical restriction or report quantiles when moments are questionable.

- `result.plot_residuals()` plots in-sample residuals in measured SD units.
- `result.check_integration(samples=1024, seeds=(42, 73))` compares direct
  integration with the original conditional predictions at fixed parameters.
  The default remains `"quadrature"`. An explicit `integration="auto"` check
  chooses adaptive integration for a nonlinear fit with one unrestricted
  population coordinate and symmetric predictor errors, otherwise quadrature.
  With `"auto"` and no explicit sample count, the check doubles the fit's
  sample count and rounds up to the next valid power of two.
  Extra exact coordinates modeled with `population="joint"` count toward
  that dimension. See `diagnostics["recommended_integration"]` and
  `checks.attrs["integration"]` on the returned table. The fit itself remains unchanged.
  For one unrestricted population coordinate and symmetric predictor errors,
  use `result.check_integration(integration="normal_grid", samples=2048)`
  to compare with a deterministic Gaussian grid. Use powers of two from 64.
  Inspect mean and worst-row changes. Zero samples indicates an analytic
  calculation. Use `sensitivity` to compare refits with different grids.
  Use [`integration="adaptive"`](adaptive.md) for a deterministic comparison
  that subdivides the response integral and flags unresolved rows.
- `checked = result.refine_integration(max_samples=8192, tolerance=0.05, total_tolerance=0.5)`
  refits tangent or quadrature training fits on [doubled Sobol grids](method.md#refitting-on-doubled-grids).
  Inspect `checked.diagnostics["integration_refinement"]`.
- `result.bootstrap(500, seed=42)` and `result.sample_posterior(1000, warmup=500, chains=4, seed=42)`
  return `af.Draws`. Review `diagnostics` before interpreting `intervals()`
  or `predictive_interval(new, errors=...)`. Posterior sampling accepts
  `sampler="blocked"` (default), `"mixed"`, `"random_walk"` or `"multimodal"`.
  For the latter, optional `mode_starts=[{"a": -1}, {"a": 1}]` seeds a search
  over competing values of a free coefficient. Inspect mode occupancy per chain.
  `draws.scatter_upper_limit(level=0.95)` reports a posterior quantile for
  intrinsic scatter. See the [sampling guide](sampling.md).

## Observational extensions

Use `censoring="status"` for measured response thresholds, `robust=(0.05, 5)`
for Gaussian contamination of the intrinsic residuals, or
`population=af.GaussianMixture(names, weights, means, covariances)` to
supply a calibrated predictor distribution. The [observational guide](observation.md)
defines the event labels, supported combinations and scientific assumptions.

## Reproducible equation comparison

Use `results.rank("bic", comparison="structural")` for matched inputs.
The default `"auto"` warns about different measurements. Use
`comparison="predictive"` for a deliberate change of available features
and check held-out performance. Joint and predictor log scores always
require matching inputs. For imported PySR candidates, supply a
`discover` callback to nested validation or set `archive_independent=True`
only for an independently obtained archive.

Use `library.fit(data, n_jobs=4, checkpoint="cache", resume=True)` to
parallelize fits and reuse validated local JSON entries. The
[comparison guide](comparison.md) describes failure handling, provenance
and `library.nested_validate`. The latter returns `af.NestedResult`
with outer predictions, training fits, selections, stability and tuning
history. Supplying a penalty grid repeats discovery on inner training
splits. Check `search_archive` and `lineage` for imported PySR candidates.

The [domain guide](domains.md) explains when simplification keeps original
operations. Inspect `diagnostics["coefficient_condition"]`, the singular
value ratio of the column-normalized coefficient Jacobian at fitted latent
means (supported anchors for disconnected support). Above one million or at rank deficiency, `weak_direction` gives
a local perturbation of free coefficients with small first-order change
in the mean, scaled to maximum absolute entry one. Its sign is arbitrary.
For multiple weak directions it shows only one. A finite small ratio
cannot prove global identifiability, and priors may hide a likelihood ridge.
