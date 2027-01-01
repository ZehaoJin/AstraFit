<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/astrafit-header-dark.svg">
    <img src="docs/assets/astrafit-header.svg" width="520" alt="AstraFit — A Statistical Toolkit for Regression Analysis">
  </picture>
</p>

AstraFit is a Python package for errors-in-variables regression. Fit one continuous response to one or more predictors, accounting for measurement errors and intrinsic scatter. This guide follows a nonlinear fit from a CSV file to predictions for a new observation.

[Watch the walkthrough (MP4, 40 seconds)](docs/assets/astrafit-walkthrough.mp4) · [Try the notebook](examples/getting_started.ipynb) · [Download the CSV](examples/synthetic_data.csv)

### Contents

[Install](#install) · [Your first fit](#your-first-fit) · [Specify equations](#specify-equations) · [Load data](#load-data) · [Fitting](#fitting) · [Get fitting results](#get-fitting-results) · [Rate models](#rate-models) · [Resources](#resources) · [Citation](#citation)

## Install

Install AstraFit in a virtual environment with Python 3.10 or newer.

```sh
python -m pip install astrafit
```

- **GPU support.** For an NVIDIA GPU, follow the [CUDA setup instructions](docs/api.md#cpu-and-nvidia-cuda).
- **Example notebook.** Save the [notebook](examples/getting_started.ipynb) and [sample CSV](examples/synthetic_data.csv) in the same folder. Open the notebook in Jupyter with AstraFit and Matplotlib installed.
- **From source.** Run `python -m pip install .` from the root of a checkout or unpacked source distribution.

## Your first fit

The sample has 240 observations of a response $y$. One predictor is binary, one sets the shape of a peak, and one is a fraction. Can we recover the four coefficients and the intrinsic scatter from noisy measurements?

Run this block as a script or in one notebook cell. For offline use, save the [sample CSV](examples/synthetic_data.csv) in your working directory and replace the URL with `"synthetic_data.csv"`.

```python
import astrafit as af
import pandas as pd

url = "https://zehaojin.github.io/AstraFit/examples/synthetic_data.csv"
data = pd.read_csv(url)
equation = "(a + b*x_1) * exp(-c*x_2**2) + d*x_3"

result = af.fit(
    equation, data,
    constraints={"x_3": (0, 1)},
    bounds={"c": (0, None)},
    integration="quadrature",
)
print(result.summary())
```

Look for `converged = True`, an estimate of about **0.962** for $b$ and **0.110** for the intrinsic scatter. The [warning about `x_1`](#when-one-predictor-is-exact) asks you to check how the data were collected.

### Choose a fit for your data

- **Errors in both predictors and response?** Supply [measurement columns](#load-data) for each variable. Use separate lower and upper widths for asymmetric error bars.
- **Physical limits on a predictor?** [Constrain its true value](#restrict-true-predictors) even when a measurement falls outside the allowed range.
- **Scatter beyond the measurement errors?** Inspect the [intrinsic scatter estimate and its uncertainty](#get-fitting-results). For weak scatter, check [prior sensitivity](docs/scatter-priors.md).
- **Candidate equations from PySR?** Import them with `af.EquationLibrary.from_pysr(source)`, then [compare their predictions](#rate-models).

## Specify equations

Write the right-hand side of the relation as a Python string. The example fits four coefficients and estimates the intrinsic scatter in $y$.

```python
import astrafit as af

equation = "(a + b*x_1) * exp(-c*x_2**2) + d*x_3"
```

$$
y = (a + b x_1)\exp(-c x_2^2) + d x_3 + \epsilon,
\qquad \epsilon \sim \mathcal{N}(0,\sigma_{\mathrm{int}}^2).
$$

Here `x_1`, `x_2` and `x_3` are data columns. AstraFit infers `a`, `b`, `c` and `d` as coefficients. Leave $\epsilon$ out of the string because AstraFit estimates $\sigma_{\mathrm{int}}$ during fitting.

You can also use `af.simplify()` to reduce a longer expression to the same relation.

```python
raw = "(2*a + 2*b*x_1)/2 * exp(-c*x_2*x_2) + d*x_3"
print(af.simplify(raw))
```

### Use your own column names

Suppose your table has columns `mass`, `age` and `radius`. Pass the response name separately and declare the coefficients to catch spelling mistakes in the predictors.

```python
model = af.Model(
    "a + b*mass + c*age",
    target="radius",
    parameters=["a", "b", "c"],
    strict_names=True,
)
```

Calling `model.fit(catalog)` fits that equation to a table named `catalog`. For a list of candidate equations, see [importing a symbolic search](docs/domains.md#symbolic-equations-and-search-templates).

## Load data

The [sample CSV](examples/synthetic_data.csv) contains 240 observations [simulated](examples/generate_data.py) with an intrinsic scatter of 0.12. The [statistical model](docs/method.md#where-the-spread-comes-from) explains how uncertainty in a predictor also contributes to the spread in the measured response.

```python
import pandas as pd

data = pd.read_csv(
    "https://zehaojin.github.io/AstraFit/"
    "examples/synthetic_data.csv"
)
```

To work offline, save the CSV in your working directory and use `pd.read_csv("synthetic_data.csv")`. From the repository root, use `pd.read_csv("examples/synthetic_data.csv")`.

Here are the first three rows of the columns used in the fit, rounded to three decimals.

```text
y      y_std_minus y_std_plus x_1 x_2    x_2_std x_3   x_3_std_minus x_3_std_plus
0.999  0.100       0.050      0    1.672 0.084   0.416 0.050         0.112
3.079  0.100       0.050      1   -0.219 0.087   0.307 0.064         0.099
1.547  0.100       0.050      1   -1.031 0.074   0.251 0.065         0.103
```

| Variable | Measurement error | CSV columns |
|---|---|---|
| $y$ | Asymmetric | `y`, `y_std_minus`, `y_std_plus` |
| $x_1$ | None | `x_1` |
| $x_2$ | Symmetric | `x_2`, `x_2_std` |
| $x_3$ | Asymmetric | `x_3`, `x_3_std_minus`, `x_3_std_plus` |

AstraFit matches columns by name and ignores unrelated columns. Column order is flexible. The response defaults to `y`. Use `target="name"` in `af.fit()` to change it.

**Error bars can vary by observation and by variable**, including $y$. Give widths as nonnegative magnitudes in the variable’s units. Omit error columns for an exact variable.

For each data point, a complete `_std_minus` and `_std_plus` pair overrides `_std`. Leave both blank to use `_std`.

| `x_std` | `x_std_minus` | `x_std_plus` | Error used for this row |
|---:|---:|---:|---|
| 0.10 | 0.05 | 0.15 | Asymmetric (−0.05, +0.15) |
| 0.10 | blank | blank | Symmetric (±0.10) |
| 0.10 | 0 | 0 | Exact |
| 0.10 | 0.05 | blank | Error, incomplete pair |

You can also build a DataFrame with [`af.from_arrays(X, y)`](docs/api.md#inputs) or pass uncertainties directly to `af.fit()` with `errors=`.

### When one predictor is exact

In the sample, `x_1` is a binary predictor with no measurement error. The warning asks whether the **true values of `x_2` and `x_3`** have different joint distributions at the two settings of `x_1`. The default model assumes the same distribution for both. The simulation assigns `x_1` independently, so this assumption holds here.

Suppose `x` is noisy and `w` is exact. By default the model estimates the
distribution of true `x` without using `w`. If the two are correlated, this
can assign an apparent effect to `w` even when predictions look accurate.
For continuous predictors with a plausible joint Gaussian distribution,
try `af.fit("a+b*x+c*w", data, population="joint")`. Leave the uncertainty
of `w` at zero. Compare the coefficients and uncertainty with the default.
See [mixed predictors](docs/method.md#mixing-noisy-and-exact-predictors)
and [comparing equations](docs/comparison.md) for assumption checks.

## Fitting

```python
import torch

torch.set_num_threads(1)  # Optional for this small dataset
result = af.fit(
    equation,
    data,
    constraints={"x_3": (0, 1)},
    bounds={"c": (0, None)},
    integration="quadrature",
)
```

| Option | Effect in this fit |
|---|---|
| `constraints` | Restrict the **true predictor** to $0 \leq x_3 \leq 1$. A noisy measurement can fall outside that interval. |
| `bounds` | Restrict the **coefficient** to $c \geq 0$ so the exponential cannot grow as $x_2^2$ increases. |
| `integration="quadrature"` | Average the likelihood over plausible true inputs. The usual default, `"tangent"`, uses a local linear approximation. Gaps and Boolean domains select quadrature automatically. |

AstraFit fits the coefficients and intrinsic scatter together. PyTorch computes the likelihood and gradients. The default estimator is maximum a posteriori (MAP). Set `estimator="ml"` for maximum likelihood.

Fits use the CPU by default. With an NVIDIA GPU and CUDA-enabled PyTorch, pass [`device="cuda"`](docs/api.md#cpu-and-nvidia-cuda) to `af.fit()` or `models.fit()`. Both use double precision.

### Restrict true predictors

You can combine three rules in the original units of your predictors. Each possible set of true values must satisfy every rule.

| Rule | Example | Allowed true values |
|---|---|---|
| Inclusive limits or linear constraints | `constraints={"x_3": (0, 1)}` | $0 \leq x_3 \leq 1$ |
| Open gaps | `exclude={"x_3": [(0.4, 0.6)]}` | $x_3 \leq 0.4$ or $x_3 \geq 0.6$ |
| Boolean function | `domain=allowed` | $x_2^2 + x_3^2 \leq 1$ |

With this gap, an uncertain reading of 0.5 stays in the fit. An exact value of 0.5 raises an error. The two endpoints remain eligible.

This separate model combines all three rules. The notebook fit uses only the first rule and a coefficient bound.

```python
def allowed(x):
    return x["x_2"]**2 + x["x_3"]**2 <= 1

restricted = af.Model(
    equation,
    constraints={"x_3": (0, 1)},
    exclude={"x_3": [(0.4, 0.6)]},
    domain=allowed,
    bounds={"c": (0, None)},
)
```

Use the same keywords in `af.fit()` or generate the function in the [fit builder](website/README.md). It must return one Boolean per candidate point, on the same PyTorch device. For a complete fit with its own simulated data, run [physical_domain.py](examples/physical_domain.py). See the [domain guide](docs/domains.md#numerical-checks) for accuracy checks.

## Get fitting results

```python
print(result.summary())
```

In Jupyter, put `result.summary()` at the end of a cell for formatted tables. Check convergence and warnings before interpreting the results.

The estimated intrinsic scatter is **0.110 ± 0.015**, close to the simulated value of 0.120.

| Parameter | Simulated | Estimate | Local standard error |
|---|---:|---:|---:|
| $a$ | 1.500 | 1.502 | 0.034 |
| $b$ | 1.000 | 0.962 | 0.035 |
| $c$ | 0.800 | 0.842 | 0.037 |
| $d$ | 1.600 | 1.618 | 0.049 |
| $\sigma_{\mathrm{int}}$ | 0.120 | 0.110 | 0.015 |

When scatter is small compared with measurement noise, the default lognormal prior can pull the estimate upward. You can [compare priors](docs/api.md#scatter-and-prior-sensitivity) with `result.sensitivity(...)`. For [`scatter_prior="half_cauchy"`](docs/scatter-priors.md), set the scale with `scatter_median` in the units of $y$.

### When a fit needs a closer check

Review `af.FitWarning` and `result.summary()` before
interpreting coefficients. The summary distinguishes the fitted equation
from the maximum-likelihood estimates used for AIC and BIC.

Start by checking whether the optimizer converged. A failed attempt triggers a retry. If the summary still reports `converged = False`, review the starting values, parameter scales and bounds before interpreting any errors.

```python
print(result.converged)
for message in result.diagnostics["warnings"]:
    print(message)
```

A converged fit can still carry warnings about the model. The sample illustrates [one exact predictor](#when-one-predictor-is-exact). Here are other common checks.

- **Units and origin.** For a trend in calendar years, a default prior on
  the intercept refers to year zero. Center time on a meaningful date and
  set priors in those coordinates. [Check large MAP–ML shifts](docs/method.md#checking-prior-sensitivity).
- **Population shape.** Skewed noisy measurements can make a straight law
  look curved. Compare a [calibrated population](docs/observation.md#calibrated-predictor-mixtures)
  and check whether exact covariates help recover noisy predictors.
- **Nonlinear tangents.** Run `result.check_integration(integration="auto")`,
  inspect individual score changes and refit when necessary.

- **Weak scatter.** If external knowledge places 95% of the prior mass below
  0.2 response units, try `prior = af.calibrate_scatter(0.2, family="exponential")`
  and pass `**prior` to `af.fit`. Inspect `af.scatter_prior_mass(0.02, **prior)`.
  Compare [prior families](docs/scatter-priors.md) and posterior upper limits.
- **Narrow nonlinear peaks.** For a single noisy predictor with symmetric
  errors and unrestricted support, add [`integration="adaptive"`](docs/adaptive.md).
  For several noisy predictors try `checked = result.refine_integration()`
  on training data. Inspect the [accuracy checks](docs/method.md#refitting-on-doubled-grids).
- **Competing solutions.** Try `result.sample_posterior(sampler="multimodal")`
  after MAP. Supply plausible alternatives with `mode_starts` and inspect
  [chain occupancy and switches](docs/sampling.md) before using intervals.

### Use the fitted result

| Result | Python |
|---|---|
| Convergence and warnings | `result.converged`, `result.diagnostics["warnings"]` |
| Integration accuracy at the fitted parameters | `result.check_integration(samples=2048, seeds=(41, 73))` |
| Coefficients and errors | `result.coefficients`, `result.parameter_errors` |
| Intrinsic scatter and its error | `result.intrinsic_scatter`, `result.scatter_error` |
| Standard errors and covariance | `result.standard_errors`, `result.covariance` |
| Estimated true predictors | `result.latent_means`, `result.latent_sd` |
| Predicted mean response | `result.predictions["true_mean"]` |
| Fitted equation in [LaTeX](docs/api.md#latex-equations) | `result.latex()`, `result.latex(error=True)` |
| Fit statistics | `result.stats` |

The [notebook](examples/getting_started.ipynb) plots the predicted mean against `data["y_true"]`, the simulated response before measurement noise. AstraFit ignores that column during fitting.

### Predict a new observation

Supply the new predictor measurements and their uncertainties. The example uses the same binary setting, symmetric error on `x_2` and asymmetric error on `x_3` as the fit.

```python
new = {"x_1": [1], "x_2": [0.5], "x_3": [0.4]}
forecast = result.predict(new, errors={"x_2": 0.07, "x_3": (0.05, 0.10)})
print(forecast[["true_mean", "measured_mean", "measured_sd"]])
```

| True mean | Measured mean | Measured SD |
|---:|---:|---:|
| 2.717 | 2.717 | 0.201 |

Here `true_mean` averages the equation over plausible true predictors. The reported `measured_sd` includes intrinsic scatter and predictor uncertainty. Supply an error for `y` as well to include measurement noise from a future observation. For intervals that also include coefficient uncertainty, see [posterior prediction](docs/sampling.md#draw-summaries-and-predictions).

## Rate models

Compare the exponential relation with a quadratic alternative. Three-fold cross-validation tests both equations on the same held-out rows.

```python
models = af.EquationLibrary({
    "exponential": equation,
    "quadratic": "a + b*x_1 - c*x_2**2 + d*x_3",
})
fits = models.fit(
    data,
    constraints={"x_3": (0, 1)},
    bounds={"c": (0, None)},
    integration="quadrature",
)
fits.cross_validate(folds=3)
print(fits.failures, fits.cv_failures)
table = fits.rank("cv_rmse")
print(table[["id", "cv_rmse", "cv_nll", "bic", "integration_method", "warnings"]])
print(table.attrs["omitted"])
```

| Equation | Held-out RMSE | Held-out mean NLL | BIC |
|---|---:|---:|---:|
| Exponential | 0.196 | −0.210 | −84.630 |
| Quadratic | 0.444 | 0.591 | 290.526 |

The exponential model has the lower root mean squared error (RMSE) on held-out rows, **0.196 versus 0.444**. Mean negative log likelihood (NLL) also uses held-out rows. The Bayesian information criterion (BIC) uses the full sample. Lower values are better for all three.

When importing symbolic searches, check whether the search learned
exponents on the same data. For positive bases, use
`af.EquationLibrary.from_pysr(source, refit_exponents=True)` to refit
fractional literal powers jointly. See the [search and comparison guide](docs/comparison.md#check-templates-and-score-direction)
for integer powers, support and validation inside training folds.

Use a [custom score](docs/api.md#search-archives-ranking-and-validation) to penalize complexity, or inspect the Pareto front to see which models offer the best scores at different complexities.

```python
fits.rank(lambda r: r.stats["cv_nll"] + 0.01 * r.complexity)
fits.pareto_front("bic")
```

## Resources

- [Example notebook](examples/getting_started.ipynb) · [Synthetic data](examples/synthetic_data.csv) · [Generation script](examples/generate_data.py)
- [API guide](docs/api.md) covers inputs, priors, fixed coefficients, linear constraints, predictions and ranking criteria.
- [AI agent guide](https://zehaojin.github.io/AstraFit/for-agents/) includes the AstraFit skill, Markdown API reference and a runnable example.
- [Statistical method](docs/method.md) explains the likelihood, numerical integration, uncertainty estimates and limitations.
- [Quickstart](examples/quickstart.py) and [PySR workflow](examples/search.py) are runnable scripts.
- [Offline fit builder](website/README.md) generates Python for your equation, exclusions and Boolean rules.
- [Physical domains](docs/domains.md#physical-support-for-true-predictors) covers linear constraints, gaps, custom functions and numerical checks.

<details>
<summary>More guides and benchmark results</summary>

- [Uncertainty intervals](docs/sampling.md) explains bootstrap refits and posterior prediction. The default sampler updates free intrinsic scatter after each joint proposal. Inspect R-hat and both effective sample sizes before using intervals.
- [Observational data](docs/observation.md) covers upper and lower limits, robust scatter and Gaussian mixtures.
- [Comparing equations](docs/comparison.md) covers parallel fits, checkpoints, nested validation and selection stability. [Equation domains](docs/domains.md) explains when simplification is safe.
- [Benchmark results for 1.4.2](benchmarks/README.md) · [Simulation design](docs/validation.md) · [Interval coverage](docs/extended.md) · [Scatter priors](docs/scatter-priors.md) · [Release notes](CHANGELOG.md)

</details>

<details>
<summary>Import equations from PySR</summary>

`af.EquationLibrary.from_pysr(search)` accepts a PySR estimator, DataFrame, CSV or compressed CSV. Importing a saved table requires no Julia installation. Run `validate_templates(data)` on the imported library to check that simplified equations reproduce the original predictions.

</details>

<details>
<summary>Assumptions and limitations</summary>

- Missing indexed predictors such as `x3` and `x_3` raise an error. To check custom names, declare the coefficients with `parameters=["a", "b", "c", "d"]` and set `strict_names=True`.
- AstraFit fits one continuous response. The default maximum a posteriori
  (MAP) fit uses priors. Choose scales appropriate to your units.
- The default predictor population is Gaussian before truncation. Measurement errors
  are independent across rows. Asymmetric errors use a split-normal likelihood.
  Correlated measurements must both have symmetric errors.
- Local standard errors come from the inverse Hessian and can be unavailable
  at a boundary or when curvature is singular.
- Plug-in predictive standard deviations include predictor uncertainty, intrinsic
  scatter and supplied response noise. They exclude parameter and model
  selection uncertainty.
- For models using different predictors, use conditional scores or held-out
  predictions. Cross-validation here tests fixed equations. To assess discovery,
  use `nested_validate` with a training-only discovery callback or reserve a test set.

</details>

<details>
<summary>Run the tests and examples</summary>

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python examples/quickstart.py
python examples/search.py
python examples/physical_domain.py
```

</details>

## Citation

If you use AstraFit in research, please cite the version you used. GitHub’s **Cite this repository** button uses the metadata in [CITATION.cff](CITATION.cff).

AstraFit is available under the [MIT license](LICENSE).

[Back to contents](#contents)
