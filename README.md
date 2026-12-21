<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/astrafit-header-dark.svg">
    <img src="docs/assets/astrafit-header.svg" width="520" alt="AstraFit — A Statistical Toolkit for Regression Analysis">
  </picture>
</p>

AstraFit is a general-purpose statistical toolkit for fitting and comparing **multivariable nonlinear** relations in the presence of **heterogeneous and asymmetric measurement uncertainties**, **intrinsic scatter** and **physical constraints** on latent quantities.

**[Open the example notebook](examples/getting_started.ipynb)** · [API guide](docs/api.md) · [Statistical method](docs/method.md)

### Contents
[Walkthrough](#walkthrough) · [Install](#install) · [Fit the example](#fit-the-example) · [Measurement errors](#measurement-errors) · [Results](#results) · [Compare models](#compare-models) · [Resources](#resources) · [Citation](#citation-and-license)

## Walkthrough

**[▶ Watch with narration and captions (2:37, MP4)](docs/assets/astrafit-walkthrough.mp4?raw=true)** · [Timestamped transcript](docs/walkthrough.md)

Follow one measurement through the fit, see how AstraFit estimates intrinsic scatter,
then test two equations on held-out data. The silent animation below shows the full walkthrough.

<p align="center">
  <a href="docs/assets/astrafit-walkthrough.mp4?raw=true">
    <img src="docs/assets/astrafit-walkthrough.gif" width="720" alt="AstraFit walkthrough showing measurement errors, physical constraints, weighted integration, optimization and model comparison. Open the narrated video.">
  </a>
</p>

## Install

Use Python 3.10 or newer. From the repository root, install AstraFit and open the notebook.

```sh
python -m pip install -e ".[plot]" jupyterlab
python -m jupyterlab examples/getting_started.ipynb
```

For the library alone, run `python -m pip install .`. AstraFit runs on the CPU
using double-precision PyTorch, NumPy, SciPy, pandas and SymPy.

## Fit the example

The [simulation](examples/generate_data.py) generates 240 rows with intrinsic
scatter $\sigma_{\mathrm{int}} = 0.12$, then adds measurement noise. Can the fit recover 0.12?

$$
y = (a + b x_1)\exp(-c x_2^2) + d x_3 + \epsilon,
\qquad \epsilon \sim \mathcal{N}(0,\sigma_{\mathrm{int}}^2).
$$

| Variable | Measurement | Columns in the [CSV](examples/synthetic_data.csv) |
|---|---|---|
| $y$ | Asymmetric | `y`, `y_std_minus`, `y_std_plus` |
| $x_1$ | Exact | `x_1` |
| $x_2$ | Symmetric | `x_2`, `x_2_std` |
| $x_3$ | Asymmetric | `x_3`, `x_3_std_minus`, `x_3_std_plus` |

Run this example from the repository root. The [notebook](examples/getting_started.ipynb)
loads the same CSV from inside `examples/`.

```python
import pandas as pd
import torch
import astrafit as af

torch.set_num_threads(1)  # Optional for this small example
data = pd.read_csv("examples/synthetic_data.csv")
print(data.head())

equation = "(a + b*x_1) * exp(-c*x_2**2) + d*x_3"
result = af.fit(
    equation,
    data,
    constraints={"x_3": (0, 1)},
    bounds={"c": (0, None)},
    integration="quadrature",
)
print(result.summary())
```

- **`constraints`** sets the range of a true predictor. A noisy reading can
  exceed 1 while the true fraction stays between 0 and 1.
- **`bounds`** sets limits on the coefficients. Here $c \geq 0$ keeps the exponential
  from growing as $|x_2|$ increases.
- **`integration="quadrature"`** evaluates the nonlinear relation at plausible
  true inputs and averages their contributions to the likelihood. The default
  `"tangent"` uses a local linear approximation.

## Measurement errors

AstraFit matches columns by name and ignores unrelated columns. The order is
flexible. The response defaults to `y`. Use `target="name"` to change it.
Equation symbols matching columns are predictors. Other symbols are usually
free coefficients. Specify `parameters=["a", "b", "c", "d"]` to catch typos.

Each row can use different error bars for each variable, including the response.
Give the widths as positive magnitudes in the variable’s units. Use zero for an exact value.

| `x_std` | `x_std_minus` | `x_std_plus` | Error used for this row |
|---:|---:|---:|---|
| 0.10 | blank | blank | Symmetric, ±0.10 |
| 0.10 | 0.05 | 0.15 | Asymmetric, −0.05 and +0.15 |
| 0.10 | 0 | 0 | Exact |
| 0.10 | 0.05 | blank | Error, incomplete pair |

A complete pair takes precedence over `x_std` for that row. Omit all error
columns for an exact variable. Unknown uncertainties and upper limits require
separate treatment. You can also [build a DataFrame from arrays](docs/api.md#inputs)
with `af.from_arrays(X, y)` or pass uncertainties directly to `af.fit` with `errors=`.

## Results

The example recovers an **intrinsic scatter of 0.110 ± 0.015**, close to the
simulated 0.120. Values below are rounded to three decimal places.

| Parameter | Simulated | Estimate | Local standard error |
|---|---:|---:|---:|
| $a$ | 1.500 | 1.502 | 0.034 |
| $b$ | 1.000 | 0.962 | 0.035 |
| $c$ | 0.800 | 0.842 | 0.037 |
| $d$ | 1.600 | 1.618 | 0.049 |
| $\sigma_{\mathrm{int}}$ | 0.120 | 0.110 | 0.015 |

In Jupyter, end a cell with `result.summary()` to display formatted tables.
Check convergence and warnings before interpreting the estimates.

| What you need | How to get it |
|---|---|
| Convergence and warnings | `result.converged`, `result.diagnostics["warnings"]` |
| Coefficients and errors | `result.coefficients`, `result.parameter_errors` |
| Intrinsic scatter and its error | `result.intrinsic_scatter`, `result.scatter_error` |
| Parameter covariance | `result.covariance` |
| Estimated true predictors | `result.latent_means`, `result.latent_sd` |
| Predicted mean response | `result.predictions["true_mean"]` |
| Equation in [LaTeX](docs/api.md#latex-equations) | `result.latex()`, `result.latex(error=True)` |
| Fit statistics | `result.stats` |

The notebook plots the predicted mean against `data["y_true"]`. The simulation
saves this reference before adding measurement noise. AstraFit ignores it
during fitting.

For new observations, supply their own measurement errors.

```python
new = {"x_1": [1], "x_2": [0.5], "x_3": [0.4]}
forecast = result.predict(new, errors={"x_2": 0.07, "x_3": (0.05, 0.10)})
print(forecast[["true_mean", "measured_mean", "measured_sd"]])
```

## Compare models

Which equation predicts new measurements more accurately? Fit both models
on the same three training splits. Each row serves as a test case once.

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
print(fits.rank("cv_rmse")[["id", "cv_rmse", "cv_nll", "bic"]])
```

| Equation | Held-out RMSE | Held-out mean NLL | BIC |
|---|---:|---:|---:|
| Exponential | 0.196 | −0.210 | −84.630 |
| Quadratic | 0.444 | 0.591 | 290.526 |

Lower is better for all three scores. Root mean squared error (RMSE) and
negative log likelihood (NLL) use held-out measurements. The Bayesian
information criterion (BIC) uses the full sample.

You can also [rank by a custom score](docs/api.md#search-archives-ranking-and-validation)
or examine the trade-off between fit quality and complexity.

```python
fits.rank(lambda r: r.stats["cv_nll"] + 0.01 * r.complexity)
fits.pareto_front("bic")
```

### Import equations from PySR

`af.EquationLibrary.from_pysr(search)` accepts a PySR estimator, DataFrame,
CSV or compressed CSV. Importing a saved table requires no Julia installation.
Run `validate_templates(data)` on the imported library to check that simplified
equations reproduce the original predictions. See the [PySR example](examples/search.py).

## Resources

- [API guide](docs/api.md) covers inputs, priors, fixed coefficients, linear
  constraints, predictions and ranking criteria.
- [Statistical method](docs/method.md) explains the likelihood, numerical
  integration, uncertainty estimates and limitations.
- [Quickstart script](examples/quickstart.py) and [PySR workflow](examples/search.py)
  give runnable examples. The [optional SRBH check](examples/check_srbh.py)
  requires a separately supplied data release.

<details>
<summary>Assumptions and limitations</summary>

- AstraFit 0.1.0 fits one continuous response. The default maximum a posteriori
  (MAP) fit uses priors. Choose scales appropriate to your units.
- The predictor population is Gaussian before truncation. Measurement errors
  are independent across rows. Asymmetric errors use a split-normal likelihood.
  Correlated measurements must both have symmetric errors.
- Local standard errors come from the inverse Hessian and can be unavailable
  at a boundary or when curvature is singular.
- Predictive standard deviations include predictor uncertainty, intrinsic
  scatter and supplied response noise. They exclude parameter and model
  selection uncertainty.
- For models using different predictors, use conditional scores or held-out
  predictions. Cross-validation here tests fixed equations. To assess equation
  discovery, repeat search and tuning inside the training folds or reserve
  an untouched test set.

</details>

<details>
<summary>Run the tests and examples</summary>

```sh
python -m pip install -e ".[plot,test]"
python -m pytest -q
python examples/quickstart.py
python examples/search.py
```

</details>

## Citation and license

Please cite the version you use in research. See [CITATION.cff](CITATION.cff)
and the [MIT license](LICENSE).

[Back to contents](#contents)
