<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/astrafit-dark.svg">
    <img src="docs/assets/astrafit.svg" width="154" alt="AstraFit logo with a fitted curve crossing the A and four points with x and y error bars">
  </picture>
</p>

<h1 align="center">AstraFit</h1>

<p align="center">
  <strong>A</strong> <strong>S</strong>tatistical <strong>T</strong>oolkit for <strong>R</strong>egression <strong>A</strong>nalysis
</p>

Fit and compare equations when measurement uncertainty affects both the predictors
and the response. Estimate intrinsic scatter, impose limits on true physical
quantities, and track each candidate from its original expression to a fitted model.

**[Start here · Nonlinear regression with three predictors](examples/getting_started.ipynb)**

The notebook loads a [synthetic CSV](examples/synthetic_data.csv) with an
exact `x_1`, symmetric errors on `x_2` and asymmetric errors on `x_3` and `y`.
The fit constrains the true `x_3` to the interval [0, 1].
The [generation script](examples/generate_data.py) reproduces the CSV.

AstraFit 0.1.0 is a research release for one continuous response and multiple
predictors. The CPU implementation uses PyTorch in double precision, SciPy,
NumPy, pandas and SymPy. You can fit equations directly or import a PySR search
table without installing Julia. The library has no dependency on a particular
catalog or the original SRBH project.

[Statistical method](docs/method.md) · [API guide](docs/api.md) · [Worked example](examples/quickstart.py) · [PySR workflow](examples/search.py)

## Install locally

From this directory in a Python 3.10+ environment, run

```sh
python -m pip install .
```

For an editable checkout with plotting and test dependencies, use

```sh
python -m pip install -e ".[plot,test]"
python -m pytest -q
python examples/quickstart.py
python examples/search.py
```

To run the notebook from the repository root, use

```sh
python -m pip install -e ".[plot]" jupyterlab
python -m jupyterlab examples/getting_started.ipynb
```

The distribution name and import are both `astrafit`. No public package upload
is needed. For many small fits it can help to use a single CPU thread per process
with `torch.set_num_threads(1)` in the calling script.

## Fit your first equation

```python
import numpy as np
import pandas as pd
import astrafit as af

rng = np.random.default_rng(7)
x = rng.normal(size=80)
data = pd.DataFrame({
    "x": x + rng.normal(0, 0.08, len(x)),
    "x_std": 0.08,
    "y": 1.7*x + 0.4 + rng.normal(0, 0.25, len(x)),
    "y_std": 0.1,
})

model = af.Model("a*x + b", parameters=["a", "b"])
result = model.fit(data)
print(result.summary())
print(result.covariance)
print(result.predict({"x": [0.5]}, errors={"x": 0.08, "y": 0.1}))
```

In Jupyter, put `result.summary()` on the last line of a cell to display
parameter estimates, local standard errors and fit statistics as tables.

Export the fitted equation as [LaTeX](docs/api.md#latex-equations) for a paper
or notebook.

```python
print(result.latex())
print(result.latex(error=True))  # Include each free coefficient's standard error
```

The response column defaults to `y`. By default, symbols matching columns are
predictors and remaining names are free coefficients. Explicit parameter names
catch misspelled columns. Numerical literals in manual formulas stay fixed.
Repeat a coefficient name to share it. Use `target="mass"` to change the response.

## Mix uncertainty types

Each row of **each** variable, including the response, may have a different error
model. All widths are magnitudes in the units of the data.

| Measurement | Symmetric column | Lower column | Upper column |
|---|---:|---:|---:|
| Symmetric | 0.10 | blank | blank |
| Asymmetric | blank | 0.12 | 0.06 |
| Exact | 0 | blank | blank |
| Exact override | 0.10 | 0 | 0 |

For a column `x`, use `x_std`, `x_std_minus` and `x_std_plus`. The suffixes
`_std_-` and `_std_+` also work. You may instead pass `errors={"x": (minus, plus),
"y": sigma_y}` with scalars, arrays or column names. An absent error specification
means exact. Supply explicit zeros for exact cells. Unknown errors and upper
limits require separate scientific treatment. Zero response error still allows
intrinsic scatter.

```python
data.loc[0, ["x", "x_std"]] = [x[0], 0.0]
data.loc[1, ["x_std_minus", "x_std_plus"]] = [0.06, 0.13]
data.loc[2, ["y_std_minus", "y_std_plus"]] = [0.08, 0.15]
mixed = model.fit(data, samples=512, seed=42)
print(mixed.latent_means.head())
```

## Physical limits and nonlinear models

A bound applies to a latent predictor. A noisy observation may exceed the
limit. An exact value outside the allowed region raises an error.

```python
# For a table containing log_sigma, log_bt and log_mass:
relation = af.Model("a*log_sigma + b*log_bt + c", target="log_mass",
                    constraints=[af.UpperBound("log_bt", 0)])
# fit = relation.fit(galaxies, bounds={"a": (0, None)}, priors={"b": (1, 0.5)})
```

Use `af.Bound("bt", 0, 1)` for a fraction in linear units, or
`af.UpperBound({"bulge": 1, "total": -1}, 0)` for a mass contrast.
Multiple independent linear bounds are supported. For nonlinear equations,
compare the default tangent approximation with direct evaluation at sampled
latent inputs using `integration="quadrature"`.

## Compare equations

```python
library = af.EquationLibrary({"line": "a*x+b", "curve": "a*x**2+b*x+c"})
fits = library.fit(data)
print(fits.failures)
fits.cross_validate(folds=5)
print(fits.rank("cv_nll")[["id", "cv_nll", "cv_rmse", "bic"]])
print(fits.rank(lambda r: r.stats["cv_nll"] + 0.01*r.complexity))
print(fits.pareto_front("bic"))
```

For PySR, use `af.EquationLibrary.from_pysr(search)` with an estimator,
an equations table, CSV or CSV.gz file. Call `library.validate_templates(data)`
to check the original and transformed predictions at the original coefficients.
The [search example](examples/search.py) covers deduplication, validation,
fold-based complexity penalty calibration and ranking.

## Interpretation

- Check `result.converged` and `result.diagnostics["warnings"]`. Local standard
  errors come from an inverse Hessian. Boundary fits and singular curvature
  can make them unavailable.
- The default estimator is MAP with regularization. Specify prior scales
  appropriate to your units. The predictor population is Gaussian before
  truncation. The measured errors are independent across rows.
- Asymmetric errors use a split-normal likelihood. A nonzero measurement
  correlation requires symmetric errors on the two affected cells.
- For comparisons across different predictor sets, use conditional evidence,
  conditional AIC/BIC or held-out predictive scores. Raw joint likelihoods
  include different predictor densities.
- Predictive standard deviations integrate predictor uncertainty, intrinsic
  scatter and supplied response noise at fitted parameters. They exclude
  parameter and model selection uncertainty.
- Validation refits fixed equations. For independent discovery assessment,
  repeat search and tuning inside outer folds or use untouched data.

See [the method and its limitations](docs/method.md) before using estimates for
scientific claims. The [optional SRBH check](examples/check_srbh.py) reads a
separately supplied analysis release. No galaxy data are distributed here.

## Citation and license

If you use AstraFit in your research, please cite the version you used.
See [CITATION.cff](CITATION.cff) for the software citation.

AstraFit is distributed under the [MIT License](LICENSE).
