<p align="center">
  <a id="user-content-top"></a>
  <img src="https://raw.githubusercontent.com/ZehaoJin/AstraFit/pypi-1.4.2/docs/assets/astrafit-header.svg" width="420" alt="AstraFit — A Statistical Toolkit for Regression Analysis">
</p>

<p align="center">
  <strong>Linear and nonlinear regression in Python with multiple predictors, measurement errors and intrinsic scatter</strong>
</p>

<p align="center">
  <a href="https://zehaojin.github.io/AstraFit/"><strong>Documentation&nbsp;website</strong></a> ·
  <a href="https://zehaojin.github.io/AstraFit/guide.html#your-first-fit">Quick&nbsp;start</a> ·
  <a href="https://github.com/ZehaoJin/AstraFit/blob/pypi-1.4.2/examples/getting_started.ipynb">Notebook</a> ·
  <a href="https://zehaojin.github.io/AstraFit/method.html">Method</a> ·
  <a href="https://zehaojin.github.io/AstraFit/api.html">API</a> ·
  <a href="https://zehaojin.github.io/AstraFit/for-agents/">For&nbsp;agents</a> ·
  <a href="https://zehaojin.github.io/AstraFit/guide.html#citation">Cite</a>
</p>

<p align="center">
  <a href="https://zehaojin.github.io/AstraFit/changelog.html"><img src="https://raw.githubusercontent.com/ZehaoJin/AstraFit/pypi-1.4.2/docs/assets/readme/version.svg" alt="AstraFit version 1.4.2"></a>
  <a href="https://zehaojin.github.io/AstraFit/guide.html#install"><img src="https://raw.githubusercontent.com/ZehaoJin/AstraFit/pypi-1.4.2/docs/assets/readme/python.svg" alt="Python 3.10 or newer"></a>
  <a href="https://zehaojin.github.io/AstraFit/api.html#cpu-and-nvidia-cuda"><img src="https://raw.githubusercontent.com/ZehaoJin/AstraFit/pypi-1.4.2/docs/assets/readme/device.svg" alt="PyTorch on CPU or CUDA"></a>
  <a href="https://github.com/ZehaoJin/AstraFit/blob/pypi-1.4.2/LICENSE"><img src="https://raw.githubusercontent.com/ZehaoJin/AstraFit/pypi-1.4.2/docs/assets/readme/license.svg" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://zehaojin.github.io/AstraFit/guide.html#walkthrough">
    <img src="https://raw.githubusercontent.com/ZehaoJin/AstraFit/pypi-1.4.2/docs/assets/readme/watch.svg" width="800" alt="Play the 40-second AstraFit walkthrough on the documentation website">
  </a>
</p>

<p align="center">
  <a href="https://zehaojin.github.io/AstraFit/builder.html"><strong>Open Fit Builder →</strong></a><br>
  Enter your equation and CSV columns to generate a Python script you can run locally.
</p>

## Install

Use Python 3.10 or newer.

```sh
pip install astrafit
```

See the [installation guide](https://zehaojin.github.io/AstraFit/guide.html#install) for GPU setup and installation from source.

## Why AstraFit?

- Fit **linear and nonlinear equations** with one or more predictors (𝑥) and one continuous response (𝑦).
- Use **errors-in-variables regression** to model symmetric or asymmetric error bars on both predictors and response.
- Estimate **coefficients and intrinsic scatter** with their standard errors.
- Set **physical limits** on true predictor values and bounds or priors on coefficients.
- **Compare models** using cross-validation, AIC or BIC.
- Run on a **CPU** or use an **NVIDIA GPU** with [CUDA-enabled PyTorch](https://zehaojin.github.io/AstraFit/api.html#cpu-and-nvidia-cuda).

## Quick start

To fit this equation to [240 simulated observations](https://zehaojin.github.io/AstraFit/examples/synthetic_data.csv), we estimate four coefficients (𝑎, 𝑏, 𝑐, 𝑑) and the standard deviation σ<sub>int</sub> of the intrinsic scatter term (ϵ).

<p align="center">
  <img src="https://raw.githubusercontent.com/ZehaoJin/AstraFit/pypi-1.4.2/docs/assets/pypi/model.png" width="543" alt="y_true = (a + b x₁) exp(−c x₂²) + d x₃ + ε, where ε is normally distributed with mean zero and standard deviation σ_int.">
</p>

### Load the measurements

```python
import astrafit as af
import pandas as pd

data = pd.read_csv(
    "https://zehaojin.github.io/AstraFit/"
    "examples/synthetic_data.csv"
)
```

**First three rows** (rounded to three decimals)

```text
    y  y_std_minus  y_std_plus  x_1     x_2  x_2_std    x_3  x_3_std_minus  x_3_std_plus
0.999        0.100       0.050    0   1.672    0.084  0.416          0.050         0.112
3.079        0.100       0.050    1  -0.219    0.087  0.307          0.064         0.099
1.547        0.100       0.050    1  -1.031    0.074  0.251          0.065         0.103
```

- `x_1` is a binary predictor with no measurement error.
- `x_2_std` gives the symmetric measurement error on `x_2`.
- `x_3` and `y` have asymmetric measurement errors given by the `_std_minus` and `_std_plus` columns.

### Fit the equation

`x_3` is a fraction ranging from 0 to 1. Use `constraints={"x_3": (0, 1)}` to restrict its true value to this range and `bounds={"c": (0, None)}` to keep the coefficient `c` nonnegative.

```python
result = af.fit(
    "(a + b*x_1) * exp(-c*x_2**2) + d*x_3",
    data,
    constraints={"x_3": (0, 1)},
    bounds={"c": (0, None)},
    integration="quadrature",
)
print(result.summary())
```

**Output**

```text
AstraFit MAP | y = 1.61795177496244*x_3 + (0.962304952368836*x_1 + 1.50158254295056)*exp(-0.842388125782254*x_2**2)
240 observations  |  converged = True
Parameter                         MAP    Local SE ML (AIC/BIC)
a                             1.50158   0.0343055     1.50046
b                            0.962305   0.0354486    0.962497
c                            0.842388   0.0366079    0.843722
d                             1.61795   0.0485919      1.6199
intrinsic_scatter            0.109722   0.0149945    0.106947
RMSE = 0.193359   Mean negative log likelihood = -0.23363
AIC (ML) = -102.033   BIC (ML) = -84.6295   Log evidence (Laplace) = 30.5605
Warning: The predictor population does not condition on exact covariates x_1. If they inform noisy predictors, compare population='joint' or a calibrated joint mixture.
```

The **`x_1` warning** asks whether the **true values** of `x_2` and `x_3` have different distributions at the two settings of `x_1`. The [simulation](https://github.com/ZehaoJin/AstraFit/blob/pypi-1.4.2/examples/generate_data.py) assigns `x_1` independently, so the default assumption of a common distribution holds here.

Print the fitted equation as LaTeX with local standard errors on the coefficients. The rendered output follows.

```python
print(result.latex(error=True))
```

<p align="center">
  <img src="https://raw.githubusercontent.com/ZehaoJin/AstraFit/pypi-1.4.2/docs/assets/pypi/fit.png" width="549" alt="y = (1.61795 ± 0.0485919) x₃ + ((1.50158 ± 0.0343055) + (0.962305 ± 0.0354486) x₁) exp(−(0.842388 ± 0.0366079) x₂²)">
</p>

The simulation used the following **true mean equation**.

<p align="center">
  <img src="https://raw.githubusercontent.com/ZehaoJin/AstraFit/pypi-1.4.2/docs/assets/pypi/truth.png" width="298" alt="μ_y = 1.6 x₃ + (1.5 + x₁) exp(−0.8 x₂²).">
</p>

The estimated intrinsic scatter is **0.110 ± 0.015** (local standard error). The simulation used **0.120**.

| Fit result | Python |
| --- | --- |
| Coefficients and standard errors | `result.coefficients`, `result.parameter_errors` |
| Intrinsic scatter and standard error | `result.intrinsic_scatter`, `result.scatter_error` |
| Covariance matrix | `result.covariance` |
| Predicted mean of the true response | `result.predictions["true_mean"]` |
| Estimated true predictors and uncertainties | `result.latent_means`, `result.latent_sd` |
| Fit statistics | `result.stats` |
| Convergence and warnings | `result.converged`, `result.diagnostics["warnings"]` |

[Explore all fit results in the notebook](https://github.com/ZehaoJin/AstraFit/blob/pypi-1.4.2/examples/getting_started.ipynb)

## Comparing equations

Compare the exponential and quadratic models using three-fold cross-validation.

```python
models = af.EquationLibrary({
    "exponential": "(a + b*x_1) * exp(-c*x_2**2) + d*x_3",
    "quadratic": "a + b*x_1 - c*x_2**2 + d*x_3",
})
fits = models.fit(
    data,
    constraints={"x_3": (0, 1)},
    bounds={"c": (0, None)},
    integration="quadrature",
    cv=3,
)
ranking = fits.rank("cv_rmse")
print(fits.failures, fits.cv_failures, ranking.attrs["omitted"])
print(ranking[["id", "cv_rmse", "cv_nll"]].round(3))
```

```text
{} {} {}
            id  cv_rmse  cv_nll
0  exponential    0.196  -0.210
1    quadratic    0.444   0.591
```

The empty dictionaries show that no fits or folds failed and no models were omitted. The exponential has lower held-out root mean squared error (`cv_rmse`) and mean negative log likelihood (`cv_nll`).

Use [`af.EquationLibrary.from_pysr()`](https://zehaojin.github.io/AstraFit/guide.html#import-equations-from-pysr) to refit candidates from [PySR](https://github.com/astroautomata/PySR).

## AI agent skill

The [AstraFit skill](https://zehaojin.github.io/AstraFit/for-agents/SKILL.md) helps coding agents interpret error bars, apply constraints, review fit warnings and compare equations. Share the [agent guide](https://zehaojin.github.io/AstraFit/for-agents/) with your agent or install the skill separately with the [Skills CLI](https://github.com/vercel-labs/skills#quick-start).

```sh
npx skills add ZehaoJin/AstraFit --skill astrafit
```

## Scientific validation

The full scientific benchmark is under development. The [benchmark guide](https://zehaojin.github.io/AstraFit/benchmarks.html) describes the available simulations, reference calculations and results for AstraFit 1.4.2.

## Citation

If you use AstraFit in research, please cite the software version you used. Select **Cite this repository** on GitHub or use the metadata in [CITATION.cff](https://github.com/ZehaoJin/AstraFit/blob/pypi-1.4.2/CITATION.cff).

## Contributors and acknowledgments

Thank you to the people who have contributed to AstraFit.

<table>
  <tr>
    <td align="center" width="25%">
      <a href="https://github.com/ZehaoJin"><img src="https://avatars.githubusercontent.com/u/50961376?v=4&amp;s=160" width="80" alt="Zehao Jin"><br><strong>Zehao Jin</strong></a>
    </td>
    <td align="center" width="25%">
      <a href="https://github.com/malidib"><img src="https://avatars.githubusercontent.com/u/17297357?v=4&amp;s=160" width="80" alt="Mohammad Ali-Dib"><br><strong>Mohammad Ali-Dib</strong></a>
    </td>
    <td align="center" width="25%">
      <a href="https://github.com/bendavis007"><img src="https://avatars.githubusercontent.com/u/13243216?v=4&amp;s=160" width="80" alt="Benjamin Davis"><br><strong>Benjamin Davis</strong></a>
    </td>
    <td align="center" width="25%">
      <a href="https://github.com/danlegend5"><img src="https://avatars.githubusercontent.com/u/17762799?v=4&amp;s=160" width="80" alt="Daniel Bramich"><br><strong>Daniel Bramich</strong></a>
    </td>
  </tr>
</table>

We welcome new examples, documentation improvements and reproducible reports. For a fitting question, share a small synthetic dataset, your equation and the relevant diagnostics. See [Contributing](https://github.com/ZehaoJin/AstraFit/blob/pypi-1.4.2/CONTRIBUTING.md) and [Security](https://github.com/ZehaoJin/AstraFit/blob/pypi-1.4.2/SECURITY.md).

[MIT license](https://github.com/ZehaoJin/AstraFit/blob/pypi-1.4.2/LICENSE) · [Release notes](https://zehaojin.github.io/AstraFit/changelog.html) · [Back to top](#top)
