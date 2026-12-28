# Fit Builder coverage for AstraFit 1.4.2

Joint Gaussian and fixed-mixture choices can include exact covariates while preserving zero measurement errors. The Builder checks adaptive and normal-grid eligibility and sample counts, prints fit warnings, and adds the one-sided scatter quantile to converged posterior output for free scatter. The guide preserves the simpler tangent and quadrature choices.

The [Fit Builder](README.md#try-the-fit-builder) generates a Python script for one equation. The CSV header preview in **Fit options** shows which columns the script reads. The tables cover all 35 optional keywords of `af.fit`. The equation and data are required inputs.

On training data, set a point cap to refit a nonlinear tangent or numerical quadrature model with denser Sobol grids. The separate **Check integration** option keeps the fitted parameters fixed. Set custom tolerances in Python. The multimodal posterior option supports a JSON list of coefficient starts. Inspect the generated diagnostics before using intervals.

## Which settings require Python?

| Keyword | When to edit the script |
|---|---|
| `reference` | Supply the center and scale for each noisy predictor’s population prior. This is useful when you have an external calibration or a constant noisy column. |
| `eta` | Change the LKJ prior on correlations in a fitted predictor population. Its default shape is 2. Larger values favor weaker population correlations. |
| `parameterize`, `tie`, `refit_exponents` | For numeric search imports, control literal conversion and ties in Python. Omit `parameters` when using `parameterize=True`. For one equation the Builder can instead create named coefficients for fractional powers and seed them directly. |

For example, `reference={"x": (0.5, 0.25)}` sets a population prior. The separate measurement option `correlations={("x", "y"): 0.4}` describes how the errors of the two readings vary together within each row. Omitted measurement pairs default to zero covariance.

## Which choices are limited?

| Keyword | Fit Builder | Additional Python choices |
|---|---|---|
| `errors` | Under [Error sources](README.md#choose-error-sources), choose **Default CSV columns** or **Custom CSV columns** for symmetric, asymmetric or mixed errors. **Constant** sets symmetric or asymmetric widths for every row. | Pass vectors or two-column arrays directly in memory. |
| `correlations`, `covariance` | Set a constant or name a CSV column for a measurement pair. | Pass arrays directly in memory. Nonzero covariance needs symmetric, positive error widths for that row. The noisy covariance matrix must be positive definite. |
| `censoring` | Supply a CSV column of response event labels. | Pass labels in memory. |
| `parameters`, `strict_names` | Declares the coefficients explicitly and sets `strict_names=True`. | Allow parameter inference and choose how to handle undeclared names. |
| `initial` | Set [starting values](README.md#choose-coefficient-starting-values) by coefficient name or leave them blank for defaults. The optional least-squares prefit can refine either choice. | Pass a vector in free-parameter order. |
| `constraints`, `domain` | [Enable rules independently](README.md#restrict-the-predictor-domain) to set individual predictor limits or combine comparisons with AND or OR. Comparisons select quadrature. | Supply `af.Bound` objects for weighted linear combinations or write a custom Boolean tensor function. |
| `priors`, `scatter_prior` | Normal coefficient priors and lognormal, half-normal, exponential or half-Cauchy scatter priors by median or quantile. | Supply custom normalized log densities with `af.Prior`. |
| `scatter_median` | Set the prior scale for free scatter under MAP. | Under maximum likelihood, adjust this scale to change scatter initialization and numerical limits. |
| `cv` | Use a preset or custom shuffled fold count, read [predefined fold labels](README.md#set-cross-validation-folds) from a CSV column or turn validation off. | Pass labels directly in memory. |

## Other fit controls

| Where to look | Keywords |
|---|---|
| Equation and coefficient settings | `target`, `fixed` |
| [Limits, Gaps & Physical Domain](README.md#restrict-the-predictor-domain) | `bounds`, `exclude` |
| Fit options | `estimator`, `population`, `integration` |
| Device, optimization and integration, including [preset and custom grid sizes](README.md#set-the-integration-grid) | `device`, `starts`, `max_iter`, `prefit`, `statistics`, `seed`, `samples` |
| Outliers and intrinsic scatter | `robust`, `fixed_scatter`, `scatter_log_sd` |

## Beyond a single fit

- **Predictions and intervals.** The Builder can print fitted means and produce bootstrap or posterior intervals at supplied inputs. Use [Python](../docs/api.md#results) for a new dataset, full prediction reports, individual likelihoods, covariance tables or draw plots.
- **Diagnostics and validation.** The Builder prints fit warnings and labels MAP and ML estimates. It offers a residual plot, a [fixed-parameter integration check](README.md#set-the-integration-grid), a preset scatter-prior comparison and [paired Gaussian population refits](README.md#review-the-assumptions-behind-an-estimate) for a mix of exact and noisy predictors. In Python, customize the integration grid and seeds, supply your own sensitivity scenarios or use `result.cross_validate(random_state=…, statistics=True)` for a different split seed and training-fold statistics.
- **Several equations.** [Equation comparison](../docs/comparison.md) covers PySR imports, ranking, parallel fits, checkpoints and nested validation. A custom complexity value belongs to `af.Model`.

The inventory comes from the [fit signature and model](../astrafit/model.py), [inference options](../astrafit/inference.py) and [website catalog](catalog.py). The [Builder markup](builder.html) and [script generator](static/builder.js) determine which settings reach the generated call.
