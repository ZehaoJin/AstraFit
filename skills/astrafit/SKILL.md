---
name: astrafit
description: Use when a user wants to fit or compare equations with AstraFit, model measurement errors and intrinsic scatter, inspect an AstraFit fit warning, or refit PySR candidates with AstraFit.
---

# Working with AstraFit

Start from the scientific question. Distinguish estimating a physical coefficient, predicting a future measurement and evaluating a search procedure. Each needs different checks.

## Translate the table

- Identify the continuous response, named predictors, units and error convention. A misspelled predictor can become a coefficient. To declare coefficient names explicitly, use `parameters=["a", "b"]` and `strict_names=True`. To hold a value fixed, use `fixed={"b": 1.0}`.
- Read `x_std` as a symmetric width. Use a complete pair `x_std_minus`, `x_std_plus` for asymmetric widths, in the units of x. They refer to true minus measured. Both widths must be positive or both zero. A pair overrides the symmetric width on that row. Missing uncertainty columns imply exact values. Check that this is intended.
- Determine which correlations are measurement correlations. Nonzero measurement covariance needs symmetric positive widths for both entries. Keep response limits distinct from detections.
- Use `constraints` for true predictors and `bounds` for coefficients. A noisy measurement may fall outside the allowed true range. Preserve its original value. Check any exact measurement outside the range against the data definition.

## Fit and inspect

For a DataFrame called `data` with a noisy fraction `x` and response `y`, one possible model is

```python
import astrafit as af

result = af.fit("a + b*x", data, constraints={"x": (0, 1)})
print(result.summary())
print(result.diagnostics["warnings"])
```

Use the user's equation and scientifically motivated support. In the default MAP fit, check the prior scales in the current units. Center predictors where it makes the intercept interpretable. For weak scatter, compare plausible scatter priors or report an appropriate upper limit. Separate local standard errors from posterior intervals.

If the noisy predictors depend on an exact covariate, check the population assumption. For continuous predictors a joint Gaussian refit with `population="joint"` can be informative. An assigned binary setting needs its own justification.

For appreciable curvature over the input uncertainties, compare integration choices. `result.check_integration(integration="auto")` evaluates the current parameters. Refit when the change matters. Report convergence, warnings, failed cases, the estimator and which uncertainty measure you used. A latent predictor mean conditions on the predictor measurements at the fitted parameters. State what a prediction conditions on.

## Compare candidates

Use the same rows and folds for competing fixed equations. Inspect `fits.failures`, `fits.cv_failures` and the ranking table's `attrs["omitted"]`. Prefer held-out conditional scores for forecasting with different predictor sets. Keep observations from the same object together if testing generalization to new objects.

For a PySR archive use `af.EquationLibrary.from_pysr(archive)`, inspect `library.lineage` and call `library.validate_templates(data)` before refitting. Verify any learned exponents and their domains. If evaluating discovery, rerun the search within each training fold or use an untouched test set.

When the AstraFit checkout is available, see `docs/api.md` for exact signatures, `docs/method.md` for inference assumptions, `docs/comparison.md` for selection and `examples/search.py` for an archive example. Check the installed version when using a different release.
