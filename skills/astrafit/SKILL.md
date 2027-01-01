---
name: astrafit
description: Fit linear or nonlinear equations with uncertainty in both predictors and response, estimate intrinsic scatter, or compare models in Python. Use for errors-in-variables regression, physical limits, AstraFit diagnostics and refitting PySR equations.
---

# Working with AstraFit

Use AstraFit for one continuous response and one or more predictors. For classification, a joint model of multiple responses or discovering formulas from scratch, choose a tool designed for that task. AstraFit can refit equations discovered by another tool.

First establish whether the goal is estimating a physical coefficient, predicting a future measurement or evaluating a search procedure. Each needs different checks.

## Check an installation

Use Python 3.10 or newer. For a new environment, run `python -m pip install astrafit`. This CPU check generates 120 observations locally. The true slope is 2 and the intrinsic scatter is 0.3. The two instruments add independent measurement errors.

```python
import numpy as np
import astrafit as af

rng = np.random.default_rng(42)
x = rng.normal(size=120)
y = 1 + 2*x + rng.normal(0, 0.3, len(x))
data = {
    "x": x + rng.normal(0, 0.15, len(x)),
    "y": y + rng.normal(0, 0.10, len(x)),
}
fit = af.fit("a + b*x", data, errors={"x": 0.15, "y": 0.10},
             parameters=["a", "b"], strict_names=True)
print(fit.converged, fit.diagnostics["warnings"])
print(round(fit.coefficients["b"], 3), round(fit.intrinsic_scatter, 3))
```

With AstraFit 1.4.2, expect convergence, an empty list of fit warnings, a slope near 1.999 and intrinsic scatter near 0.328. Small numerical differences are possible. Use this to check the installation. Coverage and bias require repeated simulations.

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

## References

Check `af.__version__` before applying version-specific guidance. Consult the [API in Markdown](https://zehaojin.github.io/AstraFit/for-agents/api.md), [statistical method](https://zehaojin.github.io/AstraFit/method.html), [model comparison guide](https://zehaojin.github.io/AstraFit/comparison.html) and [archive example](https://zehaojin.github.io/AstraFit/examples/search.py). In a checkout, use `docs/api.md`, `docs/method.md`, `docs/comparison.md` and `examples/search.py`.
