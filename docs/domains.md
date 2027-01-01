# Equation domains and search templates

A physical limit tells AstraFit which **true predictor values** are possible. For example, the fraction of a galaxy’s light in its bulge lies between 0 and 1. A noisy estimate of 1.04 can still inform the fit. An exact value of 1.04 contradicts that limit.

Use a [physical rule](#physical-support-for-true-predictors) to describe the allowed values. For equations imported from a symbolic search, also [check that each expression is defined](#symbolic-equations-and-search-templates) throughout the region you use.

## Physical support for true predictors

All three controls intersect. Give limits in the same units as the data.
Use `bounds` separately to constrain fitted coefficients.
In [Fit Builder](../website/README.md), open **Physical limits and bounds** and check the box
beside each rule you want to apply. Unchecked rules keep their entries visible.

| Physical rule | Python | Fit Builder |
|---|---|---|
| Keep $0 \le x_3 \le 1$ | `constraints={"x_3": (0, 1)}` | Under **Limits**, enter 0 and 1 for the minimum and maximum of `x_3`. |
| Remove $0.4 < x_3 < 0.6$ | `exclude={"x_3": [(0.4, 0.6)]}` | Under **Gaps**, enter `{"x_3": [[0.4, 0.6]]}` in **Excluded intervals**. |
| Keep points in a disk | `domain=allowed` | Under **Physical domain**, enter `x_2**2 + x_3**2 <= 1` in **Allowed region**. |

The builder turns each comparison into a pointwise PyTorch expression. Combine lines with AND
or OR. For example, AND combines `radius > 0` and `radius <= height` as
`(x["radius"] > 0) & (x["radius"] <= x["height"])`. The builder never
runs the function. You can also supply your own Python callback.

### Choosing a rule

For a fraction with a forbidden interval, the two rules below leave $[0,0.4]$ and $[0.6,1]$ available. An uncertain reading in the gap can draw support from either side.

```python
import astrafit as af

model = af.Model(
    "a + b*x",
    constraints={"x": (0, 1)},
    exclude={"x": [(0.4, 0.6)]},
)
```

For a different physical region, choose the simplest rule that expresses it.

1. Use `constraints={"x_3": (0, 1)}` for closed intervals or
   `af.Bound`, `af.LowerBound` and `af.UpperBound` for linear contrasts.
2. Use `exclude={"x_1": [(0.4, 0.6)], "x_2": [(-2, -1), (1, 2)]}`
   for open intervals. Supply a list of increasing pairs per predictor.
   Use `None` or signed infinity for an unbounded side. Overlaps merge.
   Touching gaps retain the shared endpoint for exact measurements.
   Isolated points have zero Gaussian probability and cannot by themselves
   support a continuously distributed predictor.
3. Use `domain` for curves, disconnected regions and logical combinations.
   Write a function with one argument. For example, the disk and positive
   third coordinate can be further restricted by two gaps inside the disk.

```python
import astrafit as af

def physical_domain(x):
    return (x["x_1"]**2 + x["x_2"]**2 <= 1) & (x["x_3"] > 0)

model = af.Model(
    "a + b*x_1 + x_2**2 + x_3",
    constraints={"x_3": (0, 1)},
    exclude={"x_1": [(0.4, 0.6)], "x_2": [(-0.8, -0.65), (0.65, 0.8)]},
    domain=physical_domain,
)
```

Run [physical_domain.py](../examples/physical_domain.py) with Python
after installing AstraFit. Add `--device cuda` on a CUDA installation.
The same keywords work on `fit`, `general_fit` and `EquationLibrary.fit`.
Model defaults can be overridden at fit time. Refits and forecasts inherit
the resolved rules. Resupply uncertainties for new observations.

### Callback contract

The dictionary contains only equation predictors, including exact columns.
Values are double precision PyTorch tensors on the selected device. Operate
elementwise on arbitrary batch shapes using comparisons, parentheses,
`&`, `|` and `~`. Return a dense `torch.bool` tensor with exactly the same
shape and device. Scalar Booleans, numeric masks, reducing over rows and
moving results to another device are invalid. Exact cells stay fixed in
the observation integral. An impossible exact row fails. No noisy data are
clipped or discarded, even when the measurement lies in a gap.

Use trusted code only. No fitted parameters, response, random draws,
mutable state, in-place operations or dependence on row order are supported.
AstraFit checks keys, type, device, shape and repeated evaluations, including
a smaller reordered batch. These checks cannot prove purity. The mask is
cached during optimization. A refit or prediction can evaluate the callback
again. Keep any closed-over constants unchanged. JSON checkpoints reject
callbacks. See [equation comparison](comparison.md).

### Numerical checks

- Exclusions and domains automatically select direct integration where
  needed. Explicit tangent integration is rejected. One allowed projection
  with Gaussian errors and an affine relation can still use analytic
  exclusion probabilities. A mixed numerical block with gaps uses the
  grid for the entire block.
- For a grid, `samples` is a power of two per allowed interval combination
  per component. At most 64 combinations are supported. Cost and memory grow
  with rows, samples, combinations and mixture components. Prefer intervals
  to masks for narrow windows. Independent linear contrasts are still
  required. If adding exclusion axes creates a dependence, the linear
  cuts are checked on fixed integration points.
- With active restrictions, inspect `diagnostics["min_log_allowed_mass"]`
  for the smallest row log population mass, `support_strata` for the number
  of interval combinations and `min_effective_samples` for predictor
  measurement weights. `min_population_effective_samples` is available for
  fixed-point integration. Exact-only checks have no population integral.
  The effective count is the reciprocal of the sum of squared normalized
  weights. It measures weight concentration. It cannot certify accuracy of
  the response likelihood or count independent observations.
- No supported points or fewer than four effective fixed points in either
  integral cause a failure. Optimization can reject unresolved trial steps.
  Check convergence, gradients and warnings. Posterior sampling can stop
  if a proposed population cannot be resolved. Increase samples, use a
  better physical parameterization or encode narrow cuts as intervals.
  Equality surfaces have zero continuous mass.
- Run `result.check_integration(samples=2048, seeds=(41, 73))` to check
  forecasts and scores at fixed fitted parameters. Review `delta_joint_nll`
  as well as conditional scores. Refit under multiple seeds and resolutions
  before relying on estimates, curvature, rankings or intervals. Small
  islands can be missed even with high effective counts. No finite grid
  establishes support for every possible population.

A posterior mean can be inside a gap. Use `result.predictions["true_mean"]` for the
mean signal. Plugging `latent_means` into the equation can be undefined.
The [method](method.md) explains normalization and numerical integration.

## Symbolic equations and search templates

Two expressions that agree on the observed sample may require different
domains. This matters for held-out rows and for quadrature over noisy
predictors.

| Expression | Restriction to retain |
|---|---|
| `x/x` | Undefined at zero |
| `(x**2-1)/(x-1)` | Undefined at one |
| `sqrt(x)**2` | Nonnegative x |
| `exp(log(x))` | Strictly positive x |

`af.simplify` still combines ordinary algebra such as `x*x` into `x**2`.
It retains the original operations for expressions involving a symbolic
denominator, a logarithm, square root, tangent, negative or fractional
power, or variable exponent. This rule is intentionally conservative.
Even if a denominator is positive in a particular dataset, the parser
does not assume that bound holds universally. Removing a canceled term
cannot bypass column, response or strict-name checks.

Fitting and template validation evaluate these operations directly with
PyTorch. A nonfinite intermediate value invalidates that evaluation even
when an outer operation returns a finite number. Set physical constraints
on true inputs as appropriate and use direct quadrature for a nonlinear
relation whose measured predictors may fall outside its domain.

For domain-sensitive PySR equations, numerical slots follow their first
appearance. Zero and numeric exponents stay fixed. Equal magnitudes share a slot
unless `tie=False`. Scalar groups and offsets are retained in this path.
The comparison key preserves expression structure, so a library may
contain more representatives than before. Check `library.lineage` and
`library.validate_templates(data)` before fitting. A successful check
only verifies the supplied rows at the initial parameter values.

These safeguards cannot establish a finite integral, detect every pole
between quadrature nodes or guarantee differentiability at the edge of
a domain. Standard floating-point limits apply near singularities.
Review warning messages and repeat the fit with different quadrature
settings when the support of a predictor approaches a singularity.
