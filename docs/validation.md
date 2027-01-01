# Simulation validation

Choose a check that matches the claim you want to make.

| Question | Experiment |
|---|---|
| Can a fit recover known coefficients under my measurement conditions? | Compare the [simulation scenarios](#design) below. |
| How often do intervals contain the true parameter? | Check [coverage](extended.md#interval-coverage) and the number of usable intervals. |
| Is a near-zero scatter estimate sensitive to the prior? | Compare an [independent linear calculation](linear_reference.md) across prior choices. |

The [benchmark reports](../benchmarks/README.md) cover specific designs. The full benchmark suite is still under development.

Use [simulate.py](../benchmarks/simulate.py) to check parameter recovery
and compare a line with a quadratic under controlled measurement errors.
Follow the [benchmark setup](../benchmarks/README.md) first. The short
and full designs use one CPU thread in PyTorch.

```sh
python -m benchmarks.simulate
python -m benchmarks.simulate --full --output runs/simulation.json
```

The short simulation runs two seeds per scenario. The full run uses seeds
0–99 for weak scatter and 0–19 otherwise. Each dataset uses a fresh NumPy
`default_rng(seed)`. Variants with the same data are paired experiments.
Each report includes library versions and summaries by scenario. The
runner records exceptions or nonconvergence by seed and writes the report.
It exits nonzero for a failed fit or a scenario with no usable fits.
The [exact interpolation check](method.md) can reject a dataset before
optimization. Such seeds appear under `rejected`, separately from
`failures`, and are excluded from estimates and interval denominators.

## Design

The base relation is $y=0.4+1.2x+\epsilon$, with 80 independent standard
normal predictors, Gaussian intrinsic scatter 0.2 and independent Gaussian
response measurement SD 0.1. The tests also compare the weak-scatter fit
to an independent one-dimensional profile optimum. For each fixed log
scatter this check solves a ridge regression analytically and then minimizes
over log scatter with the same normal priors.

| Scenario | Change from base |
|---|---|
| weak | 40 rows, scatter 0.02, exact predictors. Fit MAP with three prior medians and fit ML. |
| small_n | 12 rows |
| units | Multiply x by 10, y and its measurement width by 100. Scale the intercept prior SD and scatter median by 100 and the slope prior SD by 10. Convert estimates back. |
| normal, bimodal | Gaussian predictor measurement SD 0.35. For bimodal, draw true x from an equal mixture with means ±0.98 and SD 0.2, fitting one Gaussian population in both cases. |
| correlated, rho_ignored | Predictor measurement SD 0.35. Predictor and response measurement errors have correlation 0.65. Supply it or deliberately omit it. |
| mixed | For x and y independently, equiprobable exact, symmetric SD 0.1 or two-piece widths (0.05, 0.11), 256 Sobol samples |
| bounded | 64 rows with true x from a normal (mean 0.5, SD 0.25) truncated to [0,1]. Fit $0.4+1.2x^2$ with this bound, intrinsic scatter 0.12, Gaussian measurement SDs 0.09 for x and 0.08 for y. |
| select_line, select_curve | Compare line and quadratic on the same data with true quadratic coefficient 0 or 0.12. Use BIC and mean held-out negative log likelihood with three fixed-form folds. |

The report labels intercept, slope (or quadratic multiplier) and intrinsic
scatter as `a`, `b` and `s`. Bias is mean estimate minus truth. RMSE and
median use all converged estimates. Coverage counts how often a symmetric
local estimate ± 1.96 standard errors includes the truth, among **available**
intervals. This checks a nominal 95% local approximation. Optimizer success
alone does not establish that an interval has valid curvature or reliable
coverage, especially near zero scatter. The summary counts boundaries and
available intervals separately. It does not test credible intervals or
post-selection uncertainty.

For bounded fits, the scenario suffix gives Sobol count and scramble seed.
Paired comparisons report maximum absolute differences in coefficients,
scatter and mean conditional NLL against a 2,048-draw refit. This reference
is itself approximate. Repeating the 512-draw fit with another scramble
checks sensitivity beyond increasing one nested sequence.

## Reading a report

For each scenario, compare `attempts` with `converged` and inspect
`failures` and any `rejected` seeds. For parameter estimates, also
inspect the count of boundary fits. For example,
a small ML scatter estimate can leave the local standard error undefined.
For scatter coverage use `s.covered / s.intervals` within the scenario
when the denominator is positive. Also report how many fits had no usable
interval. Calling an unavailable interval a success or ignoring its
absence can give a misleading impression of precision.

The weak-scatter prior median of 0.02 deliberately matches the generating
value. Treat this as a sensitivity check. For a real dataset, set the scale
from [external information](scatter-priors.md) and compare alternatives.

For model comparisons, `bic_correct` and `cv_nll_correct` count how often
each criterion selects the generating equation. Divide each count by
the number of completed comparisons and report failures separately.
The two objectives can disagree. Cross-validation measures predictive
performance, while the design also asks whether a method identifies the
true equation from two fixed candidates. An equation discovery pipeline
requires a [separate validation design](comparison.md).
