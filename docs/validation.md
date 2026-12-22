# Simulation validation

Run these commands in the source tree with the test dependencies installed.
All simulations run locally on CPU with one PyTorch thread.

```sh
python -m pytest -q tests/test_benchmarks.py
python -m benchmarks.simulate
python -m benchmarks.simulate --full --output validation.json
```

The short simulation runs two seeds per scenario. The full run uses seeds
0–99 for weak scatter and 0–19 otherwise. Each dataset uses a fresh NumPy
`default_rng(seed)`. Variants with the same data are paired experiments.
The [generator and runner](../benchmarks/simulate.py) specify every random
draw and the [release results](../benchmarks/release.json) record
library versions. Numerical differences across systems are expected. The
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

## Release findings

The v1.0.0 run completed 640/640 estimation trials and
40/40 two-model comparisons. The results describe these particular designs.
Twenty repetitions can detect large effects but cannot resolve small
differences in coverage. Even 100 repetitions give a Monte Carlo standard
error of about 4.4 percentage points for 73% coverage.

With true scatter 0.02 and response error SD 0.1, the independent simulation
reproduced the preliminary default MAP median of 0.0506.

| Estimator | Median scatter | Mean bias | Scatter RMSE | Local coverage |
|---|---:|---:|---:|---:|
| MAP, prior median 0.4 | 0.0506 | +0.0337 | 0.0357 | 73/100 |
| MAP, prior median 0.1 | 0.0386 | +0.0226 | 0.0257 | 92/100 |
| MAP, prior median 0.02 | 0.0179 | +0.0030 | 0.0115 | 100/100 |
| ML | <0.000001 | −0.0023 | 0.0241 | 37/39 |

The last MAP setting deliberately centers the prior on the known truth.
Its performance cannot establish that this prior is appropriate elsewhere.
The ML fits can approach zero in log coordinates without touching an
optimizer bound. The release flags scatter below 0.001 times the median
lower response error as an effective ML boundary. This suppressed 61
intervals. Coverage on the remaining 39 excludes those cases and gives
little assurance about boundary inference. Check prior sensitivity in response
units and consider a separate fixed-zero model when justified.

| Design | Slope RMSE | Scatter bias | Scatter coverage |
|---|---:|---:|---:|
| Exact x | 0.0198 | −0.0054 | 19/20 |
| 12 rows | 0.0528 | −0.0359 | 17/20 |
| Normal x with error | 0.0524 | +0.0053 | 20/20 |
| Bimodal x with error | 0.0400 | +0.0066 | 19/20 |
| Correlation supplied | 0.0599 | −0.0091 | 19/20 |
| Correlation ignored | 0.0546 | −0.0705 | 16/20 |
| Mixed errors | 0.0210 | −0.0063 | 20/20 |
| Bounded quadratic, 2,048 draws | 0.1067 | +0.0028 | 19/20 |

For bounded fits, the maximum scatter discrepancy across 20 seeds fell
from 0.00732 at 64 draws to 0.00126 at 512 draws (0.00142 under the other
scramble). The corresponding mean NLL discrepancies were 0.00842, 0.00143
and 0.00156. These numbers depend on the relation and measurement model.
Repeat convergence checks for new equations.

The [preliminary run](../benchmarks/validation.json) before optimizer
rescaling produced a maximum slope difference of 0.0000114. After scaling
optimizer steps by a response scale, the 20 unit pairs in the release
differed by less than 0.000000005 for all three parameters.

BIC selected the true line 16/20 times and the true quadratic 20/20 times.
Held-out NLL selected them 12/20 and 20/20 times respectively. Predictive
performance and identifying the true equation are different objectives.
These experiments compare two predeclared equations and do not evaluate
an equation discovery pipeline.
