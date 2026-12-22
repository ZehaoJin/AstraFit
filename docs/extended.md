# Recovery and interval checks

Run the [extended benchmark](../benchmarks/extended.py) from the source
root. The short run exercises two datasets, with intentionally short
chains and only ten bootstrap resamples. Use the full run for the
[recorded results](../benchmarks/extended.json). The archived runs used the
original random walk. To reproduce that kernel, add `--sampler random_walk`.
The v1.2.2 default is `--sampler blocked`. For the v1.2.1 kernel use
`--sampler mixed`. Compare wall time as well as iteration counts because
the blocked sampler evaluates the target again when scatter is free.
For a fresh full run, `--require-diagnostics` makes any posterior diagnostic
warning fail the command after saving the report. Short runs deliberately
use too few draws to assess convergence.

```sh
python -m benchmarks.extended
python -m benchmarks.extended --full --output extended.json
```

The runner uses CPU and one PyTorch thread. It records optimization
failures, bootstrap failures and sampler warnings separately. A failed
trial gives a nonzero exit code after the report is written. Review
diagnostics even on successful runs. Numerical results can vary by
platform.

## Observation models

Each row of the table below summarizes 20 datasets of 80 observations
generated with seeds 0 through 19. We used the [linear generator](../benchmarks/simulate.py)
and the default MAP priors. The relation has intercept 0.4, slope 1.2,
Gaussian core scatter 0.2 and independent Gaussian response measurement
SD 0.1. Except for the bimodal design, the predictors are exact independent
standard normal draws. Within each design the methods receive the same
training sample. Test NLL is the mean conditional negative log density of
200 independent future measurements per dataset, generated with seeds
10,000 through 10,019. Lower values are better within a design.

- **Contamination.** Independently for each observation, 8% probability
  of intrinsic SD 1.2 and otherwise SD 0.2. The robust fit uses these
  known settings. A single Gaussian targets the overall intrinsic SD
  of about 0.390. The benchmark reports the median fitted scatter and
  compares both estimates with the core width 0.2 in the JSON.
- **Censoring.** Every observation is retained. Measurements below −0.7
  become upper limits and those above 1.5 become lower limits. The
  naive comparison treats each threshold as a measurement. The uncensored
  reference fits the original responses. Independent test observations
  retain their measured values in all three comparisons.
- **Bimodal predictors.** True predictors come from an equally weighted
  mixture of two normal distributions with means −0.98 and 0.98, each
  with SD 0.2. Predictor measurement SD is 0.35. One fit estimates a
  single Gaussian population. The other receives the exact generating
  mixture. This gives it extra information and leaves calibration
  uncertainty untested.

The recorded run used AstraFit 1.0.0. All 140 recovery fits converged
without a boundary warning. Across 1,600 training observations in the
censoring experiment there were 292 upper limits, 270 lower limits and
1,038 detections.

| Training design and fit | Intercept RMSE | Slope RMSE | Median scatter | Test NLL |
|---|---:|---:|---:|---:|
| Contamination, single Gaussian | 0.0422 | 0.0421 | 0.3274 | 0.5425 |
| Contamination, robust | 0.0263 | 0.0195 | 0.1933 | 0.1672 |
| Uncensored reference | 0.0240 | 0.0198 | 0.1933 | −0.0801 |
| Thresholds treated as measurements | 0.0349 | 0.4222 | 0.2829 | 0.9733 |
| Limits modeled explicitly | 0.0299 | 0.0420 | 0.1908 | −0.0519 |
| Bimodal predictors, single Gaussian | 0.0625 | 0.0400 | 0.2001 | 0.6625 |
| Bimodal predictors, known mixture | 0.0471 | 0.0234 | 0.1751 | 0.2777 |

Treating thresholds as measurements reduced the fitted slope by 0.419
on average. Accounting for censoring brought its mean error below 0.001,
with larger uncertainty than the uncensored reference. The known mixture
improved slope RMSE and predictive NLL, yet underestimated scatter by
0.027 on average. These paired experiments used the true censoring rule,
tail settings and mixture parameters. They leave misspecification of
those inputs untested.

## Interval coverage

For each of the same 20 uncensored exact-predictor samples, we computed
90% posterior credible intervals and 90% pairs-bootstrap percentile
intervals. Four independent Metropolis chains each used 1,000 warmup
iterations followed by 3,000 retained draws. Each bootstrap used 200
resamples. We also computed pointwise 90% predictive intervals for 50
new measured responses per dataset, including response measurement
noise. Independent seed offsets were 20,000 for future data, 30,000
for bootstrap, 40,000 for posterior and 50,000 for predictive simulation.

The report separates all completed datasets from those passing the
[diagnostic checks](sampling.md). For sampling, the checks require
split R-hat at most 1.01, bulk and tail effective sample sizes of at
least 400, and acceptance fractions between 0.1 and 0.8. For bootstrap
they require all refits to succeed without hitting parameter boundaries.
Filtering by these checks can introduce selection bias.

All 20 posterior runs passed the checks. The largest split R-hat was
1.00793, minimum bulk and tail effective sizes were 779 and 882, and
chain acceptance fractions ranged from 0.158 to 0.302. All 4,000 bootstrap
refits succeeded with no boundary warnings.

| 90% interval | Intercept | Slope | Scatter | Future measurement | Predictive Monte Carlo SE |
|---|---:|---:|---:|---:|---:|
| Posterior | 18/20 | 19/20 | 19/20 | 890/1,000 | 1.08 percentage points |
| Bootstrap | 18/20 | 19/20 | 19/20 | 869/1,000 | 1.18 percentage points |

Twenty datasets provide a coarse check. Even if the true coverage is
90%, a parameter coverage estimate from 20 independent datasets has a
Monte Carlo standard error of about 6.7 percentage points. Future
observations share their fitted model. The reported predictive standard
error uses the sample SD of the dataset-level coverage fractions divided
by the square root of the number of datasets. These experiments assess
fixed parameter values and one specified equation. They do not establish
general Bayesian calibration, performance after model selection or
interval coverage for the contaminated, censored or bimodal designs.
