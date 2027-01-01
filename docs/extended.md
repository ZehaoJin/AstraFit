# Recovery and interval checks

The [observation experiments](#observation-models) ask how changing one part of a model affects estimates and predictions on the same datasets. The [interval experiment](#interval-coverage) asks how often intervals cover the true parameter or a new observation. Each question has its own denominator.

Use [extended.py](../benchmarks/extended.py) to compare fits on paired
datasets, then assess how often intervals contain known values. Follow
the [benchmark setup](../benchmarks/README.md) before running these commands.

```sh
python -m benchmarks.extended
python -m benchmarks.extended --full --sampler blocked --require-diagnostics --output runs/extended.json
```

The short run uses two seeds, 100 retained draws per chain and ten
bootstrap refits per seed. Use it to check the workflow. The full design
below uses one CPU thread in PyTorch. Its runtime depends on the sampler.
The default `blocked` kernel evaluates the target again when scatter is
free. Specify `--sampler mixed` or `--sampler random_walk` for a paired
comparison and save each report under a separate name.

The runner records optimization failures, bootstrap failures and sampler
warnings separately. A failed trial gives a nonzero exit code after the
report is written. With `--require-diagnostics`, a posterior dataset
that fails the diagnostic checks also gives a nonzero exit code.

## Observation models

The full design uses 20 datasets of 80 observations, seeds 0 through 19.
The baseline uses the [linear generator](../benchmarks/simulate.py)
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

Compare slope and scatter errors with the test score for each pair.
The robust model and the known mixture use the true generating parameters.
Their comparison measures the value of that information under the stated
design. To study calibration uncertainty, repeat the experiment with
parameters estimated independently or learned within each training set.

## Interval coverage

For each of the same 20 uncensored exact-predictor samples the runner
computes 90% posterior credible intervals and 90% pairs-bootstrap
percentile intervals. Four independent Metropolis chains each use 1,000
warmup steps followed by 3,000 retained draws. Each bootstrap uses 200
resamples. The runner also computes pointwise 90% predictive intervals
for 50 new measured responses per dataset, including response measurement
noise. Seed offsets are 20,000 for future data, 30,000 for bootstrap,
40,000 for posterior sampling and 50,000 for predictive simulation.

The report separates all completed datasets from those passing the
[diagnostic checks](sampling.md). For sampling, the checks require
split R-hat at most 1.01, bulk and tail effective sample sizes of at
least 400, and acceptance fractions between 0.1 and 0.8. For bootstrap
they require all refits to succeed without hitting parameter boundaries.
Filtering by these checks can introduce selection bias.

Read `all_completed` and `passed` together. For each parameter divide
its `covered` count by `datasets` in the corresponding group. For
predictive coverage divide `predictive_hits` by `predictive_total`.
If a denominator is zero, report the estimate as unavailable.

Twenty datasets provide a coarse check. Even if the true coverage is
90%, a parameter coverage estimate from 20 independent datasets has a
Monte Carlo standard error of about 6.7 percentage points. Future
observations share their fitted model. The reported predictive standard
error uses the sample SD of the dataset-level coverage fractions divided
by the square root of the number of datasets. These experiments assess
fixed parameter values and one specified equation. They do not establish
general Bayesian calibration, performance after model selection or
interval coverage for the contaminated, censored or bimodal designs.
