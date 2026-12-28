# Benchmarks and reference calculations

Choose a simulation that matches the question you want to answer. The
scripts generate synthetic data with known parameters. A short run checks
that the workflow completes. Coverage and model selection rates need
repeated trials with enough independent datasets for the desired precision.

| Question | Runner | What to inspect |
| --- | --- | --- |
| Can the fit recover the parameters and distinguish a line from a curve? | [simulate.py](simulate.py) | [Bias, interval availability and ranking errors](../docs/validation.md) |
| How do contamination, censoring and multimodal predictors affect predictions? | [extended.py](extended.py) | [Held-out scores and interval coverage](../docs/extended.md) |
| How much do scatter estimates depend on the prior? | [scatter_study.py](scatter_study.py) | [Paired differences and Monte Carlo errors](../docs/scatter-priors.md) |
| What does an independent Gaussian calculation predict? | [linear_reference.py](linear_reference.py) | [Joint modes and marginal quantiles](../docs/linear_reference.md) |
| How do CPU and CUDA fits compare on this machine? | [device.py](device.py) | [Numerical agreement, elapsed time and peak memory](../docs/method.md#device-execution) |

## Results for AstraFit 1.4.2

These synthetic CPU experiments used the installed 1.4.2 package on Windows,
Python 3.13.5, PyTorch 2.6.0, NumPy 2.1.3, pandas 2.2.3 and SciPy 1.15.3. Each worker used
one PyTorch thread. The [simulation](../docs/validation.md) and
[interval](../docs/extended.md) guides specify the data generators and
seeds. The same datasets are reused across prior choices. Differences
between rows are paired comparisons.

### Scatter estimates and model selection

In the weak-scatter experiment the true scatter was 0.02, measurement SD
was 0.10 and each dataset contained 40 rows. The coverage column counts
the datasets where the estimate plus or minus 1.96 local standard errors
included the true scatter. The final column uses a **different experiment**
with correlated errors, true scatter 0.20 and 20 datasets.

| Prior and full report | Median estimate | Local 95% coverage | Correlated-error scatter RMSE |
|---|---:|---:|---:|
| [Lognormal, log SD 1](results/1.4.2/simulate.json) | 0.0506 | 73/100 | 0.0559 |
| [Half-Cauchy](results/1.4.2/simulate_half_cauchy.json) | 0.0390 | 87/100 | 0.0618 |
| [Lognormal, log SD 2](results/1.4.2/simulate_wide.json) | 0.0333 | 97/100 | 0.0734 |

All three priors had median 0.4. The wider lognormal improved weak-scatter
coverage here and increased error with correlated measurements. Choose a
scale from external information and [check sensitivity](../docs/scatter-priors.md).
With 100 independent datasets the Monte Carlo standard error of 73% is
about 4.4 percentage points.

Across the full set of estimation scenarios, 640 of 640 trials completed
for each lognormal configuration and 639 of 640 for half-Cauchy. In the
mixed-error scenario, the exact-interpolation safeguard rejected seed 6
because the likelihood could diverge near zero scatter. Its denominator
is 19. No other estimation trial failed. The corresponding model selection
experiment had 20 datasets per generating equation. For all three prior
settings BIC selected the true line 16 times and the true curve 20 times,
while held-out mean NLL selected them 12 and 20 times respectively.

### Posterior and bootstrap checks

Each [interval run](../docs/extended.md) used 20 training datasets with
50 new measurements per dataset, the blocked sampler and 200 bootstrap
refits per training dataset. Each run completed all 140 observation-model
fits and 4,000 refits. All 20 posterior fits and all 20 bootstrap ensembles
per prior passed the runner's diagnostics. Workers ran the fixed-seed
interval calculations in parallel. The runner then summarized the records
in seed order using the same code as the sequential workflow.

| Prior and full report | Posterior predictive hits | Bootstrap predictive hits |
|---|---:|---:|
| [Lognormal](results/1.4.2/extended.json) | 889/1,000 | 869/1,000 |
| [Half-Cauchy](results/1.4.2/extended_half_cauchy.json) | 889/1,000 | 868/1,000 |

The target was 90%. Dataset-level Monte Carlo standard errors were
1.1–1.2 percentage points. The one-hit difference is too small to distinguish
these priors. These rates describe one straight-line prediction design.
They do not assess uncertainty after equation discovery.

### Independent reference and sensitivity

The [independent calculation](results/1.4.2/linear_reference.json) uses
NumPy and SciPy to integrate a Gaussian straight-line model. Its held-out
panel uses 1,000 datasets per scatter level. The [paired study](results/1.4.2/scatter_study.json)
also includes 100 noisy-predictor datasets under four configurations.
Setting the half-Cauchy scale to the response error alone increased scatter
RMSE from 0.0615 to 0.1613 relative to a scale of 0.4. Predictor uncertainty
dominates the response measurement error in this design.

![Independent comparison of scatter RMSE and local interval coverage across seven true scatter values](results/1.4.2/scatter-priors.svg)

For one supplemental [longer half-Cauchy run](results/1.4.2/half_cauchy_seed6.json),
the following call uses the same seed and held-out rows. The result stays
separate from the 20-dataset aggregate.

```python
import torch
from benchmarks.extended import intervals

torch.set_num_threads(1)
options = dict(chains=4, warmup=3000, draws=12000, sampler="blocked")
print(intervals(6, options, 0, "half_cauchy"))
```

## Run a local check

From the root of a source checkout, install the test dependencies in
your Python environment and check which source you are using. The
benchmark modules live in the source tree. Create an empty `runs`
directory for the examples in these guides.

```sh
python -m pip install -e ".[test]"
python -c "import astrafit as af; print(af.__version__, af.__file__)"
python -m pytest -q tests/test_benchmarks.py tests/test_linear_reference.py
mkdir runs
python -m benchmarks.simulate --output runs/check.json
```

Use a fresh path for each run. The runners write to the requested file
and can replace an existing report. To inspect the output without saving
a file, omit `--output` on the simulation runners. Use `--help` to see
the choices for each command.

## Plan a comparison

- **A change to one method.** Rerun the affected cases with the same
  data seeds, priors, integration rules and sampler settings. Change one
  factor at a time and compare results for the same datasets.
- **A claim about a particular release.** Run the relevant design on that
  release and record its exact source revision, environment, command,
  device and seeds alongside the report. Attribute measurements to the
  version used for that run.
- **A new scientific application.** Specify the selection procedure,
  measurement errors, population model and target intervals before
  evaluating them. Reserve fresh simulations for testing decisions made
  during development. If a search learned the equation, repeat discovery
  inside each training fold when estimating predictive performance.

Report the number of attempted datasets, failures, rejected fits,
unavailable intervals and diagnostic warnings alongside the estimates.
For coverage, include the denominator and Monte Carlo uncertainty. For
timings, include hardware, thread counts, workload size and numerical
agreement. These scripts cover individual designs. A broader study may
also need new generators, selection effects and independent references.
