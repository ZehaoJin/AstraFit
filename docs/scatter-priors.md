# Choosing an intrinsic scatter prior

**Recommendation.** When physically negligible scatter is plausible and
the instrument errors are known, use a **half-Cauchy prior on the physical
scatter** with a scale chosen from the scientific setting.
For data like the synthetic example, a broader lognormal is a useful
sensitivity check. Retain the existing lognormal as the compatibility
default across all designs. The alternatives increased estimation error in
some small samples and noisy-predictor designs.

## When the data only give an upper limit

Measurement uncertainty in x propagates to the response. Good predictions
can coexist with a poorly determined intrinsic scatter. Inspect
`fit.diagnostics["noise_scale"]` and the prior mass below that scale.
Run the same fit with physically plausible alternatives. The
`sensitivity` table compares fitted modes. To compare credible intervals,
sample each posterior separately and check its diagnostics.

```python
import astrafit as af

for prior in ("lognormal", "half_cauchy"):
    fit = af.fit("a*x+b", data, scatter_prior=prior, scatter_median=0.4)
    print(prior, fit.diagnostics["warnings"])
    if fit.converged:
        draws = fit.sample_posterior(draws=1000, warmup=1000, chains=4)
        if draws.diagnostics["converged"]:
            print(draws.intervals().loc["intrinsic_scatter"])
            print("95% upper limit", draws.scatter_upper_limit(level=0.95))
```

Use the same response units for the scatter and its prior scale. A change
from y to 100 y multiplies scatter scales and additive coefficient scales
by 100. Shifting x in a line changes the intercept and can induce prior
correlation between slope and intercept. Specify the scientific prior in
a fixed, meaningful coordinate system. A continuous positive prior has a
positive lower quantile even if a zero-scatter model is plausible.

## Why the original estimate is high

In the 40-row experiment, adding true scatter 0.02 to measurement SD 0.10
raises the residual variance from 0.0100 to 0.0104. Under the Gaussian
linear model with two fitted coefficients the residual variance estimator
has SD $0.0104\sqrt{2/38}=0.00239$. Its sampling noise is about six
times the variance increment. The data carry little information about
this small component.

AstraFit fits the joint mode in coefficients and $z=\log s$. The original
normal prior on $z$ has mean $\log(0.4)$ and SD 1. At $s=0.02$ its log
density has slope $\log(0.4/0.02)=3.00$ in $z$, pushing the fit upward.
It places only 0.14% of its mass below 0.02. A half-Cauchy of scale
0.4 puts 3.18% there. Its log-density slope in $z$ equals
$[1-(s/0.4)^2]/[1+(s/0.4)^2]$, bounded by one in magnitude. Widening the
original log SD to 2 divides the original slope by four.

[Gelman (2006)](https://sites.stat.columbia.edu/gelman/bayescomputation/Gelman2006.pdf)
discusses half-t priors for hierarchical standard deviations.
[Polson and Scott (2012)](https://arxiv.org/abs/1104.4937) motivate the
half-Cauchy for a global scale in Gaussian hierarchical models. Here the
latent residuals play the role of Gaussian random effects. The prior has
finite, nonzero density at zero and a heavy tail. Its prior mean and
variance are infinite. The papers motivate a candidate family. They do
not establish a universal scale for these data. An exponential prior,
motivated by [Simpson et al. (2017)](https://arxiv.org/abs/1403.4630),
and other alternatives are included in the [independent comparison](linear_reference.md).

## Matched benchmark results

The primary experiment uses the original seeds 0–99, true scatter 0.02,
exact predictors, 40 rows and Gaussian response error SD 0.10.
We held the median fixed at 0.4 to isolate prior shape. MAP denotes the
joint mode in log scatter, converted to physical units. Bias is mean
estimate minus truth. The local interval is the estimate plus or minus
1.96 local standard errors. The central interval uses the marginal
posterior 2.5th and 97.5th percentiles from independent quadrature.

| Prior | Median MAP | MAP bias | MAP RMSE | Local 95% | Median of posterior medians | Central 95% |
|---|---:|---:|---:|---:|---:|---:|
| Original lognormal | 0.05060 | +0.03368 | 0.03565 | 73/100 | 0.04835 | 67/100 |
| Half-Cauchy | 0.03897 | +0.02326 | 0.02742 | 87/100 | 0.02864 | 99/100 |
| Lognormal, log SD 2 | 0.03327 | +0.01843 | 0.02350 | 97/100 | 0.02441 | 100/100 |

The median MAP for a half-Cauchy of scale 0.1 was 0.03587 with 96/100
local intervals covering the truth. A prior centered at 0.02 gets to use
the generating value and cannot establish a default.

## Independent checks and trade-offs

![MAP error and local coverage across true scatter levels](assets/scatter-priors.svg)

The figure uses 1,000 matched datasets per level, seeds 1000–1999,
with the same 40-row design. At 0.02 the half-Cauchy reduced MAP RMSE
from 0.03583 to 0.02743. Local coverage rose from 75.2% to 91.9%,
and central coverage from 71.0% to 98.6%. The wider lognormal gave
RMSE 0.02334, local coverage 94.7% and central coverage 99.1%.
Coverage above 95% indicates conservative intervals in this experiment.
The local intervals also widened on average from 0.0759 to 0.0868 and
0.0876. Their lower limits were negative in 0, 641 and 785 cases
respectively. Local coverage alone is a poor measure of calibration.

At true scatter 0.10, MAP RMSE went from 0.02078 to 0.02273 with the
half-Cauchy and 0.02409 with the wider lognormal. Central coverage fell
from 95.6% to 93.8% and 91.7%. At exactly zero every central equal-tail
interval excluded zero, as required by a continuous positive prior.
A comparison with a fixed-zero model or a one-sided posterior upper
limit addresses a different scientific question.

A [second independent run](../benchmarks/scatter_study.json) used
seeds 3000–3999 at sample sizes 12, 40 and 200. At 40 rows and true
scatter 0.02, the half-Cauchy increased local coverage by 15.9 percentage
points with paired Monte Carlo SE 1.16 points and reduced mean bias by
0.01040 with SE 0.000085. At 0.10 it increased mean squared error by
0.0000774 with SE 0.0000067. These errors quantify variation across
simulated samples within a design.

In the noisy-predictor stress test (seeds 5000–5099), the true slope
was 1.2, predictor error SD 0.30, response error SD 0.01 and true scatter
0.20. Setting the half-Cauchy scale to 0.01 gave a median of 0.0101,
RMSE 0.1613 and 31/100 local coverage. With scale 0.4 those numbers were
0.2032, 0.0615 and 97/100. The original prior gave 0.2061, 0.0576 and
98/100. This is why the implementation avoids deriving the prior from
response error bars alone.

## Choosing the scale

For a half-Cauchy, the scale $A$ is the prior median. If substantive
knowledge suggests $P(s>U)=\alpha$, set
$A=U\tan(\pi\alpha/2)$. Express this in response units, and transform it
when units change. Use the same external reference for competing equations.
If very large values are implausible, check a lighter-tailed prior.
Run this example from the repository root. It uses the benchmark median
for illustration.

```python
import astrafit as af
from benchmarks.simulate import linear

data = linear(7, n=40, scatter=0.02).data
fit = af.fit("a+b*x", data, scatter_prior="half_cauchy", scatter_median=0.4)
print(fit.sensitivity({
    "default": {"scatter_prior": "lognormal"},
    "wider": {"scatter_prior": "lognormal", "scatter_log_sd": 2},
    "lower median": {"scatter_median": 0.1},
    "no scatter": {"fixed_scatter": 0},
}))
```

The custom prior interface accepts the equivalent normalized physical density.

```python
import math
import torch

scale = 0.4
prior = af.Prior(lambda s: math.log(2 / (math.pi * scale)) - torch.log1p((s / scale)**2))
fit = af.fit("a+b*x", data, scatter_prior=prior, scatter_median=scale)
```

Both priors assign probability zero to exactly zero scatter. When the model can
interpolate exact detections with zero measurement widths, a density
positive at zero can lead to an unbounded log-scale posterior objective or
an improper posterior. Check the error model. The named option rejects
fits when it finds interpolation of fully exact detections or when the
optimizer reaches its lower cutoff with exact detections. It warns on
other zero-width detections. The [screen](method.md) cannot certify
propriety. A lognormal decreases faster than
any power as scatter approaches zero.

## Full benchmark reruns

Each primary run attempted 640 estimation trials and 40 model comparisons.
The default and wider lognormal fits completed every trial. The half-Cauchy
run completed 639 estimates and all 40 comparisons. The interpolation check
rejected mixed-error seed 6 because its two fully exact detections determine
a line. The mixed-error summary for that prior uses the 19 accepted datasets.
All 100 weak-scatter datasets had positive response errors and were retained.
The [original output](../benchmarks/release.json) reproduced byte for byte.
The [half-Cauchy run](../benchmarks/simulate_half_cauchy.json) and
[wider lognormal run](../benchmarks/simulate_wide.json) use the same seeds,
including unit conversions, bounded quadrature, mixed errors, predictor
distributions and correlated errors. At true scatter 0.2 with correlated
errors, scatter RMSE rose from 0.0559 to 0.0618 and 0.0734 respectively
(20 datasets). Model selection counts were unchanged. BIC chose the correct
line 16/20 times and the correct curve 20/20 times, with 12/20 and 20/20
for held-out NLL.

The [half-Cauchy extended run](../benchmarks/extended_half_cauchy.json)
matched the [original design](extended.md). All 140 observational fits
and 4,000 bootstrap refits succeeded. At true scatter 0.2, nominal 90%
posterior predictive coverage was 891/1,000 versus 890/1,000 originally.
Bootstrap predictive coverage was 868/1,000 versus 869/1,000. These
one-observation differences are small compared with Monte Carlo noise.
The 20 posterior runs included one diagnostic warning. Seed 6 had maximum
split R-hat 1.01031, just above 1.01. Excluding it gives 846/950. The
original comparison retains every run. A [longer repeat of seed 6](../benchmarks/half_cauchy_retry.json)
with 3,000 warmup and 12,000 retained draws per chain brought the maximum
split R-hat to 1.00117. It covered the same 45 of 50 future observations.

On the original nonlinear 240-row notebook dataset, scatter moved from
0.10972 to 0.10881 with the half-Cauchy and to 0.10767 with log SD 2.
All three fits converged without warnings.

## Reproduce the study

Run from the source directory. The reference calculation and the paired
study integrate the two coefficients analytically and marginalize over
scatter numerically. The primary and extended benchmarks run AstraFit.

```sh
python -m benchmarks.simulate --full --output baseline.json
python -m benchmarks.simulate --full --scatter-prior half_cauchy --output half_cauchy.json
python -m benchmarks.simulate --full --scatter-prior lognormal --scatter-log-sd 2 --output wide.json
python -m benchmarks.extended --full --scatter-prior half_cauchy --output extended_hc.json
python -m benchmarks.linear_reference --output benchmarks/linear_reference.json
python -m benchmarks.scatter_study --full --output scatter_study.json
python -m benchmarks.plot_scatter
```
