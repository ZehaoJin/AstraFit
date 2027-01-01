# Choosing an intrinsic scatter prior

How much intrinsic spread would still be physically negligible in your response units? Decide on a threshold before looking at the residuals. Then [calibrate a prior](#calibrate-a-prior-from-a-physical-threshold), [compare plausible alternatives](#compare-priors-on-the-same-data) and consider a [one-sided upper limit](#when-the-data-only-give-an-upper-limit) when the data leave the scatter poorly constrained.

If physically negligible scatter is plausible, choose
a scale from external information and compare several priors. An exponential
prior shrinks toward zero and allows a longer right tail than a half-normal.
A half-Cauchy allows much larger outliers. All three have positive density
at zero. The default for `af.fit` is a lognormal with median 0.4 in
response units and natural-log SD 1. Compare choices under the
measurement errors and scatter levels relevant to your data.

## Calibrate a prior from a physical threshold

Suppose an independent calibration suggests a 95% prior probability that
the intrinsic scatter is below 0.20 response units. The following example
also checks the prior probability of negligible scatter, here defined
as 0.02 or less. Choose these two values for the scientific application
before inspecting the fitted residuals or held-out outcomes. The examples
use the [simulation generator](../benchmarks/simulate.py) from a source
checkout.

```python
import astrafit as af
from benchmarks.simulate import linear

data = linear(7, n=40, scatter=0.02).data
priors = {
    family: af.calibrate_scatter(0.20, probability=0.95, family=family)
    for family in ("exponential", "half_normal", "half_cauchy", "lognormal")
}
for name, options in priors.items():
    print(name, options["scatter_median"], af.scatter_prior_mass(0.02, **options))

fit = af.fit("a+b*x", data, **priors["exponential"])
print(fit.diagnostics["scatter_prior_mass_below_noise"])
print(fit.sensitivity(priors))
```

| Family | Prior median | Probability of scatter ≤ 0.02 |
|---|---:|---:|
| Exponential | 0.04628 | 25.89% |
| Half-normal | 0.06883 | 15.54% |
| Half-Cauchy | 0.01574 | 57.55% |
| Lognormal, log SD 1 | 0.03861 | 25.54% |

Even with the same upper quantile, these priors differ substantially near
zero. The choices above illustrate the calculation. They are separate
from the fixed-scale comparisons below. Matching a prior quantile
does not guarantee that 95% posterior intervals will cover the true
scatter in 95% of repeated experiments. Validate coverage on independent
simulations at both weak and well-resolved scatter before adopting a
rule for a survey.

`af.calibrate_scatter(upper, probability=p, family=..., log_sd=1.0)`
returns the three fit keywords `scatter_prior`, `scatter_median` and
`scatter_log_sd` that give $P(s\le U)=p$. The helper defaults to an
exponential prior with $p=0.95$. Supply a positive threshold $U$ and a
probability strictly between zero and one. Only the lognormal allows
changing `log_sd`. Use the returned keywords for free-scatter MAP fits
and posterior sampling. ML drops prior terms. Keep the same prior across
competing equations and cross-validation folds.

For an exponential prior the rate is $-\log(1-p)/U$. For a half-normal
the underlying normal SD is $U/\Phi^{-1}((1+p)/2)$. For a half-Cauchy
the scale is $U/\tan(\pi p/2)$. For a lognormal with log SD $d$ the
median is $U\exp[-d\Phi^{-1}(p)]$. Here $\Phi$ denotes the standard
normal CDF. The option `scatter_median` always gives the physical median.
For the exponential and half-normal it differs from the scale parameter.
The log-scatter objective includes the density normalization and the
Jacobian $s$ for $z=\log s$. Shrinkage toward zero is compatible with
a strictly positive joint mode in log scatter.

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

## Why the prior matters near zero

For the 40-row example, adding true scatter 0.02 to measurement SD 0.10
raises the residual variance from 0.0100 to 0.0104. Under the Gaussian
linear model with two fitted coefficients the residual variance estimator
has SD $0.0104\sqrt{2/38}=0.00239$. Its sampling noise is about six
times the variance increment. The data carry little information about
this small component.

AstraFit fits the joint mode in coefficients and $z=\log s$. The default
normal prior on $z$ has mean $\log(0.4)$ and SD 1. At $s=0.02$ its log
density has slope $\log(0.4/0.02)=3.00$ in $z$, pushing the fit upward.
It places only 0.14% of its mass below 0.02. A half-Cauchy of scale
0.4 puts 3.18% there. Its log-density slope in $z$ equals
$[1-(s/0.4)^2]/[1+(s/0.4)^2]$, bounded by one in magnitude. Widening the
default log SD to 2 divides the original slope by four.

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

## Compare priors on the same data

Holding the median fixed while changing the family isolates the effect
of the prior shape. In the [weak-scatter simulation](validation.md), the
default median of 0.4 is twenty times the generating scatter of 0.02.
Compare bias, RMSE, interval length and coverage. A prior can reduce
bias near zero while pulling a larger, well-resolved scatter too far down.

The [independent Gaussian reference](linear_reference.md) separates
the joint MAP estimate from the marginal posterior median. It compares
symmetric local intervals with central posterior intervals. A symmetric
interval can extend below zero. A central equal-tail interval under a
continuous positive prior always excludes zero. If the question is how
large an unresolved scatter could be, report a one-sided upper limit.
For a scientific hypothesis of exactly zero scatter, consider an explicit
fixed-zero model.

## Choosing the scale

For a half-Cauchy, the scale $A$ is the prior median. If substantive
knowledge suggests $P(s>U)=\alpha$, set
$A=U\tan(\pi\alpha/2)$. Express this in response units, and transform it
when units change. Use the same external reference for competing equations.
If very large values are implausible, check a lighter-tailed prior.
This example compares half-Cauchy and lognormal priors with different
scales and a fixed-zero model on the same data.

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

All four named priors assign probability zero to exactly zero scatter. When the model can
interpolate exact detections with zero measurement widths, a density
positive at zero can lead to an unbounded log-scale posterior objective or
an improper posterior. Check the error model. The exponential,
half-normal and half-Cauchy options reject
fits when AstraFit finds interpolation of fully exact detections or when
the optimizer reaches its lower cutoff with exact detections. AstraFit
warns on other zero-width detections. The [screen](method.md) cannot certify
propriety. A lognormal decreases faster than
any power as scatter approaches zero.

## Run a sensitivity study

After the [benchmark setup](../benchmarks/README.md), run the same
[simulation design](validation.md) with three priors. For each scenario
compare the number of usable datasets across priors. A fit rejected for
exact interpolation can change the set of seeds contributing to a summary.

```sh
python -m benchmarks.simulate --full --output runs/baseline.json
python -m benchmarks.simulate --full --scatter-prior half_cauchy --output runs/half_cauchy.json
python -m benchmarks.simulate --full --scatter-prior lognormal --scatter-log-sd 2 --output runs/wide.json
```

To compare posterior intervals, use the [extended design](extended.md)
with the same sampler and seeds for both families. Keep failed diagnostics
in the report even if you repeat a case with longer chains.

```sh
python -m benchmarks.extended --full --sampler blocked --output runs/intervals_lognormal.json
python -m benchmarks.extended --full --sampler blocked --scatter-prior half_cauchy --output runs/intervals_half_cauchy.json
```

[scatter_study.py](../benchmarks/scatter_study.py) uses independent
quadrature for exact predictors. The full design uses 1,000 shared seeds
at each sample size (12, 40 and 200) and scatter level (0.02, 0.1 and
0.2). It estimates Monte Carlo errors from paired differences. A separate
stress test runs AstraFit on 100 datasets with noisy predictors. In that
test the response measurement SD is 0.01, while uncertainty in the
predictor contributes a response SD of 1.2 × 0.30 = 0.36. Calibrating the
scatter prior solely from response measurement error ignores this source
of noise.

```sh
python -m benchmarks.scatter_study --full --output runs/scatter_study.json
```

To plot RMSE and coverage for three priors across true scatter levels,
generate the independent reference report and pass it to
[plot_scatter.py](../benchmarks/plot_scatter.py). If you already have
that report from the same design, reuse it and run only the plot command.

```sh
python -m benchmarks.linear_reference --output runs/linear_reference.json
python -m benchmarks.plot_scatter --input runs/linear_reference.json --output runs/scatter-priors.svg
```
