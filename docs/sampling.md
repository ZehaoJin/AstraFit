# Bootstrap and posterior uncertainty

A local standard error describes the fit near a single optimum. Use repeated
row resampling to study the estimator's variability or sample the joint
posterior to obtain credible intervals under your chosen priors. Both
workflows condition on one specified equation.

| Question | Method | Check before reporting |
|---|---|---|
| How much would the fitted slope vary across repeated samples? | [Bootstrap refits](#row-resampling) | Failed refits, boundaries and whether rows are independent |
| Which slopes are plausible given the data and priors? | [Posterior samples](#joint-posterior) | Chain mixing, effective sample sizes and prior sensitivity |
| What might a new measurement look like? | [Predictive intervals](#draw-summaries-and-predictions) | New error bars and whether the target is a mean, a true response or a measurement |

For a potentially multimodal fit, compare independent starts before
interpreting posterior quantiles. `starts=3` enables multiple optimizer
starts. Inspect `fit.diagnostics["sign_aliases"]` and
`fit.diagnostics["start_disagreement"]`. These checks can miss modes and
do not estimate their relative mass. When modes disagree, inspect
predictions from each, resolve any physical sign convention explicitly
and try [multimodal posterior exploration](#multimodal-posterior-exploration).

For posterior samples, `draws.scatter_upper_limit(level=0.95)` gives the
one-sided 95th percentile. Check sampling diagnostics first and repeat
under plausible priors when the scatter is near or below the noise scale.

```python
import astrafit as af
import numpy as np

rng = np.random.default_rng(17)
x = np.linspace(-2, 2, 80)
data = af.from_arrays(x, 1.2*x + rng.normal(0, 0.2, len(x)), y_err=0.1)
fit = af.fit("a*x0+b", data, scatter_median=0.2)

boot = fit.bootstrap(n_resamples=500, seed=19)
print(boot.diagnostics)
print(boot.intervals(level=0.9))

post = fit.sample_posterior(draws=3000, warmup=1000, chains=4, seed=19)
print(post.diagnostics)
# Optional with Matplotlib installed: post.plot("a")
if post.diagnostics["converged"]:
    print(post.intervals(level=0.9))
    print(post.predictive_interval({"x0": [0, 2]}, errors={"y": 0.1}, level=0.9))
```

Check how many bootstrap fits succeeded and inspect the chain diagnostics.
Compare the two intervals for the slope with the generating value 1.2.
The example uses a total noise SD of 0.2, including measurement SD 0.1,
so its generating intrinsic SD is approximately 0.173.

## Row resampling

`fit.bootstrap(n_resamples=500, seed=42)` resamples entire independent
observations with replacement, retaining each row's uncertainties and
correlations. Each refit uses the original MAP or ML settings and recomputes
training standardization and any empirical references. Auxiliary model
comparison fits are disabled. A different sampling design, such as repeated
measurements of the same object, may require a cluster or block bootstrap.

`boot.samples` holds one row per successful refit. Check `requested`,
`successful`, `failures` and `boundaries` in `boot.diagnostics`. Failed
refits are excluded. Fewer than two successful fits raise an error.
Exclusions, weak identification and estimates piled against a boundary
can distort percentile intervals. `boot.plot("a")` shows the empirical
distribution. Use enough refits to resolve the desired tails.

## Joint posterior

`fit.sample_posterior(draws=1000, warmup=500, chains=4, seed=42)` starts
from a converged MAP fit. The sampler needs at least two chains, eight
retained draws per chain and one free parameter. Those minima are for
testing. The sampler targets the joint likelihood with all configured
[priors](method.md), including the log-scatter prior when scatter is free.
Custom log priors must define proper distributions. Review prior sensitivity,
particularly when scatter is small compared with the noise.

Each chain runs Metropolis-Hastings in the same internal coordinates
as optimization. The density includes the log Jacobian
$$(d+1)\log |R|/2$$
for the transformation from factor coordinates to free correlations.
Width and scatter priors enter on their log scales. For custom priors
specified on physical scatter, the fit includes the change-of-variable
Jacobian once. The sampler uses the inverse local Hessian when positive
definite, otherwise a diagonal estimate from one-coordinate density drops.
Chains jitter the starting point independently.

The default `sampler="blocked"` takes a joint step followed by
a separate update of free log scatter. This can help when small scatter
is plausible but hard to reach by moving every parameter simultaneously.
The joint step selects an independent multivariate Student-t
proposal with seven degrees of freedom on 70% of steps and a local Gaussian
random walk otherwise. The independent step includes the ratio of proposal
densities at the current and proposed points. It starts centered on the MAP.
With at least 200 warmup steps and at least 30 per free parameter, each chain
updates the location and shape once, halfway through warmup, using a
regularized estimate from that chain. The local scale adapts during warmup.
All proposal parameters are fixed before keeping draws. Inspect
`post.diagnostics["moves"]` for proposed and accepted counts by chain and
move type. The acceptance warning still applies to the joint step. Check diagnostics
even for long chains, especially near boundaries or with multiple modes.

For the scatter step, AstraFit tabulates the posterior along log scatter
with the remaining parameters fixed at the MAP. It uses bins that widen
away from the mode, with probabilities proportional to bin width times
midpoint density. A 3% uniform component covers the full numerical range.
The table guides proposals only. With the current coefficients and population
parameters, the acceptance test evaluates the full target and multiplies
the target ratio by the old-to-new proposal **density** ratio. There is no
second change-of-variables correction. Proposals are continuous inside bins.
This costs a one-time setup and one extra target evaluation per iteration.
Inspect `scatter_proposed` and `scatter_accepted` in the per-chain move
counts. These counts exclude warmup. Fixed scatter skips the extra step.

For a comparison with the joint transition alone, choose `sampler="mixed"`.
For a local random walk, choose `sampler="random_walk"`. Record the sampler
and seed together because changing the transition changes the sequence of draws.
Proposals outside the fitted bounds or with
nonfinite density are rejected. The likelihood retains the fitted integration method.
Adaptive integration rebuilds its mesh for each proposal. A grid chosen
by `refine_integration()` stays fixed. Check integration accuracy separately. Runtime usually scales with the total number of
proposals times the cost of evaluating the likelihood.

`post.samples` is indexed by chain and retained draw and includes the
physical coefficients, intrinsic scatter and fitted population means, SDs
and free correlations before truncation. Fixed coefficients and fixed
scatter have degenerate intervals. The diagnostic dictionaries omit them.

- Inspect every trace with `post.plot(parameter)` and review per-chain
  `acceptance`. Values below 0.1 or above 0.8 trigger a warning. For the
  multimodal sampler the upper threshold applies to local moves only,
  since frequent acceptance of well-matched independent jumps is desirable.
- `rhat` uses the larger of rank-normalized split R-hat and its folded
  version. Values above 1.01 trigger a warning.
- `ess_bulk` uses rank-normalized split chains. `ess_tail` uses the smaller
  effective sample size for indicators at the fifth and 95th percentiles.
  Both use positive, monotone paired autocorrelations. Either below 400
  triggers a warning.

`converged` means these diagnostic thresholds passed. All chains may miss
the same isolated mode. Check alternative initial fits and priors for
difficult or multimodal problems. Increase warmup and retained draws as
needed. Short smoke tests cannot establish posterior calibration.

## Multimodal posterior exploration

Choose `sampler="multimodal"` when widely separated solutions fit the
observations. For example, suppose the training sample only measures
objects at z = 0. The relation below constrains the magnitude of a but
leaves its sign ambiguous. At x = 0 and z = 1 that sign changes the
predicted signal. A chain confined to one sign can give misleadingly
narrow intervals even with a reassuring split R-hat.

```python
import astrafit as af
import numpy as np

x = np.linspace(-2, 2, 80)
data = dict(x=x, z=np.zeros_like(x), y=x + 0.25 * (-1.)**np.arange(len(x)))
fit = af.fit("a**2*x+a*z", data, initial={"a": 1.0},
             fixed_scatter=0.25, statistics=False)
post = fit.sample_posterior(
    sampler="multimodal", mode_starts=[{"a": -1.0}],
    draws=900, warmup=200, chains=4, seed=77,
)
for key in ("mode_centers", "mode_occupancy", "mode_switches", "warnings"):
    print(key, post.diagnostics[key])
if post.diagnostics["converged"]:
    print((post.samples.a > 0).mean())
    print(post.predictive_interval({"x": [0.0], "z": [1.0]}))
```

Here the likelihood and prior are symmetric, so each sign has posterior
probability one half. With a different prior the two probabilities can be
unequal. Posterior averages can even fall in a region of very low density.
Plot traces and inspect predictions conditional on each solution.

**Finding candidate centers.** In addition to the fitted MAP, the sampler
tries feasible coefficient sign flips and reoptimizes the recorded
solutions from `starts`. It also tries combined reflections of up to four
identified sign aliases. Supply `mode_starts` as a nonempty list of mappings
of free coefficient names to finite, in-bounds initial values. For example,
use `[{"p": 1.0}, {"p": 5.3}]` to probe two phases in `cos(p)*x`.
Each mapping overrides the indicated coefficients at the fitted point.
All free parameters are reoptimized jointly. Nearby duplicate solutions
are merged. Inspect `failed_mode_starts` before interpreting the draws.

**Moving between solutions.** Each chain starts near a candidate center in
turn. On 70% of steps a joint proposal draws from an equal mixture of
seven-degree-of-freedom multivariate Student distributions centered on
these solutions. Each uses its own local scale matrix. For a trial from
$u$ to $v$ the acceptance probability is
$\min(1, \pi(v)q(u)/(\pi(u)q(v)))$, where $\pi$ is the full posterior
density in the sampler coordinates and $q$ is the **whole** proposal mixture,
including the component scale determinants. Equal proposal weights do not
impose equal posterior weights. The mixture stays fixed. The remaining
steps use the local random walk, with its scale adapted during warmup only.
Free log scatter also receives the separate blocked update.

**Checking exploration.** Each retained draw is assigned to the component
with highest proposal density. These labels describe approximate regions
and can be ambiguous for overlapping modes.

- `mode_centers` lists candidate points in column order. `mode_occupancy`
  gives each chain's fraction of retained draws in each region.
  `mode_switches` counts changes of label between consecutive retained
  draws within each chain.
- With several centers, every chain must visit each region and switch at
  least twice. The split R-hat and effective sample size of each region's
  indicator, `mode_rhat` and `mode_ess`, must pass 1.01 and 400 respectively.
  A very unlikely mode can fail these conservative checks. Review the
  traces and run longer before drawing conclusions about its mass.
- Unresolved fit disagreement, failed searches and incomplete enumeration
  of known sign combinations also prevent a clean convergence report.

The search can miss additional modes, especially for periodic equations.
Use alternative starts and plausible physical bounds. This option leaves
the fitted coefficients, local covariance and Laplace evidence unchanged.
The evidence remains local to the fitted solution.

## Draw summaries and predictions

Both methods return `Draws`. `draws.intervals(level=0.95)` gives the
lower, median and upper empirical quantiles for each parameter. Interpret
them as equal-tail credible intervals for posterior draws or percentile
intervals for bootstrap refits. `draws.plot(parameter="intrinsic_scatter")`
requires Matplotlib and accepts an existing `ax`.

`draws.predictive_interval(data, errors=None, level=0.95, kind="measured",
correlations=None, covariance=None, seed=42)` returns pointwise lower,
median and upper quantiles in input row order. Pass options after
`errors` by keyword. Supply uncertainties for the **new** observations
just as for `fit.predict`. For each parameter draw, new inputs condition
the latent predictors without reweighting the fitted parameter distribution.
Each row gets one independent conditional simulation per draw.
With exclusions, analytic simulation selects an allowed interval by its
conditional mass before sampling within it. A callable domain uses the
same restricted numerical rule as the fit. A posterior trial that cannot be
resolved by the fixed rule can halt sampling. Increase the grid and refit.
See [physical support](domains.md) for integration limitations.

| Kind | Sources of variation |
|---|---|
| `"signal"` | Parameter uncertainty and latent predictor variation |
| `"true"` | Signal plus intrinsic scatter |
| `"measured"` | True response plus measurement noise conditioned on predictor errors |

Gaussian predictor posteriors use direct random draws, with a truncated
projection for one interval. Both `adaptive` and `normal_grid` draw from
the continuous conditional Gaussian for prediction. Other numerical rows
resample the fitted rule's nodes according to their conditional weights. The response
uses the fitted integration mode and the specified symmetric or split
measurement kernel. At exact inputs the signal interval measures only
parameter uncertainty. Bootstrap prediction mixes simulations from the
successful refits. These are approximate predictive quantiles without a
general frequentist coverage guarantee. The intervals exclude model
selection uncertainty and are pointwise across rows. Predictive simulation
supports exact inputs, a single Gaussian population and fixed Gaussian
mixtures. For a mixture it first samples component membership conditional
on the observed predictors. Robust simulations draw the core or wider
component independently by row. New measurements are simulated before
any reporting limits are applied.

## What the checks establish

The [sampling tests](../tests/test_sampling.py) compare posterior estimates
with an analytic normal posterior and a separate integral with a half-normal
scatter prior. They compare simulations of correlated errors with Gaussian
and truncated-normal moments, and test detection of deliberately mismatched
chains. A convergence diagnostic cannot establish coverage.

In this example, measurement errors in the predictor and response are
negatively correlated. Compare the 90% intervals to the generating slope
1.2 and scatter 0.15. An interval can miss either truth even with good
chain diagnostics. To assess coverage, repeat the experiment on independent
datasets as in the [interval simulation](extended.md).

```python
import astrafit as af
import numpy as np

rng = np.random.default_rng(50)
x = rng.normal(size=100)
dx, dy = rng.multivariate_normal(
    [0, 0], [[0.01, -0.005], [-0.005, 0.01]], size=len(x)
).T
y = 1.2*x + rng.normal(0, 0.15, len(x)) + dy
data = af.from_arrays(x + dx, y, X_err=0.1, y_err=0.1)
fit = af.fit("a*x0+b", data, scatter_median=0.2,
             correlations={("x0", "y"): -0.5}, reference={"x0": (0, 1)})
post = fit.sample_posterior(draws=4000, warmup=1000, chains=4, seed=41)
print(post.diagnostics)
print(post.intervals(level=0.9))
```
