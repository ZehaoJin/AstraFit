# Regression model and comparison scores

How much of the spread around a fitted curve is intrinsic? How much comes from the instruments? Start with a straight line, then follow the same reasoning through [the likelihood](#what-is-fitted), [integration](#integration) and [model comparison](#ranking-different-equations).

## Where the spread comes from

Two galaxies with the same true stellar mass can have different radii. That variation at a fixed true mass is **intrinsic scatter**. Uncertainty in either measurement also contributes to the spread you see in a plot.

For a simple example, let $t$ be a true predictor and let the mean response be $2t+1$. We measure

$$
x=t+\delta_x,\qquad y=2t+1+\epsilon+\delta_y.
$$

Here $\delta_x$ and $\delta_y$ are measurement errors. The intrinsic deviation $\epsilon$ has standard deviation $s$. Evaluating the true line at the measured $x$ gives the residual

$$
y-(2x+1)=\epsilon+\delta_y-2\delta_x.
$$

A predictor reading that is too high by 0.5 shifts the residual down by 1. For independent errors with constant variances, the residual variance about this line is $s^2+\sigma_y^2+4\sigma_x^2$.

### Why a least squares fit can be too shallow

Suppose the true slope is $\beta$. Assume that all deviations have mean zero, constant variances and are independent of each other and of the true predictor. The population slope of a least squares regression of measured $y$ on measured $x$ is

$$
\frac{\operatorname{Cov}(x,y)}{\operatorname{Var}(x)}
=\beta\,\frac{\operatorname{Var}(t)}{\operatorname{Var}(t)+\sigma_x^2}.
$$

Predictor noise increases the denominator while leaving the covariance unchanged. As $\sigma_x$ increases, the slope moves toward zero. With correlated errors or a nonlinear relation, this formula need not apply. AstraFit models the [measurement process](#measurement-errors) and the distribution of true predictors together.

## What is fitted

The model follows the marginalization approach of
[Bartlett and Desmond](https://arxiv.org/abs/2309.00948) and multivariate
measurement-error regression as in [Kelly](https://arxiv.org/abs/0705.2774).
AstraFit treats rows as independent observations. For one row, let
$\xi$ be the true values of the predictors that have measurement error
in at least one row. By default, entirely exact columns enter the
equation as fixed covariates.

$$
\xi\sim \mathcal{N}(\mu,T)\mid H,\qquad
y_* = f_\theta(\xi)+\epsilon,\qquad
\epsilon\sim\mathcal{N}(0,s^2).
$$

$H$ is the intersection of linear intervals, complements of open
exclusions and any domain predicate in physical predictor units. Its population probability divides the density for every
row. A contrast can include exact covariates. An exact measurement in an
otherwise noisy column fixes that component for the row and informs the
population fit. There is no per-observation optimization over $\xi$.

### Mixing noisy and exact predictors

If an exact covariate $W$ predicts a noisy predictor's true value $X$,
ignoring that dependence can transfer part of the slope of $X$ to $W$.
Prediction accuracy alone can miss this error. With `population="joint"`, the
population coordinates $\xi$ include both $X$ and $W$. Before any cuts,
conditioning a joint Gaussian on the observed $w$ gives

$$
E[X\mid w]=\mu_X+T_{XW}T_{WW}^{-1}(w-\mu_W),\qquad
\operatorname{Var}(X\mid w)=T_{XX}-T_{XW}T_{WW}^{-1}T_{WX}.
$$

The measurement model then updates $X$ using its reading. The exact
coordinates have zero measurement error, contribute their density to the
joint fit and retain zero posterior variance. Physical support applies
to the joint population. A fixed Gaussian mixture naming every predictor
can encode a calibrated alternative. At least one predictor must be noisy.

Use this model when a continuous joint distribution is credible. A binary
indicator or fixed experimental setting may call for separate strata or a
different design. Check coefficient sensitivity. Raw joint log scores
include the density of $W$ only when $W$ is modeled, so do not rank those
scores against the default. Compare held-out conditional predictions.

### Measurement errors

For jointly Gaussian measurement errors, the observed predictor and
response noises may have row-dependent covariance

$$
S=\begin{pmatrix}S_x&c\\c^\top&\sigma_y^2\end{pmatrix}.
$$

A nonzero off-diagonal entry requires two symmetric, positive widths.
Asymmetric cells instead have an independent two-piece normal density.
For $r=\mathrm{true}-\mathrm{observed}$ and positive lower and upper
widths $a,b$, use

$$
p(r)=\frac{\sqrt{2/\pi}}{a+b}\exp[-r^2/(2w^2)],\qquad
w=a\ \text{if }r<0,\quad w=b\ \text{otherwise}.
$$

At $a=b$ this reduces to a normal density. Two zero widths encode a
deterministic measurement. A single zero is not a censoring model.
Intervals alone do not specify a likelihood. Check whether this mode-based
description is appropriate for published confidence intervals, quantiles
or logarithmically transformed data. With this convention the expected
observed response shifts from the true value by $\sqrt{2/\pi}(a-b)$.

## Integration

The fit averages over possible true predictor values. How AstraFit evaluates this average depends on the equation, errors and physical limits.

| Data and equation | Starting point | What to inspect |
|---|---|---|
| Linear relation and unrestricted symmetric Gaussian errors | Default fit | Analytic Gaussian calculation when available |
| Curvature across a predictor’s error bar | `integration="quadrature"` | [Row-level changes in the fit](#diagnosing-a-nonlinear-fit) |
| Narrow likelihood peak in a single unrestricted noisy predictor with symmetric errors | [Adaptive integration](adaptive.md) | Error estimates and node limits |
| Excluded intervals or a custom domain | Automatic quadrature | [Effective sample counts](domains.md#numerical-checks) |

With symmetric predictor errors and before applying physical limits,
$A=T+S_x$, the posterior mean and covariance of the true predictors are

$$
m=x-S_x A^{-1}(x-\mu),\qquad C=S_x-S_x A^{-1}S_x.
$$

The implementation evaluates the covariance in a positive semidefinite
form to reduce cancellation. With tangent $g=\nabla f_\theta(x)$ and
$\beta=S_x^+c$ (inverse on the noisy subspace), the measured response
conditional on the predictor measurements is Gaussian with

$$
u=f_\theta(x)+(g-\beta)^\top(m-x),\quad
V=s^2+\sigma_y^2-c^\top\beta+(g-\beta)^\top C(g-\beta).
$$

This is exact for a function affine in the uncertain predictors. With
one interval and symmetric errors, normal CDF differences yield the
normalization, conditional likelihood and truncated moments. In particular,
the conditional density is multiplied by $P(H\mid x,y)/P(H\mid x)$.
Only $P(H\mid x)$ and the predictor-conditioned moments are used for a
forecast. A measured response never determines the predicted mean at
fixed parameters. Intrinsic scatter is integrated separately from a
split-normal response by completing the square on each side of the mode.

For asymmetric predictors, simultaneous intervals, an asymmetric response
with a bound, or direct nonlinear integration with `integration="quadrature"`,
the engine uses scrambled
Sobol integration with common draws during optimization. It conditions
the Gaussian proposal using the wider side of each asymmetric predictor
bar, then reweights by the exact ratio of measurement kernels. Sequential
Gaussian projections draw within the allowable intervals and accumulate
truncation probabilities. The population normalization uses the same
sequence of constraints. This requires independent active contrasts.
Gaussian rows retain analytic integration whenever possible.

### Diagnosing a nonlinear fit

`fit.diagnostics["integration_method"]` describes how the equation was
evaluated. The default tangent mode warns for a nonlinear relation in
uncertain predictors. It checks the tangent at the predictor posterior mean
and one principal-axis standard deviation on each side. The largest absolute
deviation in units of predicted response SD is `max_tangent_error`.
Values above 0.25 or nonfinite probes warrant particular attention. Even
small local differences can miss distant response mass. For example, near
the bottom of a parabola the tangent has zero slope, yet predictor noise
changes the mean response. A numerical predictor integral can still use a
tangent for the response. Such fits report `tangent+quadrature`.

With direct quadrature the original function is evaluated at the latent
nodes. Inspect the largest row changes in negative log likelihood, mean
and SD with `fit.check_integration()`. A small average score change can
hide a large error on one observation. Repeat the fit at higher resolution
and with a different Sobol seed to check the effect on the fitted parameters.

The predictor effective count describes the weights conditional on measured
predictors. The `response_ess` column of the predictions measures how many
nodes contribute to the score after also accounting for the observed
response. For normalized predictor weights $w_j$ and conditional response
densities or event probabilities $L_j$, the effective count is
$(\sum_j w_j L_j)^2 / \sum_j (w_j L_j)^2$. The response weights are for
diagnostics only. Forecasts still condition only on predictors.

Zero marks rows without a numerical response integral, including predictions
without an observed response. For mixtures the reported count is the smallest
among components, even those with low probability. The fit reports the
smallest applicable count in `min_response_effective_samples` and warns for
rows below four (`low_response_rows`). The threshold is a heuristic.
All sampled points can miss a narrow peak. These counts measure concentration
of numerical weights and have a different meaning from posterior chain ESS.

### Independent normal grid

For one noisy predictor with symmetric measurement widths and unrestricted
support, `integration="normal_grid"` gives an independent deterministic
calculation. Additional exact predictors are allowed outside the population.
The grid needs one population coordinate, so use quadrature for a joint
population that also models exact covariates. At each Gaussian
component the engine evaluates the nonlinear equation at equally spaced
midpoints between −12 and +12 standard deviations of the conditional
predictor distribution. The weights are proportional to the standard normal
density there. The predictor marginal remains analytic. The conditional
location and scale vary differentiably with model parameters. Affine
equations retain their exact Gaussian calculation. For predictive simulation
with this method, latent draws come from the continuous conditional Gaussian,
so quantiles are independent of node spacing at fixed parameters.

Use a power of two from 64 upward. The default 512 points have spacing
0.046875 conditional SD. Doubling the count halves the spacing and leaves
the range unchanged. The integration nodes are independent of the seed.
Compare the scores at fixed parameters first, then refit at different
resolutions with the same observations. The deterministic check returns
one row regardless of the number of requested seeds.

```python
fixed = fit.check_integration(integration="normal_grid", samples=2048)
comparison = fit.sensitivity({
    "sobol": {"integration": "quadrature", "samples": 2048, "seed": 73},
    "grid": {"integration": "normal_grid", "samples": 512},
    "denser": {"integration": "normal_grid", "samples": 2048},
})
```

In normal-grid scores `grid_tail_risk` flags rows where the omitted Gaussian
tail probability times a bound on the response density or event probability
exceeds one millionth of the computed score on the probability scale.
`grid_tail_risk_rows` counts these flags. Compare flagged scores with an
independent integral over a wider range. This bound concerns truncation
alone. It cannot diagnose sub-grid peaks or justify finite moments.

[Adaptive integration](adaptive.md) uses the same eligibility rules as
`normal_grid`. It subdivides the likelihood integral around response
structure while keeping the predictor-only forecast separate.

### Refitting on doubled grids

For more general numerical integrals, including several noisy predictors,
use `checked = fit.refine_integration(max_samples=8192)` on training data.
This creates a new fit. Starting at twice the configured point count, it
refits with direct quadrature and the original seed, keeping a fixed grid
throughout each optimization. The cap must be a power of two at least
twice the original count. An analytic-only fit needs no refinement.

Each candidate is rescored **at its own fitted parameters** using half
the points and again using the full count with seed incremented by one.
Both joint and conditional log likelihoods must agree to `tolerance=0.05`
per row and `total_tolerance=0.5` in the sum, in natural log units. The
optimizer must converge and the reported minimum effective counts across
the three grids must reach four. If these checks fail, the count doubles
again. Budget exhaustion raises `RuntimeError`. Inspect
`checked.diagnostics["integration_refinement"]["attempts"]` for the history.

The checks can miss structure absent from every grid. They test scores at
the optimum and give no bound on parameter shifts, predictive tails,
evidence or accuracy elsewhere in the posterior. Compare independent
references for demanding problems. Subsequent draws use the chosen grid.
For validation, keep held-out responses out of the choice of resolution.
The helper rejects fits with attached cross-validation results. Conversely,
`checked.cross_validate()` rejects a full-data-refined grid. Choose a fixed
resolution in advance or determine it separately inside each training fold.

### Predictive moments near singularities

For a positive predictor with nonzero density arbitrarily close to zero,
the mean of $1/x$ diverges even if the fitted likelihood is stable. A
nonnegative constraint still allows this divergence. A physically justified
strictly positive lower limit can change that conclusion.

`moment_risk` flags possible poles involving noisy inputs in denominators,
negative or variable powers and tangent functions. It also flags numerical
predictions with at least 32 nodes when one node contributes more than
half of the resolved variance of the measured response signal.
`moment_risk_rows` counts flagged observations. A compound denominator
may be safe despite a warning, and a finite set of probes cannot establish
existence of a mean or variance. Treat flagged means and SDs as finite-rule
summaries. Verify the support and check predictive quantiles with
`draws.predictive_interval(...)` when a posterior is available. Review
whether the input model justifies the assumed support before adding a cut.

For the simple cases `1/x`, `x**-1` and a nonzero numeric literal divided
by `x`, AstraFit suppresses the divergent moments when a noisy predictor's
Gaussian support or linear interval reaches zero. On such rows the true
and measured means and measured SD are `NaN`. The measured-response
likelihood remains available. A mean-based score or SD coverage requiring
an undefined moment is also unavailable. Exact nonzero measurements retain
their forecasts. For more complicated expressions, exclusions or callable
domains the diagnostic is a warning only.

## Gaps and callable support

Let $p$ be the untruncated population density, $L_x$ the predictor
measurement likelihood and $L_y$ the conditional response likelihood
including measurement covariance. Define

$$
A=\int_H p,\qquad B=\int_H p L_x,\qquad C=\int_H p L_x L_y .
$$

The row log likelihoods are $\log C-\log A$ (joint),
$\log B-\log A$ (predictors) and $\log C-\log B$ (conditional).
The predictive distribution uses the weights of $B$. A fixed mixture
uses the sum of component integrals with original component probabilities
for each of $A,B,C$ before division. Its surviving population weights
are proportional to component probability times allowed mass. Exact
covariates outside the population enter all three integrals as constants.
For any exact cell inside the population, $B,C$ use the observed value
and its population density while $A$ integrates that predictor.

For one constrained direction and a Gaussian affine update, sum interval
probabilities in log space before and after conditioning on the response.
Combine truncated moments with both within-interval and between-interval
variance. For numerical integration, draw inside each allowed interval
combination separately, including its probability in the weight. Sum the
stratum estimates. A categorical draw selects an interval for analytic
predictive simulation. Numerical simulation uses the fitted predictor
weights.

For a domain callback, freeze both Sobol rules in physical space. The
reference population $q$ is standard normal in training coordinates.
For $A$ sample the constrained reference. For $B,C$ start with its Gaussian
conditional distribution given the measurements, retaining the marginal
measurement density, sequential truncation factors and split-error
correction. Multiply each rule by the fixed allowed indicator and
$p(\xi)/q(\xi)$. The density ratio includes all population coordinates,
even exact cells. This identity follows by substituting $q(p/q)$ for $p$.
The mask and proposal stay constant as population parameters move.
Derivatives of the finite sums pass through the log densities, weights
and response model. A known mixture instead uses each fixed component as
its own reference. The same fixed method handles dependent projections
introduced by exclusions. See [numerical checks](domains.md#numerical-checks)
for failure thresholds and limitations.

Zero-weight rejected points are replaced by supported points before
equation evaluation, retaining zero weight. Initialization, coefficient
scaling and rank diagnostics use a supported node or the conditional mean
of one allowed interval when gaps or a callable restrict the population.
An average across disjoint intervals need not be a feasible input.

## Estimation and local errors

Training data determine numerical standardization. The likelihood includes
the predictor density Jacobian. The initial fit uses least squares. With
linear bounds alone, initialization, numerical coefficient scaling and tangent
expansion use predictor posterior means under a reference standard normal
in training coordinates. Exact cells remain fixed. We express the tangent
relative to measured inputs for noise conditioning. Direct integration
evaluates the equation on latent draws. Neither path clips measurements.
L-BFGS-B then optimizes the integrated density
with gradients from PyTorch. The default MAP priors are independent normals
for coefficients (mean zero and SD 10), a normal on log scatter (median
scatter 0.4, log SD 1), normals for population means (reference center,
twice the reference width), normals on log population widths (reference
width as median, log SD 1), and LKJ(2) on the population correlation matrix.
A diagonal population omits the correlation parameters. A numerical ridge
of $10^{-9}I$ is added to the standardized population covariance.

If predictor references are omitted, their center and width are estimated
from the training values. The resulting evidence is empirical Bayes.
Specify external references for a fixed prior. Priors must be transformed
consistently when changing units or reparameterizing equations.

### Checking prior sensitivity

The default coefficient SD of 10 applies in the units of the equation.
For example, a trend of 0.5 per year with mean 10 in the year 2000 has
intercept −990 when expressed in raw calendar years. A zero-centered prior
with SD 10 strongly penalizes that intercept. Center time at a meaningful
epoch before specifying independent priors. Keeping the same numerical
priors after shifting the origin changes their meaning. To preserve a
physical prior, account for the induced dependence between intercept and
slope, or fit in the coordinates in which the prior was specified.

For a MAP fit with statistics enabled, the default summary shows the
ML coefficients and scatter used in model scoring alongside the MAP
estimates. Use `fit.ml_coefficients` and `fit.ml_intrinsic_scatter` to
inspect these values. Both are `None` when no ML scores were computed.
The equation, local errors, predictions and residual metrics describe
the selected estimator.

When both fits converge, inspect these entries in `fit.diagnostics`.

| Entry | Meaning |
|---|---|
| `map_ml_shifts` | Signed (MAP − ML) difference for each free coefficient divided by its local MAP standard error. Coefficients without a finite positive standard error are omitted. |
| `ml_log_likelihood_gain` | Joint log likelihood at the ML solution minus the joint log likelihood at the MAP solution, in nats. This includes any changes in scatter and population parameters. |
| `map_ml_disagreement` | Flags an absolute shift of at least two local standard errors, a gain of at least five nats, or a materially worse ML optimum. Returns `None` if no comparison was possible. |

The thresholds are prompts for review. They have no significance level.
An informative prior can legitimately move the fit. Check the prior scale,
bounds, alternative modes and integration settings before interpreting a
discrepancy. A lower likelihood at the ML solution calls for checking the
optimization. A small difference cannot establish that the priors or the
predictor distribution are appropriate. With `statistics=False`, no
auxiliary ML fit is run. Use `fit.sensitivity(scenarios)` to compare
scientifically plausible priors.

### Optimizer coordinates and curvature

Internal coordinates, in order, are free coefficients, natural log scatter,
standardized predictor means, natural logs of standardized population
widths and the strict lower triangle of a unit-diagonal factor (row order).
Normalize its rows to obtain $L$ and set $R=LL^\top$. The mode uses free
correlation entries as the correlation measure. The Jacobian
$\log J=(d+1)\log|R|/2$ enters the Laplace integral and the transformed
MCMC target. The reported mode omits this term.
The Hessian is of the negative log posterior for MAP or negative log
likelihood for ML. Invert the **full** Hessian before extracting the
coefficient and scatter block, and multiply the log-scatter row and column
by $s$. These are local delta-method estimates. No credible interval
for model choice or numerical integration error is included.

Optimum and curvature status are separate. An unsuccessful solver,
boundary or singular curvature suppresses corresponding uncertainty
and evidence estimates. Small sample sizes, multiple modes, data poorly
constraining the population, and proximity to coefficient bounds can
invalidate the one-mode approximation even at a successful optimum.
Free scatter is positive. A lognormal prior assigns no mass to
exactly zero intrinsic scatter.

## Ranking different equations

Let $Z_{XY}$ be the joint evidence and $Z_X$ the predictor-only evidence
using the same predictor prior and physical constraints. AstraFit computes

$$
\log Z_{Y\mid X}=\log Z_{XY}-\log Z_X,\quad
\log Z\simeq -F(\hat z)+\tfrac{k}{2}\log(2\pi)
             -\tfrac12\log|H_F|+\log J.
$$

$F$ includes normalized priors. The predictor-only term is zero in log
units for models with entirely exact predictors. The symbolic criterion
is $-2\log Z_{Y\mid X}+2\lambda C$, with original expression complexity $C$.
No Laplace evidence is reported for a pure ML fit.

For conditional AIC and BIC, separately maximize the joint and predictor-only
likelihoods with no prior. Let $D=-2(\ell_{XY}^{\max}-\ell_X^{\max})$ and
$q$ be the number of free equation coefficients plus one if scatter is estimated. The scores
are $D+2q$ and $D+q\log n$. These differences of information criteria use
the cancellation of the shared population parameter count. In general,
$D$ differs from the conditional deviance evaluated at the joint mode.
For a MAP result the AIC and BIC use the separate ML fits. Substituting the
displayed MAP estimates into a deviance plus penalty would give a different
quantity. The log evidence uses the prior and the Laplace approximation.
Do not compare the raw joint likelihoods of different predictor sets.

Cross-validation uses the original observation order in its output. Log
loss is the equally weighted negative conditional log density per row.
RMSE uses measured-response predictive means. Weighted RMSE uses inverse
predicted variances. Coverage reports the fraction within one predicted SD,
which need not be a 68% interval for skewed densities. Predictive moments
hold fitted parameters fixed.

Calibration intersects training-score lines in each fold. For every
distinct selection interval it scores the selected models on held-out
rows. It favors the simpler model at a tie and uses the first minimizing
interval. This tunes a selection rule over a fixed library. Evaluating
discovery requires new data or an outer split that includes search,
simplification and tuning inside its training portion.

## Weakly identified scatter

MAP is defined with respect to **log scatter**. A normalized custom density
on positive physical scatter contributes its log density plus log scatter
to this objective. The default lognormal prior can have substantial
influence near the measurement floor, especially for small samples.
The diagnostic `noise_scale` is the median predicted measurement SD after
subtracting the modeled intrinsic contribution in variance units. For
$N$ rows, core scatter $s$ and noise scale $u$, the weak-scatter warning
requires both $s\le u$ and $s^2\le 2\sqrt{2/N}(u^2+s^2)$. The latter
threshold is twice an approximate Gaussian standard error of a variance
estimate. Its accuracy can change with heterogeneous errors, fitted nuisance
parameters, censoring and heavy tails. Use it as a prompt to check sensitivity.
Try alternate scales and compare a fixed zero model where
supported. Fixed scatter contributes no free coordinate, penalty or prior.
At zero the response kernel is used directly when the propagated variance
also vanishes. Requiring positive response widths avoids singular conditional
densities on the integration grid. An ML estimate near zero is a boundary
case even if the finite log-scale cutoff was never reached. Symmetric
Hessian intervals can extend below zero and can have poor coverage.

The optional half-Cauchy prior with scale $A$ has density
$2/[\pi A(1+(s/A)^2)]$ on positive physical scatter. Its median is $A$.
After including the log-coordinate Jacobian, the negative log prior is
$\log\pi+\log\cosh(\log s-\log A)$. The implementation uses a stable
log-sum-exp calculation. MAP, Laplace evidence and sampling all use this
same normalized density in log coordinates. See the
[scatter prior guide](scatter-priors.md) for calibration, sensitivity
checks and cautions about exact detections.

The exponential and half-normal options use this same log-coordinate
Jacobian. Their physical medians determine their scales. See the
[quantile formulas](scatter-priors.md) for all four built-in families.

An exactly interpolated detection with exact predictors contributes a
density proportional to $1/s$. With a fixed equation and all other
measurements having positive widths, even one such detection yields a
divergent integral under a half-Cauchy, exponential or half-normal prior. A finite local mode can
coexist with this divergence. Free coefficients can change integrability,
but the joint objective can still be unbounded. AstraFit screens the fully
exact detections separately by bounded least squares, using the initial
coefficients as a starting point. For affine or tangent fits the screen also
includes exact responses whose noisy predictors all have zero slopes at
initialization, and rechecks the slopes at a candidate solution.
It treats a maximum absolute residual
within $10^{-12}$ times the largest absolute exact response (or one when
all are zero) as possible interpolation. The screen is conservative when
other rows or limits would rule out a zero-scatter fit. A local search
can also miss an interpolating solution. See the [API guide](api.md)
for the resulting restrictions on fits and scores.

## Mixtures and censoring

For a detected response, combine component densities by summation with
their prior probabilities. For an upper or lower limit, replace each
response density by the corresponding event probability. For a fixed
predictor mixture conditional on a physical bound H, normalize the
weighted sum of joint component densities restricted to H by the weighted
sum of the component gate probabilities. Forecast moments condition
only on predictors. Use total variance across components. See the
[observational guide](observation.md) for details.

## Device execution

Both devices evaluate the same likelihood in float64. DataFrame parsing,
measurement checks and scrambled Sobol generation run on CPU. The fit keeps
measurements, population parameters, integration nodes and differentiable
likelihood calculations on the requested device. CUDA uses batched triangular
solves for multivariate Gaussian updates. It checks factorization status on
the device and propagates nonfinite trials to the optimizer. Reductions,
factorization and optimizer stopping points can differ slightly between devices.

SciPy controls the least-squares initialization and L-BFGS-B search on CPU.
Each step sends a parameter vector and receives the objective and gradient.
PyTorch computes curvature on the chosen device. The small information
matrix returns to CPU for inversion, evidence checks and reporting.
Resampling indices, random proposals, SciPy truncated-normal quantiles,
chain diagnostics and plotting use CPU. Posterior sampling still runs a
sequential Python chain. Independent draws and candidate equations are
not distributed across GPUs.

The [device benchmark](../benchmarks/device.py) measures whole nonlinear MAP
fits, including transfers, optimization, the Hessian and fitted predictions.
It sets `statistics=False` to exclude auxiliary ML and evidence fits. It
uses one CPU thread, warms up each workload, synchronizes the GPU before
and after each timed fit, and reports median elapsed time and peak memory.
Small fits can spend more time on launches and synchronization than on
arithmetic. Large quadrature grids and vectorized second derivatives can
require substantial memory. Compare timings on your hardware and recheck
integration accuracy before reducing the sample count.

### Compare devices on your hardware

After the [benchmark setup](../benchmarks/README.md), use a CUDA-enabled
PyTorch build for a paired CPU and GPU timing.

```sh
python -m benchmarks.device --device cuda:0 --output runs/device.json
```

The command runs the [worked example](../examples/synthetic_data.csv)
and a generated dataset of 1,024 rows with seed 42. Each fit uses 512
quadrature samples per row. Each device gets one warm-up and three timed
fits per workload, with CPU first. Use `--device cpu` for a CPU-only check.

Before comparing timings, inspect convergence, warnings and
`vs_first_cpu` for every repeat. This check compares coefficients,
scatter, log likelihoods, standard errors, predictions and latent means
with the first timed CPU fit. The ratio of median wall times depends on
the model, data, hardware and thread settings. Record those settings
alongside the report.
