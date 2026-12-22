# Regression model and comparison scores

## What is fitted

The model follows the marginalization approach of
[Bartlett and Desmond](https://arxiv.org/abs/2309.00948) and multivariate
measurement-error regression as in [Kelly](https://arxiv.org/abs/0705.2774).
AstraFit adapts the SRBH pipeline to arbitrary tables. Observations are
independent across rows. For one row, let $\xi$ be the true values of the
predictors that have measurement error in at least one row. Entirely exact
columns enter the equation as fixed covariates.

$$
\xi\sim {\cal N}(\mu,T)\mid H,\qquad
y_* = f_\theta(\xi)+\epsilon,\qquad
\epsilon\sim{\cal N}(0,s^2).
$$

$H$ is the intersection of linear intervals, complements of open
exclusions and any domain predicate in physical predictor units. Its population probability divides the density for every
row. A contrast can include exact covariates. An exact measurement in an
otherwise noisy column fixes that component for the row and informs the
population fit. There is no per-observation optimization over $\xi$.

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
with a bound, or direct nonlinear integration, the engine uses scrambled
Sobol integration with common draws during optimization. It conditions
the Gaussian proposal using the wider side of each asymmetric predictor
bar, then reweights by the exact ratio of measurement kernels. Sequential
Gaussian projections draw within the allowable intervals and accumulate
truncation probabilities. The population normalization uses the same
sequence of constraints. This requires independent active contrasts.
Gaussian rows retain analytic integration whenever possible.

The default tangent mode diagnoses nonlinearity at the predictor posterior
mean and one principal-axis standard deviation on each side. It reports
the largest absolute difference from the tangent divided by predicted
response SD. A value above 0.25 triggers a warning. This diagnostic can
miss singularities. With direct quadrature, the original nonlinear function
is evaluated on latent draws. Increase the sample count and vary the seed
to assess integration error. A finite set of draws cannot certify well-defined
moments of a function with a pole. Choose constraints and starting values
so the equation has a valid domain. Review poor effective sample counts.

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
are proportional to component probability times allowed mass. Entirely
exact covariates enter all three integrals as constants. For an exact
cell in an otherwise uncertain predictor, $B,C$ use the observed value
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
to this objective. The standard lognormal prior is unchanged. Its pull can
be substantial near the measurement floor, especially for small samples.
The warning when the estimate falls below the median lower response width
is a heuristic. Try alternate scales and compare a fixed zero model where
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
[scatter prior study](scatter-priors.md) for calibration, coverage
and cautions about exact detections.

An exactly interpolated detection with exact predictors contributes a
density proportional to $1/s$. With a fixed equation and all other
measurements having positive widths, even one such detection yields a
divergent integral under the half-Cauchy prior. A finite local mode can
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

### Measured example

On one Linux host with an NVIDIA A100-SXM4-80GB, Python 3.12.0 and
PyTorch 2.5.1+cu124, we ran `python -m benchmarks.device --device cuda:0`.
We set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS`
to 1. Each fit used 512 quadrature samples per row. Times are medians of
three runs after one warm-up per device and dataset, with CPU timed first.

| Data | CPU (one thread) | A100 | CPU time / GPU time |
| --- | ---: | ---: | ---: |
| Worked example, 240 rows | 3.864 s | 0.451 s | 8.58 |
| Generated data, 1,024 rows, seed 42 | 22.561 s | 0.509 s | 44.32 |

All fits converged. Across the measured GPU runs, the largest absolute
differences from the first CPU fit for each dataset were below
`3.1e-13` for coefficients, `2.4e-14` for intrinsic scatter and `4.6e-12`
for log likelihood. These measurements describe these two workloads on
one host. The ratios depend on CPU thread count, hardware, model and data.
