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

$H$ is the intersection of the requested linear intervals in physical
predictor units. Its population probability divides the density for every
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

## Estimation and local errors

Training data determine numerical standardization. The likelihood includes
the predictor density Jacobian. The initial fit uses least squares with
measured predictors fixed. L-BFGS-B then optimizes the integrated density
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
$\log J=(d+1)\log|R|/2$ enters the Laplace integral only.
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
The scatter parameter is positive. A lognormal prior assigns no mass to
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
$q$ be the number of free equation coefficients plus scatter. The scores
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
