# Changelog

## 1.4.2

- Report the ML coefficients and scatter behind AIC and BIC alongside
  the displayed MAP estimates. Flag large shifts and joint likelihood gaps.
- Issue `FitWarning` for consequential modeling choices. Rankings show
  the estimator, score basis, integration method, population, per-fit
  warnings and counts of omitted candidates.
- Screen noisy training measurements for strong skewness. Suggest
  population sensitivity checks and flag exact covariates outside the
  predictor population.
- Recommend an eligible integration rule for nonlinear fits. Use
  `check_integration(integration="auto")` for a fixed-parameter check.
- Report numeric powers in imported search models. Optionally re-estimate
  fractional literal powers with `refit_exponents=True`.
- Update the guides, teaching examples and Fit Builder. Existing fitting
  defaults and scoring objectives are unchanged.

## 1.4.1

- Set a scatter prior from a quantile in response units with
  `calibrate_scatter` and inspect it with `scatter_prior_mass`. Add
  exponential and half-normal families and screen for exact interpolation.
- Resolve narrow likelihood peaks with `integration="adaptive"` for one
  unrestricted population coordinate with symmetric errors. Keep response
  information out of predictions. Flag unresolved rows and tail risk.
- Refit more general numerical models on doubled Sobol grids with
  `refine_integration`. Check joint and conditional scores at fixed
  parameters with both a smaller grid and an independent scramble.
- Explore separated posterior solutions with `sampler="multimodal"`,
  optional `mode_starts` and per-chain occupancy and transition checks.
  Local errors and Laplace evidence remain local to the fitted solution.
- Add these choices to Fit Builder. Keep the existing fit and sampling defaults.

## 1.4.0

- Use `population="joint"` to learn how noisy predictors depend on exact
  covariates. A fixed Gaussian mixture can also include every predictor.
  Exact values stay fixed. The original default still models noisy columns
  alone and flags mixed designs for review.
- Distinguish structural and predictive comparisons. Require matched
  measurements for joint scores and record which data informed discovery.
  Nested validation of imported searches requires fresh discovery inside
  the folds or an explicit declaration of an independent archive.
- Screen for weak scatter using the predictive noise scale and sample
  size. Report the variance threshold used by the warning.
- Keep exact inputs fixed during tangent differentiation, including at a
  square-root endpoint. Update the Fit Builder and comparison examples.

## 1.3.0

- Add deterministic `integration="normal_grid"` for unrestricted curves
  with one noisy predictor and symmetric predictor errors. Flag low
  response-weight counts, possible tail loss and unstable moments.
- Warn about nonlinear tangents. Check fixed-parameter log likelihoods,
  predictions and dispersions across integration settings.
- Check for conflicting starts and separated sign solutions. Report the
  noise scale and a posterior upper limit for scatter. The default
  lognormal scatter prior is unchanged.
- Extend the Fit Builder with numerical checks and upper limits.

## 1.2.3

- Check the likelihood near zero intrinsic scatter for both direct ML fits
  and the auxiliary ML fit used by AIC and BIC. Retry interior solutions
  and withhold unreliable scores when the check fails.
- Maximize joint log scores in rankings and Pareto comparisons.
- Preserve literal zeros, powers and sign restrictions in imported equations.
  Replace a literal zero with a named coefficient to fit a term from zero.
- Include likely unused error headers in diagnostics. The Fit Builder prints
  warnings even when full diagnostics are disabled.

## 1.2.2

- Improve exploration of small intrinsic scatter. The new default
  `sampler="blocked"` follows each joint move with a separate Metropolis
  update when scatter is free. This costs an additional target evaluation
  per iteration plus a one-time proposal setup. Seeded draws change.
- Use `sampler="mixed"` to replay v1.2.1 or `sampler="random_walk"` for
  older chains. The fit builder and extended benchmark expose all three.
  The joint acceptance check remains unchanged. Per-chain move counts now
  include separate scatter attempts and accepts.
- Test lower-tail probabilities and joint moments against independent
  integration on data with noisy predictors and weak scatter.

## 1.2.1

- Improve mixing for joint posterior draws with noisy predictors and free
  scatter. The default Metropolis sampler mixes local steps with independent
  Student-t proposals. Targets, draw budgets and diagnostic thresholds are
  unchanged. Seeded draws change. Set `sampler="random_walk"` for the old kernel.
- Report per-chain move counts. Check posterior moments and convergence
  against an independent noisy-line calculation and a bounded analytic law.
  The extended benchmark accepts `--require-diagnostics` to fail on warnings.

## 1.2.0

- Combine `constraints`, open `exclude` intervals and trusted `domain`
  predicates on true predictors in physical units. Coefficient `bounds`
  remain separate. See the [example](examples/physical_domain.py).
- Single-axis Gaussian exclusions use normalized interval sums. More
  general fits integrate over supported points. Callable domains use
  fixed points with differentiable population weights on CPU or CUDA.
- Prediction, sampling, refits and comparison carry the restrictions.
  Checkpoints include exclusions and reject domain callbacks. The
  [domain guide](docs/domains.md) covers diagnostics and limits.
- The [fit builder](website/README.md) generates open exclusions and
  Boolean functions from comparisons using your own predictor names.
  It selects quadrature when either option is active.

## 1.1.0

Existing calls still use CPU. Pass [`device="cuda"`](docs/api.md#cpu-and-nvidia-cuda)
or a visible GPU index such as `device="cuda:0"` to run double-precision
likelihoods, latent integration and derivatives on an NVIDIA GPU. Check
`result.device` for the resolved device. A CUDA request fails explicitly
if the GPU is unavailable.

- Prediction, uncertainty calculations, equation comparisons and validation
  inherit the selected device. The numerical optimizer and tabular results
  stay on CPU. Checkpoints distinguish device choices.
- The offline fit builder offers a device selector. The quickstart accepts
  `--device cuda`. The [synchronized benchmark](benchmarks/device.py)
  compares fits on the same host with identical input data.
- Source archives now include the README walkthrough and offline video.

## 1.0.0

The first stable release brings together the changes below.
It includes bundled synthetic examples, simulation runners, a worked
notebook and an offline code generator. Coefficient Jacobians now use
bounded row blocks. Fits reject misaligned pandas fold labels and error
bars. Invalid tangent proposals are rejected during posterior sampling.

The [scatter prior study](docs/scatter-priors.md) compares ten choices.
Choose `scatter_prior="half_cauchy"` to allow more probability near zero
at the same median. This improved recovery for some weak signals and
increased estimation error in other designs.

### Migrating from 0.1.0

- Existing `fit`, `general_fit`, `Model` and `EquationLibrary` calls retain
  their defaults. A missing `x_3` now raises the same error as a missing
  `x3`. If it really denotes a coefficient, include it in `parameters`.
  Set `strict_names=True` with explicit parameters for custom schemas.
- Tangents under active bounds use feasible reference means. This can
  change nonlinear approximate fits. Compare with direct quadrature.
  Measurements still enter the likelihood in their original units.
- Domain-sensitive simplification may keep more terms and search
  candidates. Review `lineage`, template checks and local rank warnings.
- The default scatter prior is unchanged. It can drive weakly constrained
  estimates upward. Inspect [simulation results](docs/validation.md).
  Near-zero ML scatter may now have an unavailable standard error.
- With free scatter, interpolation of fully exact detections can make
  likelihood estimates unbounded. If the numerical check finds such an
  interpolation, ML and the named half-Cauchy fit raise an error.
  Lognormal MAP remains available with AIC and BIC omitted.
- Cross-validation comparisons check fold agreement. Comparisons with
  response limits require matching thresholds and censoring labels.
  Uncertainty summaries condition on the specified equation.

## 0.5.0

Added domain-preserving equation evaluation, better identifiability
diagnostics, PySR source metadata, parallel model fits, resumable numerical
checkpoints, nested validation, discovery callbacks and selection stability.

## 0.4.0

Added upper and lower response limits, Gaussian contamination for intrinsic
scatter and externally calibrated Gaussian predictor mixtures.

## 0.3.0

Added pairs bootstrap, joint posterior sampling and convergence diagnostics,
parameter and predictive intervals, plots, multiple optimizer starts and
integration checks.

## 0.2.0

Added simulation benchmarks, fixed scatter including zero with positive
response errors, custom physical scatter priors, sensitivity refits and
numerical boundary diagnostics. Improved invariance to response units.

## 0.1.1

Corrected indexed predictor validation and constrained initialization.
The nonlinear example retains its intrinsic scatter estimate near 0.110.

## 0.1.0

Initial implementation of nonlinear measurement-error regression,
conditional model scores, fixed-form cross-validation and PySR import.
