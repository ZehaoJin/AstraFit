"""Walkthrough notes for the public API. The site reads signatures from the package."""

API = {
    "fit": (
        "equation", "Fit one equation to a table.",
        "Supply the right-hand side and a DataFrame or column mapping. Use at least two rows "
        "and one detected response. The default estimates a posterior mode. Set `estimator='ml'` "
        "for maximum likelihood. Write expressions with unary signs, `+ - * / ** ^`, parentheses, "
        "and `log ln log10 exp sqrt square cube sin cos tan tanh abs Abs`. Fixed exponents "
        "must lie between −100 and 100. Nested powers in the exponent are rejected. "
        "For a numeric search expression, set `parameterize=True` and "
        "omit `parameters`. The returned `FitResult` includes predictions and diagnostics.",
    ),
    "general_fit": (
        "equation", "Call the same fitting function under its alternate name.",
        "This is an alias of `fit`. All inputs, defaults, automatic decisions and return values "
        "are identical. Existing scripts can use either name.",
    ),
    "from_arrays": (
        "measurements", "Build a fitting table from arrays.",
        "A vector of predictors becomes one column. A matrix has one row per response. "
        "DataFrames retain their index and column names. Other arrays get `x0`, `x1` and so on "
        "unless you supply distinct names. Pass a scalar or compatible array for symmetric "
        "widths, or a `(minus, plus)` tuple for split widths. Align pandas indexes and keep "
        "predictor error columns in the same order as the data.",
    ),
    "Model": (
        "equation", "Save an equation and its settings for reuse.",
        "Write the mean relation without the response or a noise term. AstraFit resolves "
        "symbols against the table at fit time. Declare coefficient names and enable "
        "`strict_names` to catch spelling mistakes. Use this constructor to override "
        "`complexity` with a finite nonnegative value. Call `model.fit(data)` to estimate parameters.",
    ),
    "Model.from_search": (
        "equation", "Turn a numeric equation into an unfitted model.",
        "AstraFit creates coefficient names and starting values from the numeric literals. "
        "Equal magnitudes share a coefficient unless you set `tie=False`. Zeros and numeric exponents stay fixed by default. "
        "Use `refit_exponents=True` to estimate fractional powers on positive bases. "
        "Original expression complexity carries over unless overridden. Pass other model "
        "settings here and fitting options to the subsequent `fit` call.",
    ),
    "Model.fit": (
        "optimizer", "Estimate the parameters of a saved model.",
        "Call-specific settings override saved starts, fixed values, bounds, priors, name "
        "checks and predictor restrictions. The same model can fit several datasets. "
        "Choose `cpu`, `cuda` or a visible GPU such as `cuda:0`. An unavailable GPU raises an "
        "error. Supplying `cv` fits all rows first, then computes held-out predictions.",
    ),
    "Model.cross_validate": (
        "compare", "Validate a saved equation directly on a table.",
        "Each training partition gets a fresh fit. This route uses ordinary fit defaults "
        "including `statistics=True`. Set it to `False` to skip auxiliary scores. "
        "Calling `cross_validate` on an existing fit instead defaults to `statistics=False`. "
        "Both routes return a `CVResult`.",
    ),
    "Bound": (
        "predictors", "Restrict a true predictor or a linear combination.",
        "Pass a predictor name or a mapping from names to finite weights with at least one "
        "nonzero entry. Supply at least one finite limit and keep the lower limit below the "
        "upper one. Both endpoints are included. Combine opposite limits in one interval. "
        "Noisy measurements can lie outside the interval. Exact values must be compatible.",
    ),
    "LowerBound": (
        "predictors", "Set an inclusive lower limit.",
        "Use `LowerBound('mass', 0)` to allow zero and positive true mass. A mapping of "
        "weights bounds a weighted sum instead. Pass the resulting `Bound` to `constraints`.",
    ),
    "UpperBound": (
        "predictors", "Set an inclusive upper limit.",
        "Use `UpperBound('fraction', 1)` to cap a true fraction at one. The lower side "
        "remains open. For two finite limits, use one `Bound` with both endpoints.",
    ),
    "GaussianMixture": (
        "predictors", "Supply a calibrated population of noisy predictors or all predictors.",
        "Pass this object as `population`. For K components and D modeled predictors, supply "
        "positive weights summing to one, K × D means and K symmetric positive definite "
        "D × D covariance matrices in physical units. All entries must be finite. Components "
        "stay fixed. Physical cuts reweight them by surviving mass. Omit `reference` priors.",
    ),
    "GaussianMixture.components": (
        "predictors", "Align mixture tensors with the equation’s predictor order.",
        "Request the mixture names in the required order. The result contains weights, "
        "reordered means and covariance matrices with both axes reordered. Tensors use "
        "double precision and default to CPU. A fit supplies its selected device automatically.",
    ),
    "Prior": (
        "optimizer", "Supply a custom prior for a coefficient or free scatter.",
        "Pass a normalized log density in physical units through `priors` or `scatter_prior`. "
        "Include the normalization over any allowed interval. For positive scatter, AstraFit "
        "adds the change of variables to log scatter. ML skips priors. Callable priors require "
        "running without checkpoints.",
    ),
    "complexity": (
        "equation", "Count the operations and operands in an expression.",
        "The parser counts expression nodes before simplification, including repeated "
        "occurrences. The limit is 512 nodes. Complexity enters symbolic penalties and "
        "ranking ties. AIC and BIC use the count of free response parameters.",
    ),
    "simplify": (
        "equation", "Simplify algebra while preserving sensitive operations.",
        "Numeric constants stay fixed. Safe expressions can be factored. For operations "
        "such as division by a variable, the parser preserves the original evaluation "
        "order so cancellation cannot silently remove an invalid input such as zero in `x/x`.",
    ),
    "parameterize": (
        "equation", "Convert numeric constants to adjustable coefficients.",
        "Eligible literals become `p0`, `p1` and so on. These names are reserved during "
        "conversion. Squares keep their sign restriction. Zeros and numeric powers stay fixed by default. "
        "Set `refit_exponents=True` to give each fractional literal power its own coefficient. Use "
        "`tie=False` for independent occurrences. Where safe, the converter can combine "
        "adjacent scalar factors and redundant offsets. Inspect the returned `Template`.",
    ),
    "Template": (
        "equation", "Inspect a search expression after conversion.",
        "Use `parameterize` to obtain the expression, original complexity and coefficient "
        "seeds together. The seeds let you compare the converted equation with its source "
        "before refitting changes the values.",
    ),
    "Template.key": (
        "equation", "Compare templates under coefficient renaming.",
        "For unguarded expressions with up to five slots, AstraFit compares permutations "
        "of coefficient names. Larger expressions use their symbolic form. Domain-sensitive "
        "expressions keep their operation tree. Matching keys are a grouping heuristic.",
    ),
    "deduplicate": (
        "equation", "Keep one simple representative per search template.",
        "Pass an iterable of numeric equations. Each is parameterized using the same "
        "`tie` and `refit_exponents` settings. The least complex source wins per key, with the first occurrence "
        "winning a tie. The result is a list of `Template` objects.",
    ),
    "FitWarning": (
        "results", "Review a fitting or comparison assumption.",
        "This Python warning highlights risks such as a large MAP versus ML discrepancy, "
        "skewed measured predictors, imported fixed powers, excluded exact inputs or a nonlinear tangent. "
        "Read `result.diagnostics['warnings']` for details and compare plausible alternatives.",
    ),
    "FitResult": (
        "results", "Inspect one fitted equation.",
        "Obtain this object from `fit`. Check `converged` and `diagnostics` first. A fit can "
        "converge at a boundary or have singular curvature, leaving local errors or evidence "
        "unavailable. Validation, sensitivity refits, bootstrap and posterior draws are opt-in.",
    ),
    "FitResult.summary": (
        "results", "Display estimates, local errors, scores and warnings.",
        "Use `print(result.summary())` for a plain text report or leave the call as the "
        "last expression in a notebook cell for formatted tables. The summary reflects "
        "the scores already computed, including CV log loss after validation. AIC and BIC "
        "use ML estimates, which can differ substantially from the displayed MAP estimates.",
    ),
    "FitResult.latex": (
        "results", "Export the fitted mean equation as LaTeX.",
        "The string includes the response and equals sign without math delimiters. "
        "Use `error=True` for local standard errors on free coefficients. Fixed values "
        "have no error term and unavailable errors show `N/A`. Report scatter separately.",
    ),
    "FitResult.plot_residuals": (
        "results", "Check standardized residuals against measured means.",
        "Each point is a detected response. Its vertical coordinate is the observed "
        "value minus the predicted measured mean, divided by the predicted measured SD. "
        "The plot uses the training data. Supply a Matplotlib axis or let AstraFit create one.",
    ),
    "calibrate_scatter": (
        "optimizer", "Set a prior using a scientifically chosen quantile.",
        "Supply a positive threshold in response units and its prior probability. "
        "Choose exponential, half_normal, half_cauchy or lognormal. Only lognormal "
        "uses log_sd. Pass the returned dictionary to fit with ** or to sensitivity.",
    ),
    "scatter_prior_mass": (
        "optimizer", "Inspect the implied probability below a scatter threshold.",
        "Use a nonnegative value in response units and the same named scatter prior "
        "keywords as fit. Omit them for the default lognormal.",
    ),
    "FitResult.refine_integration": (
        "likelihood", "Refit with doubled Sobol grids until scores stabilize.",
        "For training fits using tangent or quadrature, compare row and total log "
        "scores at each refitted solution across grid sizes and scrambles. Inspect "
        "integration_refinement in diagnostics. Failure to meet the checks at "
        "max_samples raises an error. Use check_integration for fixed parameters.",
    ),
    "FitResult.check_integration": (
        "likelihood", "Check numerical accuracy at the fitted parameters.",
        "With `samples=None`, the check doubles the configured count. "
        "Fit Builder uses `integration='auto'`, which requests adaptive integration for an eligible nonlinear fit "
        "and quadrature otherwise. Auto rounds the doubled count up to a valid power of two, with at least 64 points for adaptive integration. "
        "Read the selected rule from `checks.attrs['integration']` on the returned table. The default requests "
        "direct quadrature with each seed and reports changes in mean NLL, worst-row NLL "
        "and measured means and SDs. Use `integration=\'normal_grid\'` for an independent "
        "deterministic comparison or `adaptive` to refine narrow peaks. Analytic calculations report zero points. Restricted regions "
        "add joint likelihood and support checks. To see whether estimates move, use `sensitivity`.",
    ),
    "FitResult.sensitivity": (
        "results", "Refit the same data under named alternatives.",
        "Map each scenario name to overrides of `initial`, `prefit`, `starts`, `priors`, `scatter_prior`, `scatter_median`, "
        "`scatter_log_sd`, `fixed_scatter`, `reference`, `eta`, `estimator`, `population`, "
        "`integration`, `samples`, `seed` or `robust`. Fixing scatter clears an inherited "
        "scatter prior. Each refit skips auxiliary scores. Compare convergence, coefficients, "
        "scatter, its change from the original fit, NLL and warnings.",
    ),
    "FitResult.predict": (
        "predict", "Predict responses at new measurements.",
        "Supply the new widths and any within-row correlations or covariances. Training "
        "scales and device carry over. Predictors trained as exact must stay exact. "
        "Omitting y drops `observed` and `nll`. Censoring requires y thresholds. With "
        "`return_latent=True` the report also includes `latent_means`, `latent_sd` and "
        "`min_effective_samples`. Fitted parameters stay fixed.",
    ),
    "FitResult.bootstrap": (
        "intervals", "Resample whole observations and refit.",
        "Start with a converged MAP or ML fit. Each resample keeps uncertainties and "
        "censoring with its row. Refit with the original estimator and fresh training "
        "scales, skipping auxiliary scores. Failed refits are excluded and boundary fits "
        "are flagged. At least two successful refits are required. Inspect failures "
        "before using percentile intervals.",
    ),
    "FitResult.sample_posterior": (
        "intervals", "Draw from the joint posterior after a converged MAP fit.",
        "Use at least one free coordinate, two chains, eight retained draws per chain and "
        "nonnegative warmup. The multimodal sampler accepts optional mode_starts, a list "
        "of free coefficient mappings. Check chain occupancy and switches. The default `blocked` sampler adds a log-scatter move after "
        "each joint attempt when scatter is free. Both `blocked` and `mixed` choose an "
        "independent Student-t proposal 70% of the time and a local walk otherwise. "
        "`random_walk` uses only local steps. If the inverse Hessian cannot supply the "
        "proposal scale, AstraFit estimates a diagonal scale. With at least 200 warmup steps "
        "and 30 per free coordinate, each chain updates its independent proposal halfway through warmup.",
    ),
    "Draws": (
        "intervals", "Inspect posterior samples or successful bootstrap refits.",
        "Obtain this object from `sample_posterior` or `bootstrap`. Both methods condition "
        "on the selected equation. Examine diagnostics before taking quantiles. The methods "
        "can return intervals even when the diagnostics contain warnings.",
    ),
    "Draws.intervals": (
        "intervals", "Summarize each parameter with three quantiles.",
        "Choose a level strictly between zero and one. The result gives lower, median and "
        "upper values for equal-tail posterior credible intervals or percentile bootstrap "
        "intervals. Fixed quantities have identical endpoints.",
    ),
    "Draws.scatter_upper_limit": (
        "intervals", "Report a one-sided posterior upper limit on intrinsic scatter.",
        "Choose a probability strictly between zero and one. Check convergence and prior "
        "sensitivity first. A positive lower quantile alone does not prove a detection.",
    ),
    "Draws.plot": (
        "intervals", "Inspect mixing or the distribution of refits.",
        "Choose a column of `samples`. Posterior draws produce separate chain traces. "
        "Bootstrap draws produce a histogram. Supply a Matplotlib axis to reuse a figure "
        "or use the returned axis.",
    ),
    "Draws.predictive_interval": (
        "predict", "Simulate pointwise intervals at new predictor measurements.",
        "Pass fresh errors and any correlations or covariances. Each parameter draw yields "
        "one simulation per row. `signal` includes parameter and latent predictor variation. "
        "`true` adds intrinsic scatter. `measured` also adds instrument noise before censoring. "
        "Use a level between zero and one. A separate seeded stream drives the simulations.",
    ),
    "FitResult.cross_validate": (
        "compare", "Refit a fixed equation on training folds.",
        "Choose a fold count or one aligned, nonmissing label per input row. For a count, "
        "AstraFit permutes row numbers using `random_state` and takes remainders to assign "
        "balanced folds. Each training set needs at least two rows and a detection. "
        "A failed optimization stops the call. Success sets `cv`, updates `cv_` scores "
        "and returns a `CVResult`.",
    ),
    "CVResult": (
        "compare", "Inspect validation for one fixed equation.",
        "Every row receives a forecast from a fit that excluded it. Metrics pool those "
        "predictions in original row order. If the equation itself was discovered from the "
        "data, evaluate the discovery procedure separately using `nested_validate`.",
    ),
    "FitResult.score": (
        "compare", "Read one score or evaluate a custom criterion.",
        "Use a key from `stats` or a function of one fit. Aliases include `aic_cond` for "
        "`aic`, `bic_cond` for `bic`, `bic_i_cond` for `neg2log_evidence`, "
        "`conditional_evidence` for `log_evidence` and `cv_log_loss` for `cv_nll`. "
        "`symbolic`, `bic_sr` and `bic_i_sr` add twice a finite nonnegative penalty "
        "times complexity to `neg2log_evidence`. Compute validation before using CV scores.",
    ),
    "EquationLibrary": (
        "compare", "Collect candidate equations for a shared response.",
        "Supply a string, an iterable or a labeled mapping of equations or `Model` objects. "
        "Unlabeled candidates receive IDs beginning at `M0001`. Each model must use the "
        "same target. Call `simplify()` explicitly to group equivalent specifications.",
    ),
    "EquationLibrary.from_pysr": (
        "equation", "Import and simplify an existing symbolic search.",
        "Accepts an estimator’s `equations_` table, a DataFrame, CSV or compressed CSV. "
        "Supply an `equation` column for a single response. Optional `complexity` and "
        "`loss` columns guide representative selection. Conversion uses `tie` and runs "
        "`simplify()` automatically. Use `refit_exponents=True` for estimated fractional powers "
        "on positive bases. Check fixed exponents and repeat same-data search in each training fold. "
        "Reading a saved table requires no Julia process.",
    ),
    "EquationLibrary.search_archive": (
        "equation", "Retrieve a copy of the original search table.",
        "The archive preserves duplicate rows, original order and extra metadata. "
        "A directly constructed library returns `None`. Use `lineage` to connect a retained "
        "template to its source rows.",
    ),
    "EquationLibrary.simplify": (
        "equation", "Group duplicates and update the library in place.",
        "Explicit models keep the first representative with matching simplified form and "
        "settings. For search tables the first occurrence of each exact string is retained, "
        "then templates are grouped by key. Lower source complexity wins, followed by "
        "lower loss and earlier row position. The method returns the library itself.",
    ),
    "EquationLibrary.validate_templates": (
        "equation", "Compare converted predictions with the original search.",
        "For each distinct source expression in an imported archive, evaluate the original "
        "and the template at its initial values on the supplied data. The method returns "
        "`True` on agreement and raises on nonfinite originals or a mismatch beyond the "
        "tolerances. Agreement is local to the tested inputs and seeds.",
    ),
    "EquationLibrary.fit": (
        "compare", "Fit a library with optional parallelism and checkpoints.",
        "A positive `n_jobs` above one uses threads and preserves library order. Set "
        "`strict=True` to raise candidate fitting errors. Plain shared predictor bounds "
        "apply where all their variables appear. With gaps or a domain each restriction "
        "must apply to the candidate. Set `checkpoint` to a local directory to cache "
        "converged fits. Use `resume=False` to refit. Only standard models without callable "
        "priors or domain callbacks support checkpoints. CV runs separately and is recomputed.",
    ),
    "EquationLibrary.nested_validate": (
        "compare", "Test the complete selection procedure on untouched outer folds.",
        "Use counts or labels aligned with the original rows for both splits. By default "
        "inner CV ranks fixed candidates by a `cv_` score or callable. A `discover` function "
        "must return a library with the same target from each outer training table. A "
        "finite nonnegative `penalties` grid repeats discovery inside inner splits, using MAP "
        "with statistics, `cv_nll` and automatic direction. The first minimum selects the "
        "penalty for the outer training fit. Mark a previously imported, independent library with `archive_independent=True` or supply training-only discovery. Inspect `score_source` and `same_inputs`.",
    ),
    "Results": (
        "compare", "Review a batch before selecting an equation.",
        "Use `fits[label]` for an individual result and `len(fits)` for the number of "
        "returned fits. A returned fit can still have convergence warnings. Check fitting "
        "and validation failures separately before comparing candidates.",
    ),
    "Results.cross_validate": (
        "compare", "Validate every returned fit on the same folds.",
        "The method updates and returns the batch. Failed validations are recorded in "
        "`cv_failures` and their CV scores become unavailable. Set `statistics=True` "
        "with MAP to compute training-fold evidence for `calibrate()`.",
    ),
    "Results.calibrate": (
        "compare", "Find a complexity penalty for a fixed library.",
        "First run MAP validation with `statistics=True` and identical folds. Each fold "
        "minimizes `neg2log_evidence + 2 × penalty × complexity` on its training rows. "
        "AstraFit evaluates every interval of penalties giving distinct winners and "
        "marks the first minimum of held-out NLL in `chosen`. Use outer validation to "
        "evaluate the tuned rule.",
    ),
    "rank": (
        "compare", "Sort fits by a score and break ties by lower complexity.",
        "Supply a batch, mapping or iterable with identical target, observed values, indexes "
        "and censoring. Named CV criteria require matching folds. Joint scores require common measurements. "
        "Log likelihoods and log evidences are maximized by default. Use `comparison='structural'` "
        "for common inputs, or `'predictive'` to allow different features. Other "
        "scores and callables are minimized unless overridden. Unconverged or nonfinite "
        "entries are skipped unless `include_failed=True`. Inspect `n_omitted`, `warnings`, "
        "`score_basis`, `population` and `integration_method` alongside the score.",
    ),
    "Results.rank": (
        "compare", "Rank candidates in this batch.",
        "Accepts the same `comparison`, `maximize`, `penalty` and `include_failed` options as `rank`. "
        "The default selects smaller BIC first. Check `score_basis` before associating an ML score "
        "with MAP coefficients. Review warnings and omitted candidates. For held-out performance, run "
        "`cross_validate()` and then rank by `cv_nll` or `cv_rmse`.",
    ),
    "pareto_front": (
        "compare", "Find the trade-off between score and expression complexity.",
        "Uses the options and score direction of `rank`. A candidate drops out if another "
        "is at least as good on both measures and strictly better on one. Exact ties remain. "
        "The returned table is ordered by complexity.",
    ),
    "Results.pareto_front": (
        "compare", "Extract the nondominated candidates in this batch.",
        "Choose the criterion and optional `maximize`, `penalty` or `include_failed` "
        "settings as for `rank`. Inspect the resulting table to see what improvement "
        "each increase in expression complexity buys.",
    ),
    "Results.plot_pareto": (
        "compare", "Plot the score and complexity of each candidate.",
        "Uses the ranking options and connects the nondominated points. Pass a Matplotlib "
        "axis to add the plot to an existing figure. The method returns the axis.",
    ),
    "NestedResult": (
        "compare", "Inspect predictions and decisions from nested validation.",
        "Use the outer predictions and pooled metrics to assess performance. A winner’s "
        "selection score comes from its training partition. Inspect the per-fold choices, "
        "eligible candidates, failures and search history to understand variation.",
    ),
    "NestedResult.stability": (
        "compare", "Count selections by exact equation text.",
        "The table shows `wins`, `fraction` across all outer folds, `eligible_folds` and "
        "`fraction_when_eligible`. Different settings sharing the same equation text count "
        "together. Algebraically equivalent spellings can count separately. These frequencies "
        "describe sensitivity to the split.",
    ),
}

# Each group lists the public attributes stored on an instance. Properties have API entries.
OUTPUTS = {
    "Model": [
        (
            "equation", "fixed_exponents refitted_exponents",
            "Imported fixed numeric powers and coefficient names for refitted powers. "
            "A named equation bypasses numeric search conversion.",
        ),
        (
            "equation", "equation target parameters strict_names",
            "The right-hand side, response name and coefficient declarations determine "
            "how symbols match columns. If names are inferred, missing indexed predictors "
            "such as `x_2` raise an error. A repeated coefficient name shares one value.",
        ),
        (
            "optimizer", "initial fixed bounds priors",
            "Saved starting values, constants, coefficient limits and MAP priors. A vector "
            "of starts follows free-coefficient order. Fixed coefficients cannot also have "
            "starts, bounds or priors.",
        ),
        (
            "predictors", "constraints exclude domain",
            "Linear limits, open gaps and a Boolean predicate intersect in physical predictor "
            "units. A nonempty exclusion or domain requires quadrature mode.",
        ),
        (
            "compare", "complexity",
            "Optional override used in comparisons. If missing, the fitted result uses the "
            "input expression’s node count.",
        ),
    ],
    "Bound": [
        (
            "predictors", "weights lower upper",
            "The limits enclose the weighted sum of true predictors. A single predictor "
            "name becomes a mapping with weight one. An omitted endpoint is unbounded.",
        ),
    ],
    "Prior": [
        (
            "optimizer", "logpdf",
            "A twice-differentiable function of a scalar PyTorch tensor. Return the "
            "normalized log density on the same device and preserve automatic differentiation.",
        ),
    ],
    "GaussianMixture": [
        (
            "predictors", "names weights means covariances",
            "Names set the axis order of the means and covariance matrices. The validated "
            "numeric arrays are read-only copies. Weights describe component probabilities "
            "before physical cuts.",
        ),
    ],
    "Template": [
        (
            "equation", "fixed_exponents refitted_exponents",
            "Fixed numeric powers and separate coefficient names created by `refit_exponents=True`.",
        ),
        (
            "equation", "original equation initial complexity",
            "The original string and its node count accompany the converted expression "
            "and a dictionary of coefficient seeds. Use these to check predictions before "
            "and after conversion.",
        ),
    ],
    "FitResult": [
        (
            "results", "ml_coefficients ml_intrinsic_scatter",
            "Maximum-likelihood estimates for AIC and BIC when available. A value of `None` "
            "means no corresponding score fit is available.",
        ),
        (
            "results", "model device estimator converged",
            "The original model, resolved compute device, estimator and solver status. "
            "Check the warnings even when the optimizer converged.",
        ),
        (
            "results", "coefficients fitted_equation intrinsic_scatter complexity",
            "The coefficient dictionary includes fixed values. The fitted mean equation "
            "substitutes estimates. Intrinsic scatter is a separate standard deviation in "
            "response units. Complexity describes the expression chosen for scoring.",
        ),
        (
            "results", "covariance standard_errors parameter_errors scatter_error",
            "Local covariance and its square-root diagonal cover free coefficients and "
            "free physical scatter. Coefficient errors also appear as a dictionary. Fixed "
            "scatter has error zero and no covariance row. Unavailable errors appear as `NaN`.",
        ),
        (
            "optimizer", "coordinates hessian",
            "The fitted vector and objective curvature use internal coordinates, including "
            "log scatter and standardized population coordinates when fitted. A boundary "
            "or unsuccessful solve can leave the Hessian unavailable.",
        ),
        (
            "predictors", "population_mean population_covariance",
            "Population moments in original units before physical cuts. A fixed mixture "
            "combines within-component and between-component variation. Both fields are "
            "`None` when all predictors are exact.",
        ),
        (
            "predictors", "latent_means latent_sd",
            "Row-by-row estimates of true predictors conditional on predictor measurements "
            "and fitted parameters. Exact cells keep the observed value and zero spread.",
        ),
        (
            "predict", "predictions",
            "Training rows with `true_mean`, `measured_mean`, `measured_sd`, `observed`, "
            "`nll`, `tangent_error`, `response_ess`, `moment_risk` and optional `grid_tail_risk` and `censoring`. The measured SD includes "
            "predictor uncertainty, intrinsic scatter and instrument noise at fixed parameters.",
        ),
        (
            "likelihood", "log_likelihoods log_likelihood joint_log_likelihood",
            "The table gives `joint` and `conditional` log densities for each row. "
            "`log_likelihood` sums the conditional terms for y given measured predictors. "
            "`joint_log_likelihood` also includes the predictor density.",
        ),
        (
            "results", "stats",
            "Includes `n`, `k` (free response parameters), `complexity`, `intrinsic_scatter`, "
            "`log_likelihood`, `joint_log_likelihood`, `rmse`, `wrmse`, `nll`, `coverage` and "
            "`bias`. The comparison keys `aic`, `bic`, `log_evidence` and `neg2log_evidence` "
            "are `NaN` when unavailable. Optional components are `joint_log_evidence`, "
            "`predictor_log_evidence`, `ml_joint_log_likelihood`, `ml_predictor_log_likelihood` "
            "and `ml_conditional_deviance`. Validation adds metrics prefixed by `cv_`.",
        ),
        (
            "results", "diagnostics",
            "Review `map_ml_disagreement`, `map_ml_shifts` and `ml_log_likelihood_gain`. "
            "Check `population`, `predictor_skewness`, `recommended_integration`, `fixed_exponents` "
            "and `refitted_exponents`. Inspect `warnings`, `message`, `device`, `scatter_prior`, `iterations`, `gradient`, "
            "`boundary` and `logdet`. Check `coefficient_rank`, `coefficient_condition` and "
            "`weak_direction` for dependent effects. Integration checks include `affine`, "
            "`max_tangent_error`, `integration_samples` and `min_effective_samples`. Gaps "
            "or a domain can add `support_strata`, `min_log_allowed_mass` and "
            "`min_population_effective_samples`. Check `low_response_rows`, `moment_risk_rows`, "
            "`grid_tail_risk_rows`, `noise_scale`, `weak_scatter`, `sign_aliases` and `start_disagreement`.",
        ),
        (
            "compare", "cv",
            "Initially `None`. Passing `cv` during fitting or running validation on this "
            "result stores a `CVResult` with held-out predictions and training fits.",
        ),
    ],
    "Draws": [
        (
            "intervals", "method samples",
            "The method is `posterior` or `bootstrap`. Rows are indexed by chain and draw "
            "or successful resample. Columns include coefficients, `intrinsic_scatter` and "
            "any fitted population means, SDs and free correlations in physical units.",
        ),
        (
            "intervals", "diagnostics",
            "Both methods report `seed` and `warnings`. Bootstrap tracks `requested`, "
            "`successful`, `failures` and `boundaries`. Posterior runs list `sampler`, "
            "`chains`, `warmup`, `draws`, `proposal_scale`, `moves` and joint `acceptance`. "
            "Acceptance outside 10–80%, `rhat` above 1.01 or `ess_bulk` or `ess_tail` "
            "below 400 sets `converged` to false. Parameter checks skip fixed quantities.",
        ),
    ],
    "CVResult": [
        (
            "compare", "predictions fits",
            "The prediction table retains input row order and adds each row’s `fold` "
            "label. Use that label to look up the corresponding training fit.",
        ),
        (
            "compare", "metrics",
            "Mean conditional negative log likelihood (`nll`) uses all rows. Detections "
            "supply `rmse`, inverse-variance weighted `wrmse`, mean observed minus "
            "predicted `bias` and `coverage` within one predicted measured SD.",
        ),
    ],
    "EquationLibrary": [
        (
            "equation", "target models",
            "All candidates share the target name. The model mapping uses the supplied "
            "labels or automatically assigned IDs.",
        ),
        (
            "equation", "lineage",
            "Maps candidates to original equations and marks each chosen representative "
            "with `selected`. Imported archives include `source_row`, `source_rows`, "
            "`template_key`, `tie`, `initial`, `complexity` and `loss`.",
        ),
    ],
    "Results": [
        (
            "compare", "fits failures cv_failures lineage",
            "Fits and error messages are keyed by candidate ID. Fitting exceptions and "
            "validation exceptions are recorded separately. Lineage copies the mapping "
            "from the library at fitting time.",
        ),
        (
            "compare", "resumed",
            "IDs restored from JSON checkpoints. Reuse depends on the model, data, index, "
            "options, device, package sources and dependency versions. Restoration checks "
            "the checksum and joint likelihood. Corrupt entries raise even with `strict=False`. "
            "Use `resume=False` to refit. Custom model subclasses, callable priors and domain "
            "callbacks require disabling checkpoints.",
        ),
    ],
    "NestedResult": [
        (
            "compare", "predictions metrics",
            "The selected equations predict each untouched outer row once. The pooled "
            "`nll`, `rmse`, `wrmse`, `coverage` and `bias` evaluate the selection procedure.",
        ),
        (
            "compare", "selections fits candidates",
            "Each outer fold records the winning ID, equation, penalty, training score "
            "and split sizes. The fits mapping holds each winner. The candidates table "
            "lists eligible models in selection order.",
        ),
        (
            "compare", "lineage failures tuning",
            "Search history and errors use `(outer_fold, inner_fold)` keys, with `None` "
            "for the full outer training set. A penalty grid produces tuning rows with "
            "the selected candidate, validation NLL and row count per inner fold and penalty.",
        ),
    ],
}
