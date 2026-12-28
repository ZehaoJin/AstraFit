"""Guide text for af.fit keywords. The site reads default values from the package."""

# Each entry gives a walkthrough stage, the effect of omission, details and an
# independent keyword example. Names in examples stand for the reader's columns
# or coefficients.
FIT = {
    "target": (
        "measurements",
        "AstraFit reads the response from the column named `y`.",
        "Supply one continuous response. Use its column name for error bars and instrument "
        "covariances too. The response cannot appear on the right-hand side of the equation.",
        'target="luminosity"',
    ),
    "errors": (
        "measurements",
        "AstraFit reads error columns and treats missing error columns as exact.",
        "Likely unused error headers are reported in diagnostics. An explicit entry overrides that variable’s columns. Supply a width, column name, "
        "vector, (minus, plus) tuple or N × 2 array. Otherwise a complete `_std_minus` and "
        "`_std_plus` pair wins for each row. The aliases `_std_-` and `_std_+` also work. "
        "Choose one naming convention per variable. Two blanks fall back to `_std`, then zero if "
        "that column is absent. Two zeros mean exact. One missing side or one zero is invalid.",
        'errors={"x": 0.03, "y": (0.10, 0.05)}',
    ),
    "correlations": (
        "measurements",
        "Measurement errors are independent unless you supply correlations or covariances.",
        "Use a scalar, column or vector for within-row correlations. For two noisy measurements, "
        "ρ must be strictly between −1 and 1 to keep the matrix positive definite. "
        "AstraFit multiplies each correlation by both measurement widths. An exact cell "
        "therefore gives zero covariance. These are instrument effects, separate from "
        "the population correlations learned across rows.",
        'correlations={("x", "y"): 0.3}',
    ),
    "covariance": (
        "measurements",
        "AstraFit builds the measurement covariance from widths and any supplied correlations.",
        "Supply off-diagonal values in the product of the two variables’ units. Use each "
        "pair once across `covariance` and `correlations`. Nonzero covariance requires "
        "positive symmetric widths on that row. The correlation matrix of noisy cells "
        "must be positive definite.",
        'covariance={("x", "y"): 0.0005}',
    ),
    "censoring": (
        "measurements",
        "Every response is treated as a detection.",
        "Supply a column name or labels `detected`, `upper` and `lower`. A limit uses "
        "the probability of a reading below or above the threshold in the response "
        "column. Limits require symmetric response errors. Every training set needs a "
        "detection. Log loss includes limits, while residual metrics use detections only.",
        'censoring="status"',
    ),
    "parameters": (
        "equation",
        "Names matching columns are predictors. Other ordinary names become coefficients.",
        "Declare one name or an ordered list including fixed coefficients. All other "
        "symbols must be columns. Reusing a name shares a coefficient. An absent indexed "
        "predictor such as `x_3` raises unless explicitly declared as a coefficient. "
        "`intrinsic_scatter` is reserved.",
        'parameters=["a", "b"]',
    ),
    "strict_names": (
        "equation",
        "An unrecognized ordinary name can silently become a fitted coefficient.",
        "Enable this check to catch misspelled column names. Every symbol must be a "
        "column or a declared coefficient. Supply `parameters` for named coefficients. "
        "Explicit parameter lists already require every remaining symbol to be a column.",
        "strict_names=True",
    ),
    "parameterize": (
        "equation",
        "Numeric constants in the equation retain their written values.",
        "Enable for an equation from a numeric search. AstraFit creates coefficient "
        "slots such as `p0` and `p1` with starting values from the literals, leaves "
        "zeros and numeric exponents fixed by default and can combine redundant constants. It retains the original "
        "complexity. Omit `parameters` in this mode.",
        "parameterize=True",
    ),
    "refit_exponents": (
        "equation",
        "Numeric powers from a search stay fixed by default.",
        "With `parameterize=True`, enable this to refit each fractional literal power "
        "from its own seed. Integer powers stay fixed. Require positive bases for "
        "fractional powers. Keep independently known powers fixed. Repeat discovery "
        "inside training folds if the same observations informed the search.",
        "refit_exponents=True",
    ),
    "tie": (
        "equation",
        "When parameterizing, equal numeric magnitudes initially share a coefficient.",
        "With `parameterize=True`, set this to false to give repeated literals separate "
        "slots before simplification. Unary signs stay in the expression. For ordinary "
        "named equations, write different names to fit independent coefficients.",
        "tie=False",
    ),
    "fixed": (
        "equation",
        "All equation coefficients are free to vary.",
        "Map coefficient names to finite values. Fixed coefficients stay in the equation "
        "and leave the optimization and covariance matrices. Omit those names from "
        "`initial`, `bounds` and `priors`. Use `fixed_scatter` for intrinsic scatter.",
        'fixed={"b": 0.0}',
    ),
    "bounds": (
        "equation",
        "Free coefficients have no lower or upper limits.",
        "Map each coefficient to an increasing (lower, upper) pair. Use `None` for an "
        "open-ended side and `fixed` for a known value. AstraFit truncates Gaussian "
        "priors to these bounds. A solution on a bound can suppress local errors "
        "and Laplace evidence.",
        'bounds={"a": (0, None)}',
    ),
    "constraints": (
        "predictors",
        "No linear limits are imposed on true predictor values.",
        "Use inclusive intervals, an `af.Bound` or a list of bounds on weighted sums. "
        "The mapping accepts `None` for an unbounded end. Noisy readings can fall outside "
        "the interval. Exact violations raise. Combine parallel limits in one bound and "
        "keep active contrasts independent after fixing exact cells.",
        'constraints={"x": (0, 1)}',
    ),
    "exclude": (
        "predictors",
        "No gaps are removed from the allowed predictor ranges.",
        "Remove open intervals in physical units. Endpoints remain eligible, overlapping "
        "gaps merge and `None` allows an unbounded side. Exact values inside a gap raise. "
        "AstraFit allows up to 64 combinations of remaining intervals. Nonempty exclusions "
        "select quadrature when integration is omitted and reject explicit tangent mode.",
        'exclude={"x": [(0.4, 0.6)]}',
    ),
    "domain": (
        "predictors",
        "Only the supplied linear limits and exclusions restrict true inputs.",
        "A trusted function receives a dictionary of predictor tensors in physical units. "
        "Return a Boolean tensor of the same shape and device as one predictor. Apply "
        "the rule pointwise and deterministically without mutating inputs. It intersects "
        "all other limits. AstraFit selects quadrature and rejects explicit tangent mode.",
        'domain=lambda v: v["x"]**2 + v["z"]**2 <= 1',
    ),
    "population": (
        "predictors",
        "AstraFit learns a joint Gaussian for predictors with measurement error.",
        "The full model learns means, widths and correlations before physical cuts. "
        "`diagonal` omits correlations. Supply an `af.GaussianMixture` for fixed external "
        "weights, means and covariances for noisy inputs or all predictors. Use `joint` "
        "to learn a Gaussian including exact covariates. Their measurement errors stay zero. "
        "Skew in noisy inputs can mimic curvature. Check `predictor_skewness` and compare "
        "an externally calibrated population before interpreting a new physical term.",
        'population="diagonal"',
    ),
    "reference": (
        "predictors",
        "Training means and sample standard deviations set the population prior scales.",
        "Supply (center, positive width) per modeled predictor. The MAP prior on its mean "
        "has that center and twice the width as its SD. The population width has that "
        "median and log SD 1. Constant noisy columns need a positive reference scale. "
        "Fixed mixtures supply their own scales and reject reference priors.",
        'reference={"x": (0.5, 0.25)}',
    ),
    "eta": (
        "predictors",
        "The LKJ(2) prior favors weaker correlations in a fitted full population.",
        "Use a finite shape greater than one. Larger values concentrate the prior "
        "toward the identity correlation matrix. This affects MAP with free population "
        "correlations. It does not set instrument correlations.",
        "eta=4.0",
    ),
    "integration": (
        "likelihood",
        "AstraFit uses a local tangent unless gaps or a domain require quadrature.",
        "Quadrature evaluates nonlinear equations at possible true inputs. Affine "
        "relations can still use analytic formulas. Split predictor errors, multiple "
        "active limits or a bound with a split or censored response can require Sobol "
        "points even in tangent mode. Nonlinear tangents trigger a warning. Both `adaptive` for narrow peaks and the deterministic `normal_grid` require one unrestricted population coordinate with symmetric errors. Exact covariates must stay outside this population.",
        'integration="quadrature"',
    ),
    "samples": (
        "likelihood",
        "Default quadrature uses 512 scrambled Sobol points.",
        "Use a power of two. Sobol quadrature requires at least 2 points and normal or adaptive grids require at least 64. Analytic calculations skip the grid and "
        "report zero integration samples. Low effective sample counts trigger a warning. "
        "Adaptive integration can add nodes. Check a denser grid with `result.check_integration()` or refit to compare estimates.",
        "samples=2048",
    ),
    "seed": (
        "likelihood",
        "A fixed seed controls Sobol scrambling and dispersed optimizer starts.",
        "AstraFit reuses the same integration sequence across optimizer steps. Changing "
        "the seed can help assess numerical sensitivity. Cross-validation, posterior "
        "sampling and bootstrap have separate random controls.",
        "seed=73",
    ),
    "robust": (
        "likelihood",
        "Intrinsic residuals follow one Gaussian distribution.",
        "Supply a fixed outlier probability strictly between 0 and 1 and a width ratio "
        "greater than 1. AstraFit mixes a broader Gaussian with the ordinary scatter "
        "component. Both share the same mean. This requires positive intrinsic scatter.",
        "robust=(0.05, 5.0)",
    ),
    "fixed_scatter": (
        "likelihood",
        "AstraFit estimates positive intrinsic scatter jointly with the other parameters.",
        "Supply a finite nonnegative width in response units to remove the scatter "
        "coordinate and its prior. Omit `scatter_prior`. Fixing scatter at zero requires "
        "positive response widths on every observed row and conflicts with `robust`.",
        "fixed_scatter=0.12",
    ),
    "estimator": (
        "optimizer",
        "Maximum a posteriori estimation combines the joint likelihood and priors.",
        "MAP finds a mode in log scatter when scatter is free. Choose `ml` for maximum "
        "likelihood without prior terms. ML retains parameter bounds and physical "
        "restrictions. Laplace evidence and posterior sampling require MAP.",
        'estimator="ml"',
    ),
    "priors": (
        "optimizer",
        "Free MAP coefficients use independent normal priors centered at zero with SD 10.",
        "These priors use the fitted units and origin. Center large offsets such as years "
        "at a meaningful reference before choosing scales. Supply (mean, positive SD) pairs or `af.Prior(logpdf)` per free coefficient. "
        "Normal priors are automatically truncated and normalized at coefficient bounds. "
        "Custom log densities must be normalized on the allowed interval and twice "
        "differentiable using PyTorch operations in physical units.",
        'priors={"a": (1.5, 0.4)}',
    ),
    "scatter_prior": (
        "optimizer",
        "Free MAP scatter uses a lognormal prior. ML and fixed scatter omit it.",
        "Choose `lognormal`, `exponential`, `half_normal`, `half_cauchy` or an `af.Prior` normalized on positive "
        "physical scatter. AstraFit adds the log-coordinate Jacobian for a custom density. "
        "If exact detections can be interpolated, the screen can reject ML and named "
        "priors with positive density at zero or withhold AIC and BIC for lognormal MAP.",
        'scatter_prior="half_cauchy"',
    ),
    "scatter_median": (
        "optimizer",
        "The built-in scatter priors have median 0.4 in response units.",
        "Supply a positive scale. It is also the half-Cauchy scale. For free scatter "
        "even under ML or a custom prior, it controls initialization and numerical "
        "limits on log scatter, set to the natural log of this value plus or minus 25.",
        "scatter_median=0.15",
    ),
    "scatter_log_sd": (
        "optimizer",
        "The lognormal prior has standard deviation 1 on the natural-log scale.",
        "A larger positive value spreads prior mass across a wider range of scatter "
        "at the same median. Leave this at 1 for other named families. "
        "Use `result.sensitivity(...)` to assess dependence on the prior.",
        "scatter_log_sd=2.0",
    ),
    "initial": (
        "optimizer",
        "Free coefficients normally start at 1 before the least-squares prefit.",
        "If 1 is outside or on a bound, AstraFit uses the midpoint of finite bounds or "
        "one unit inside a single limit. Supply finite values within bounds by name or "
        "in free-parameter order. Imported numeric templates provide their own seeds. "
        "Set `prefit=False` to retain your coefficients for the first joint step.",
        'initial={"a": 1.5, "b": 0.2}',
    ),
    "prefit": (
        "optimizer",
        "Bounded least squares refines starting coefficients at feasible predictor values.",
        "A successful prefit replaces the initial coefficients. A failed attempt leaves "
        "the starting values in place. Free scatter starts at the larger of the residual "
        "root mean square and one tenth of `scatter_median`.",
        "prefit=False",
    ),
    "starts": (
        "optimizer",
        "AstraFit tries one initial solution and retries a failed solve once.",
        "Additional starts first reflect feasible coefficient signs, then use seeded perturbations. Converged "
        "solutions take priority, then the lowest objective. The retry resets free "
        "scatter to `scatter_median` and correlation coordinates to zero. The same "
        "policy applies to auxiliary fits.",
        "starts=3",
    ),
    "max_iter": (
        "optimizer",
        "Each L-BFGS-B search allows up to 600 iterations.",
        "Set a positive integer. The solver can stop earlier. AstraFit requires both "
        "SciPy success and a maximum absolute projected gradient below 0.01. If no "
        "coordinates are free, it evaluates the fixed model directly.",
        "max_iter=1200",
    ),
    "device": (
        "optimizer",
        "AstraFit uses CPU double precision even when a GPU is available.",
        "Use `cuda` for the current NVIDIA GPU or `cuda:N` for a visible zero-based "
        "index. An unavailable request raises an error. PyTorch evaluates the likelihood "
        "and derivatives on the chosen device. SciPy directs optimization on the CPU. "
        "Predictions and follow-up analyses inherit the device.",
        'device="cuda:0"',
    ),
    "statistics": (
        "results",
        "AstraFit runs auxiliary fits as needed for evidence, AIC and BIC.",
        "MAP compares joint and predictor-only Laplace evidence. AIC and BIC use "
        "separate ML optima. Compare `ml_coefficients` and `ml_intrinsic_scatter` to the MAP estimates. "
        "Exact predictors need no predictor-only fit. Disable "
        "this option to skip comparison scores while keeping predictions, diagnostics "
        "and local standard errors when available.",
        "statistics=False",
    ),
    "cv": (
        "compare",
        "The initial fit uses all rows and skips cross-validation.",
        "Supply a fold count or one label per observation. Each split needs at least "
        "two training rows and a detection. Integer fold counts use shuffled assignments "
        "with random state 42. For a different split seed or training-fold evidence, "
        "call `result.cross_validate(...)` separately.",
        "cv=3",
    ),
}
