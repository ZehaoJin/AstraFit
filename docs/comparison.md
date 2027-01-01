# Comparing equations after a search

Decide what you want to learn before choosing a score. A comparison between two equations specified in advance answers a different question from a test of the search that discovered them.

| Question | Approach |
|---|---|
| Which fixed equation predicts new responses most accurately? | Compare [held-out scores](#rank-a-fixed-set-of-equations) on common folds. |
| Does one term improve the relation? | Use [matched measurements](#choose-the-comparison-target) in both fits. |
| How well will the selected equation predict after the next search? | Repeat [discovery and tuning](#include-discovery-and-tuning) inside training folds. |

## Fit and resume a batch

```python
import astrafit as af
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
x = np.linspace(-1, 1, 60)
data = pd.DataFrame({"x": x, "y": 1 + x + 0.7*x**2 + rng.normal(0, 0.12, len(x))})
models = af.EquationLibrary({"line": "a+b*x", "curve": "a+b*x+c*x**2"})
fits = models.fit(data, n_jobs=2, checkpoint="fits-cache")
print(fits.resumed, fits.failures)
print(fits.rank("bic")[["id", "score"]])
```

`n_jobs` defaults to one. Larger positive integers use a thread pool to
fit candidates in parallel. Output order follows the library. Threads
share memory and native math libraries. Benchmark the worker count on
your own problem. Consider `torch.set_num_threads(1)` before large
batches. The returned results retain their training data and diagnostics.
Small numerical differences can change the final printed digits across
worker counts. Compare numerical estimates with a tolerance.
Cross-validation runs separately after the full-data fits.

`checkpoint` names an optional local directory. Each converged fit writes
one JSON file using an atomic rename. Run the same call again to reuse
completed fits, or set `resume=False` to refit. The cache key covers the
data and index, model ID and settings, fit options, package sources and
dependency versions. Keep the folder private. Files contain fitted
coordinates, curvature, diagnostics and scores. Checksums detect accidental
damage. Use a trusted directory because a checksum cannot certify authorship.
Restoration builds a fresh model from the current inputs and verifies its
joint likelihood. Corrupt entries raise an error. Failed fits and CV folds
are recomputed. Custom model subclasses, domain callbacks and callable priors require running
without checkpoints. For very large libraries, use stable IDs and smaller
batches to limit memory use.

Exclusions participate in checkpoint identity. Domain functions may capture
external state, so checkpointing with one raises an error, even with
`resume=False`. Use the same deterministic, thread-safe function in all folds.
Shared linear bounds alone keep their legacy per-equation filtering. With
`exclude` or `domain`, each candidate must support all named restrictions.
Missing predictors are failures. Inspect `fits.failures` and
`fits.cv_failures` or pass `strict=True` for fitting errors. Set model-specific
rules explicitly if candidate predictors differ.

## Rank a fixed set of equations

Continue with the two fits above. Cross-validation refits each candidate on the training rows of each fold. The remaining rows supply its prediction errors.

```python
fits.cross_validate(folds=5)
print(fits.failures, fits.cv_failures)

ranked = fits.rank("cv_rmse")
print(ranked[["id", "cv_rmse", "cv_nll", "complexity"]])
print(ranked.attrs["omitted"])
```

Lower `cv_rmse` means smaller root mean squared prediction errors in response units. Lower `cv_nll` means the model assigns more probability density to the held-out measurements on average. A good mean prediction can still come with poorly estimated uncertainty.

The **Pareto front** keeps an equation if no competitor is at least as good on both score and complexity and strictly better on one of them. To express an explicit preference, supply a custom scoring function.

```python
def score(fit):
    return fit.stats["cv_rmse"] + 0.01 * fit.complexity

front = fits.pareto_front("cv_rmse")
print(front[["id", "cv_rmse", "complexity"]])
print(fits.rank(score)[["id", "score"]])
```

The example produces the following rounded values.

| Equation | Held-out RMSE | Complexity | Custom score |
|---|---:|---:|---:|
| Line | 0.233 | 5 | 0.283 |
| Curve | 0.098 | 11 | 0.208 |

Both equations lie on the Pareto front. The line is simpler and the curve predicts better. At 0.01 response units per unit of complexity, the curve’s gain in accuracy outweighs its penalty. If you tune this weight on the data, [include that tuning in validation](#include-discovery-and-tuning).

### Check templates and score direction

Search conversion keeps literal zeros and, by default, all numeric exponents
fixed. Thus `0*x1` retains the measurement without fitting an effect,
and `(2*x)**2` keeps the multiplier squared. A search that proposes `2*x**2`
has an unrestricted multiplier. The two families must remain distinct even
when their initial predictions agree. For a free term starting at zero or an
adjustable exponent, use a named model such as `af.Model("a*x**b", initial={"a": 2, "b": 1.7})`.
Check the predictor domain before freeing a fractional power.

**Was the exponent estimated from the same observations?** If a search
estimated both numbers in `1.99*x0^1.5043`, treating 1.5043 as known can
understate the amplitude uncertainty. A fixed exponent contributes no free
parameter to AIC or BIC. Fits imported with fixed powers issue a
`FitWarning`. The lineage records the imported template. Diagnostics and
the ranking table show which exponents the fit actually estimated. For
example, `fixed={"p1": 1.5}` overrides the imported seed for slot `p1`
and moves that power into `fixed_exponents`. If you supply `initial`
yourself, include only free parameters.

For a positive base, use `refit_exponents=True` to estimate fractional
literal powers jointly with the other coefficients. Inspect the conversion
and initial values before fitting.

```python
import astrafit as af
import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
x = rng.uniform(1, 10, 100)
data = pd.DataFrame({"x0": x, "y": 2*x**1.5 + rng.normal(size=len(x)), "y_std": 0.02})
table = pd.DataFrame({"equation": ["1.99*x0^1.5043"]})
library = af.EquationLibrary.from_pysr(table, refit_exponents=True)
print(library.lineage[["original", "template", "initial", "refitted_exponents"]])
library.validate_templates(data)
results = library.fit(data, strict=True)
print(results.rank()[["id", "refitted_exponents", "k", "bic", "warnings"]])
```

Here `p0` is the amplitude, `p1` starts at 1.5043, and `k=3` includes
intrinsic scatter. Equal signed powers share an exponent slot unless
`tie=False`. Exponents never share slots with ordinary multipliers.
Different starting powers can collapse to one template. The selected row
in `lineage` supplies the starting values. The same switch works in
`af.parameterize`, `af.deduplicate`, `af.Model.from_search` and
`af.fit(..., parameterize=True)`.

The switch applies to all noninteger literals on predictor expressions,
including negative powers. Integer powers, expressions such as `x**(1/2)`
and functions such as `sqrt(x)` keep their original meaning. To free an
integer or just one of several powers, use a named model. Keep physically
known powers fixed. For uncertain inputs check that the base stays positive
over the latent support. `validate_templates` checks only the supplied rows
at the starting values. Refitting accounts for uncertainty within the
equation. To assess the search procedure, repeat discovery inside training
folds with `nested_validate`.

Ranking and Pareto selection maximize log likelihoods and log evidences by
default, including their joint and predictor components. Use `maximize=False`
to override direction. BIC, AIC and negative log likelihood are minimized.
An unavailable auxiliary log score is skipped unless `include_failed=True`
requests all rows. The Pareto front always requires finite scores. Only
compare joint scores when the models describe the same observations.

## Choose the comparison target

Suppose x is noisy and z is correlated with its true value. An equation
that observes both x and z may predict better because z helps recover x,
even when z has zero direct effect. Choose the question before ranking.

| Goal | Setting | Interpretation |
|---|---|---|
| Inspect an existing comparison | `comparison="auto"` (default) | Warn when the eligible fits used different measurements. |
| Test whether a coefficient is needed | `comparison="structural"` | Require matched measurements. Keep all predictors in both fits. |
| Compare forecasts with different available features | `comparison="predictive"` | Allow different inputs. Prefer held-out conditional scores such as `cv_nll`. |

For example, retain z in both measurement models and fix its slope to
zero in the reduced equation. Here both x and z have measurement error.

```python
paired = data.assign(z=0.7 * x + rng.normal(0, 0.2, len(x)))
family = af.EquationLibrary({
    "reduced": af.Model("a+b*x+c*z", fixed={"c": 0.0}),
    "full": "a+b*x+c*z",
})
batch = family.fit(paired, errors={"x": 0.05, "z": 0.1}, strict=True)
print(batch.rank("bic", comparison="structural")[["id", "score", "predictors"]])
```

Ranking, Pareto selection, calibration and nested validation all accept
`comparison`. The ranking table lists each candidate's `predictors` and
sets `same_inputs` for the whole comparison. The check aligns columns
by name and compares observed values, resolved error widths on both sides,
covariances and predictors included in the joint density. Shared predictor
names alone are insufficient. Named joint and predictor log scores always
require matched inputs. Check that any custom score uses compatible data.

Matching measurements cannot establish that assumptions about populations,
domains, priors or error distributions are correct. For a correlated exact
covariate, consider the joint population model and examine sensitivity to
that choice. Never add artificial measurement noise to force a predictor
into the population model.

## Estimate performance after selection

```python
assessment = models.nested_validate(
    data, folds=5, inner_folds=3, random_state=42, criterion="cv_nll"
)
print(assessment.metrics)
print(assessment.stability)
print(assessment.selections)
```

For every outer fold AstraFit ranks the candidates by inner cross-validation
on the outer training rows. The winning equation fitted to those training
rows scores the untouched outer rows once. Use `criterion="cv_rmse"` or
a callable such as `lambda r: r.stats["cv_nll"] + 0.01*r.complexity`.
Custom scores minimize by default. Use `maximize=True` for a utility.
All measurement options are sliced by row position, including error pairs,
correlations, covariances and censoring. Each split must leave two or more
training rows. A predictor trained as exact cannot acquire measurement
error in the test set.

Both fold arguments accept counts or labels aligned with the **original**
table. Use appropriate grouped splits for dependent observations. Each set
of inner labels must still define valid folds inside every outer training
set. Reusing outer group labels for inner validation works when at least
three groups and enough observations remain.

- `predictions` follows input row order. `metrics` pools the outer
  predictions with one observation per row.
- `selections` identifies the winning model in each outer fold and
  `fits[fold]` gives its fit. The selection score is a training statistic.
  `candidates` lists eligible models in selection order for every fold.
- `stability` counts outer wins by exact equation text. Search IDs can
  change across folds. Algebraic variants count separately and identical
  strings with different settings count together. `fraction` uses all folds.
  `fraction_when_eligible` uses only folds in which that equation appeared
  with a converged fit and finite score. Frequencies from overlapping
  training samples describe sensitivity to the split. They do not give
  posterior model probabilities or independent binomial trials.
- `lineage[(fold, None)]` maps each outer training archive. Inspect
  `failures` for exceptions, optimizer failures and unsuccessful CV.
  A split without an eligible candidate stops the assessment.
  For each lineage table, `.attrs["training_positions"]` records the
  zero-based row positions passed to fitting and, when requested, discovery.
  These positions distinguish repeated DataFrame index labels.

## Include discovery and tuning

Pass a function returning a new `EquationLibrary` from each training table.
For example, the following miniature search uses training-only polynomial
fits to generate numerical candidates in the format of a PySR archive.

```python
def discover(train):
    rows = []
    for degree in (1, 2):
        coefficients = np.polynomial.polynomial.polyfit(train.x, train.y, degree)
        terms = [str(coefficients[0])]
        terms.extend(f"({v})*x**{i}" for i, v in enumerate(coefficients[1:], 1))
        rows.append({"equation": " + ".join(terms)})
    return af.EquationLibrary.from_pysr(pd.DataFrame(rows), tie=False)

assessment = models.nested_validate(
    data, discover=discover, folds=5, inner_folds=3, penalties=[0, 0.5, 2],
)
print(assessment.tuning)
print(assessment.metrics)
```

The callback replaces the fixed library and must use the same response.
Seed stochastic searches explicitly. Keep preprocessing, hyperparameter
choices and search data inside each training partition. An archive discovered
on all rows cannot be validated retroactively by splitting those same rows.

For a fixed `from_pysr` library, ordinary cross-validation warns that the
search is held fixed. Nested validation requires a training-only `discover`
callback or `archive_independent=True`. Use the latter only when the search
archive was obtained independently of every observation in this evaluation.
Returning the same imported library object from different discovery calls
raises an error. AstraFit cannot detect a callback reading held-out data
from a closure, a cache or a different file.

Without `penalties`, discovery runs once per outer training set, then
inner CV compares those fixed forms. AstraFit warns that their inner scores
may be optimistic because discovery already saw the inner validation rows.
Report performance using the outer predictions.

With a finite nonnegative penalty grid, discovery runs again on every
**inner** training split. Each penalty selects a candidate by
`-2 log Z_cond + 2 penalty * complexity` on the inner training rows.
AstraFit sums the winners' conditional negative log likelihoods on inner
validation rows and chooses the first minimizing penalty. It reruns
discovery on all outer training rows, applies that penalty and scores
the winner on the outer test rows. This requires MAP with statistics
enabled and finite conditional evidence. `tuning` reports mean validation
loss and row counts for each inner fold and penalty. Inner archives are
indexed by `(fold, inner_fold)` in `lineage`.

Inspect `discovery` and `score_source` in `selections` and `candidates`.
The discovery labels distinguish prespecified candidates (`fixed`),
an imported `independent_archive`, discovery on each `outer_train`
partition and discovery repeated on each `inner_train` partition.
For fixed forms, `inner_cv` is an inner score. For an outer-only search,
`inner_cv_after_discovery` flags reuse of discovery rows. A callable
criterion is labeled `custom`. With penalty tuning, `outer_train_symbolic`
is the score from fitting the full outer training partition. Held-out
inner loss appears in `tuning` with `score_source="inner_validation"`.
Use `metrics` for the pooled estimate on the untouched outer rows.

For PySR archives, `library.search_archive` returns a copy of the original
table with all metadata and duplicate rows. `library.lineage` lists one
record per distinct input string. `source_rows` stores zero-based positions,
`template_key` records the grouping key, `tie` records constant sharing,
and `selected` marks the representative used for fitting. Duplicate strings
keep their first occurrence. Use `library.validate_templates(data)` to
compare initial numerical predictions. This check cannot establish domain
equivalence away from the supplied data or global identifiability.
