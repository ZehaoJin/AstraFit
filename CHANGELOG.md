# Release notes

## 1.4.2

AstraFit fits linear and nonlinear equations to measurements with
uncertainty in predictors and responses.

- Fit asymmetric errors, censored observations and intrinsic scatter.
  Constrain true predictor values with bounds, exclusions or a custom domain.
- Compare fitted equations using likelihood scores, held-out predictions
  and nested validation. Inspect warnings and omitted candidates in rankings.
- Check the effect of coefficient and scatter priors, predictor populations
  and numerical integration. Summaries distinguish MAP estimates from the
  maximum-likelihood estimates used for AIC and BIC.
- Propagate uncertainty using bootstrap refits or posterior draws. Check
  convergence and explore multiple modes before interpreting intervals.
- Generate Python with the offline Fit Builder, try the synthetic notebook
  and compare CPU and CUDA fits with the included benchmark scripts.

### Reproducing this release

Use the `pypi-1.4.2` tag for the source of the PyPI distribution. The
`v1.4.2` tag records the scientific validation at commit `2e24282`.
All Python modules in `astrafit/` are identical across these two revisions.
The distribution includes updated documentation, examples, packaging and
Fit Builder changes.

See the [user guide](GUIDE.md), [API reference](docs/api.md) and
[benchmark designs](benchmarks/README.md).
