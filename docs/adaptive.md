# Adaptive nonlinear integration

A precise response can pick out a very narrow range of plausible true
predictors. Even a dense grid over the predictor distribution can miss it.
Use `integration="adaptive"` when this is a concern for a curved relation.
The method refines the likelihood calculation separately for each row and
each trial parameter vector, including during posterior sampling.

## When to use it

Use this method with **one noisy predictor**, symmetric predictor errors and no physical limits. The population must have only one coordinate. Exact cells in that column and additional exact covariates outside
the population are supported. A calibrated one-dimensional Gaussian mixture
is also supported. The response can have asymmetric errors, Gaussian
measurement correlations where permitted, or censoring. Affine equations
retain the analytic route. Use `integration="quadrature"` for several
population coordinates, physical cuts or asymmetric predictor errors.

## A narrow quadratic peak

The last observation has $x=1$ and $y=7$. For the equation $y=t^2$, the two true predictor values $t=\pm\sqrt{7}$ give the same response. The conditional distribution of true $x$
is broad compared with the range consistent with that response.

```python
import astrafit as af

rows = {"x": [0., 0., .5, 1.], "y": [.15, .9, 4., 7.]}
population = af.GaussianMixture(["x"], [1.], [[0.]], [[[1.]]])
fit = af.fit("x**2", rows, errors={"x": .7, "y": .02},
             fixed_scatter=.03, population=population,
             integration="adaptive", samples=512)
print(fit.predictions[["nll", "adaptive_nodes", "adaptive_log_error",
                       "adaptive_limit", "grid_tail_risk"]])
print(fit.check_integration(integration="adaptive", samples=1024))
print(fit.check_integration(integration="normal_grid", samples=512))
print(fit.check_integration(integration="normal_grid", samples=4096))
```

Compare `max_abs_delta_nll` across the two normal grids and the denser
adaptive rule. The [integration test](../tests/test_adaptive_nodes.py)
checks the same rows against independent scalar quadrature with
breakpoints around both roots. These comparisons hold parameters fixed.
For models with free parameters, also compare refits using
`fit.sensitivity({"denser": {"integration": "adaptive", "samples": 1024}})`.
A close match for average scores can hide a large change in one row.

## Reading the checks

| Output | Interpretation |
|---|---|
| `adaptive_nodes` | Number of retained likelihood nodes in the final rule. Boundary probes and discarded panels cost additional evaluations. Exact cells report zero. |
| `adaptive_log_error` | Indicator of log-score error from the two embedded rules. Compare with independent calculations. It is an estimate with no guaranteed bound. |
| `adaptive_limit` | One if the stopping checks were still unmet at the refinement cap. Increase `samples`, compare row scores and investigate the model before using the result. |
| `response_ess` | Effective count of response-weighted nodes on the refined mesh. A low value signals concentration. |
| `grid_tail_risk` | The normal tail beyond the integration region could contribute materially. Increasing `samples` leaves that region unchanged. |

The corresponding fit diagnostics include `max_adaptive_nodes`,
`max_adaptive_log_error` and `adaptive_limit_rows`. Mixture and robust
fits report the largest adaptive indicators across components per row,
even for components with small probability. If refinement or tail checks fail at the fitted parameters, posterior
diagnostics flag this before interval reporting. These checks do not
assess every draw. The indicators require an
observed response and a nonlinear integration step.

## How refinement works

The predictor marginal remains analytic. Conditional on its reading, transform
the latent Gaussian to a standard normal coordinate. Cover the interval
from −12 to +12 with `samples / 16` equal panels, using a power of two
of at least 64 for `samples`. Within each panel a 15-point Kronrod rule
and its embedded 7-point Gauss rule integrate the response likelihood
times the normal density.

Let $K_j$ and $G_j$ be the respective contributions from panel $j$. The
relative discrepancy is $r=\sum_j |K_j-G_j| / \sum_j K_j$. The log-error
indicator is $\log(1+r)$. To guard against peaks missed by both rules,
the engine also probes panel boundaries and checks adjacent signal values
for a rapid crossing of the observed response or threshold. It bisects the
four highest-priority panels on unresolved rows, prioritizing such crossings.
It stops when $r\leq 10^{-10}$ and the crossing checks pass, or after
$20+\log_2(\mathrm{samples}/16)$ rounds.

For each likelihood evaluation the engine selects the panel boundaries
without gradient tracking. It then reevaluates the final rule with derivatives
through the conditional location, scale, equation and response kernel.
The mesh can change between evaluations. Extremely narrow peaks, sharp
turns and oscillatory curves can fool the probes or make curvature estimates
unstable. Inspect warnings and compare resolutions.

Only response scoring uses the adaptive mesh. Forecast means and dispersions
use the original `samples`-point [normal grid](method.md) conditioned on
the predictor readings alone. Predictive simulation draws from the continuous
conditional Gaussian. This separation prevents observed responses from
leaking into forecasts. Check forecast moments separately when they are
sensitive to resolution or support.
