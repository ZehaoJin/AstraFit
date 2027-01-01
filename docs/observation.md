# Observational data

Consider a catalog of sources with a measured predictor and a response such as flux. What exactly did the instrument report?

| Situation | Choice |
|---|---|
| A flux is below a detection threshold | Keep the threshold and flag the row with [`censoring`](#limits-on-measured-responses). |
| A small fraction of sources may have larger intrinsic deviations | Model a [second scatter scale](#robust-intrinsic-scatter). |
| A separate calibration identifies distinct predictor populations | Specify a [Gaussian mixture](#calibrated-predictor-mixtures). |
| A predictor must be positive or lie in a prescribed range | Apply a [physical limit](domains.md#physical-support-for-true-predictors). |

## Limits on measured responses

A row may report a measurement or a known threshold. Supply a column
name or a one-dimensional array of status labels with `censoring=`.
The response column always contains a finite value in response units.
For instance, an upper limit of 0.3 belongs in a row with `y=0.3` and `status="upper"`. Entering zero as a detection would give that row a different likelihood.

| Status | Value in response column | Likelihood given predictors |
|---|---|---|
| `detected` | Measured response | Density at the value |
| `upper` | Upper limit L | P(measured response ≤ L) |
| `lower` | Lower limit L | P(measured response ≥ L) |

```python
import astrafit as af
import pandas as pd

data = pd.DataFrame({
    "x": [-2.1, -0.9, -0.2, 0.5, 1.2, 1.9],
    "y": [-1.2, -0.9, 0.1, 0.7, 1.0, 1.6],
    "status": ["upper", "detected", "detected", "detected", "detected", "lower"],
})
result = af.fit("a+b*x", data, {"y": 0.1}, censoring="status", scatter_median=0.2)
print(result.predictions[["observed", "censoring", "nll"]])
```

Use symmetric response errors on censored rows. An exact response instrument
is allowed with positive intrinsic scatter. Detections may have split errors.
Every training split must have at least one detection. Predictor censoring,
interval censoring and correction for a survey omitting nondetections are
outside this model. The likelihood assumes a known censoring rule with all
rows retained. Check for additional selection effects in real catalogs.

Each Gaussian term contributes a log CDF or log survival probability.
With predictor bounds, censored rows use Sobol integration over latent
predictors before forming the event probability. A bound in `constraints`
restricts a **true predictor**. It does not specify a detection threshold.
Correlations with symmetric measurement errors are supported as for detections.

Forecasts describe future measurements before censoring. Use
`result.predict(new, censoring="status")` to score new limits. The column
`observed` includes thresholds. NLL uses every row. Residuals, RMSE, weighted
RMSE, bias and one-SD coverage use only detections and can be selection
biased. Compare models using the same response, thresholds and event labels.

## Robust intrinsic scatter

Use `robust=(0.05, 5.0)` to give each row an independent 5% chance of
a Gaussian intrinsic error with five times the usual width. The model
averages the two likelihoods with fixed weights. It reports **core**
scatter s. For probability p and ratio r, the overall intrinsic variance is
$s^2(1-p+pr^2)$. The measured prediction SD and predictive simulations
include both components. Require 0 < p < 1, r > 1 and positive scatter.
The tail fraction and ratio are assumptions. Examine sensitivity to them.

## Calibrated predictor mixtures

```python
population = af.GaussianMixture(
    names=["x"], weights=[0.35, 0.65],
    means=[[-1.0], [1.0]], covariances=[[[0.25]], [[0.16]]],
)
mixed = af.fit("a+b*x", data, {"x": 0.1, "y": 0.1}, population=population,
               censoring="status", robust=(0.05, 5.0), scatter_median=0.2)
```

Specify K positive normalized weights, K by D means and K positive definite
D by D covariance matrices in physical units. Supply the names of all noisy
predictors or, to condition on exact covariates, the names of **all**
predictors. The latter represents a joint density for noisy and exact
predictors. Exact values can then shift the component probabilities and
the distribution of the noisy predictors within each component. Include
at least one noisy predictor. Predictor order is matched by name.
The components are **fixed externally**, so population priors and `reference`
are unnecessary. The package does not learn mixture parameters or propagate
their calibration uncertainty. Do not estimate them using held-out data.
The original `"full"` and `"diagonal"` options still fit a Gaussian population.

With a physical constraint H, each component receives a weight proportional
to its specified weight times its probability of satisfying H. This
truncates the entire population. The forecast then weights each component
by its likelihood for the measured predictors, excluding the response.
The reported pre-truncation population covariance, latent SD and predicted
measurement SD include between-component variation. The predictor likelihood
has no free parameters for this option. The model works with robust scatter,
response censoring, bootstrap, posterior sampling and simulated intervals.
Computational cost grows with the number of components.
