"""Externally calibrated Gaussian predictor populations and mixture forecasts."""

from dataclasses import dataclass
import numpy as np

from .data import tensor


@dataclass(frozen=True, eq=False)
class GaussianMixture:
    """Fixed mixture in physical units for noisy predictors or all predictors."""

    names: tuple
    weights: tuple
    means: tuple
    covariances: tuple

    def __post_init__(self):
        names = tuple(self.names)
        w, m, c = (
            np.array(x, dtype=float, copy=True)
            for x in (self.weights, self.means, self.covariances)
        )
        k, d = w.size, len(names)
        if not d or not k or len(set(names)) != d or isinstance(self.names, str):
            raise ValueError("Specify distinct predictor names and at least one component")
        if w.shape != (k,) or m.shape != (k, d) or c.shape != (k, d, d):
            raise ValueError("Expected weights (K,), means (K,D), covariances (K,D,D)")
        if not all(np.isfinite(x).all() for x in (w, m, c)):
            raise ValueError("Mixture parameters must be finite")
        if (w <= 0).any() or not np.isclose(w.sum(), 1.0):
            raise ValueError("Mixture weights must be positive and sum to one")
        if not np.allclose(c, c.transpose(0, 2, 1), atol=1e-14, rtol=1e-12):
            raise ValueError("Mixture covariances must be symmetric")
        c = (c + c.transpose(0, 2, 1)) / 2
        if (np.linalg.eigvalsh(c) <= 0).any():
            raise ValueError("Mixture covariances must be positive definite")
        for key, val in zip(
            ("names", "weights", "means", "covariances"), (names, w / w.sum(), m, c)
        ):
            if key != "names":
                val.setflags(write=False)
            object.__setattr__(self, key, val)

    def components(self, names, *, device=None):
        if set(names) != set(self.names):
            raise ValueError("Mixture names must match the noisy predictors or all predictors")
        order = [self.names.index(n) for n in names]
        return (
            tensor(self.weights.copy(), device=device),
            tensor(self.means[:, order].copy(), device=device),
            tensor(self.covariances[:, order][:, :, order].copy(), device=device),
        )


def combine_reports(results, probs, conditional):
    """Mix moments using p(component | measured predictors), excluding y."""
    p = probs.detach().cpu().numpy()
    reports = [r[2] for r in results]
    predictions = [r["predictions"] for r in reports]
    output = predictions[0].copy()

    def average(values):
        return np.einsum("kn,kn...->n...", p, np.stack(values))

    for col in ("true_mean", "measured_mean"):
        output[col] = average([f[col] for f in predictions])
    output["measured_sd"] = np.sqrt(
        average(
            [
                f.measured_sd.to_numpy() ** 2
                + (f.measured_mean.to_numpy() - output.measured_mean.to_numpy()) ** 2
                for f in predictions
            ]
        )
    )
    output["nll"] = -conditional.detach().cpu().numpy()
    output["tangent_error"] = np.maximum.reduce([f.tangent_error.to_numpy() for f in predictions])
    latent = reports[0]["latent_means"].copy()
    # Summing large exact measurements with rounded weights can give a
    # spurious shift and nonzero SD. Preserve any shared coordinate verbatim.
    centers = np.stack([r["latent_means"] for r in reports])
    same = np.all(centers == centers[0], axis=0)
    latent.iloc[:, :] = np.where(same, centers[0], np.einsum("kn,knd->nd", p, centers))
    sd = reports[0]["latent_sd"].copy()
    sd.iloc[:, :] = np.sqrt(
        average(
            [
                r["latent_sd"].to_numpy() ** 2
                + (r["latent_means"].to_numpy() - latent.to_numpy()) ** 2
                for r in reports
            ]
        )
    )
    ess = [r["min_effective_samples"] for r in reports if r["min_effective_samples"] is not None]
    return dict(
        predictions=output,
        latent_means=latent,
        latent_sd=sd,
        min_effective_samples=min(ess, default=None),
    )
