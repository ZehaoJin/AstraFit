"""Run from a checkout with AstraFit installed. Pass --device cuda for a GPU."""

import argparse

import numpy as np
import torch

import astrafit as af


def physical_domain(x):
    return (x["x_1"] ** 2 + x["x_2"] ** 2 <= 1) & (x["x_3"] > 0)


def main(device):
    # Draw the population before cuts, then measure only allowed true inputs.
    rng = np.random.default_rng(49)
    center, widths = [0.0, 0.0, 0.5], [0.55, 0.5, 0.32]
    names = ["x_1", "x_2", "x_3"]
    candidates = rng.normal(center, widths, (500, 3))
    x, z, t = candidates.T
    allowed = (
        (x * x + z * z <= 1)
        & (t > 0)
        & (t <= 1)
        & ((x <= 0.4) | (x >= 0.6))
        & ((abs(z) <= 0.65) | (abs(z) >= 0.8))
    )
    truth = candidates[allowed][:64]
    x, z, t = truth.T
    observed = truth + rng.normal(0, 0.12, truth.shape)
    y = 0.5 + 1.4 * x + z * z + t + rng.normal(0, 0.18, len(x))
    data = af.from_arrays(observed, y, X_err=0.12, names=names)
    population = af.GaussianMixture(names, [1.0], [center], [np.diag(np.square(widths))])
    result = af.fit(
        "a + b*x_1 + x_2**2 + x_3",
        data,
        constraints={"x_3": (0, 1)},
        exclude={"x_1": [(0.4, 0.6)], "x_2": [(-0.8, -0.65), (0.65, 0.8)]},
        domain=physical_domain,
        bounds={"b": (0, None)},
        population=population,
        samples=512,
        device=device,
        statistics=False,
    )
    print(result.summary())
    print(result.diagnostics)
    print(result.check_integration(samples=1024))
    if not result.converged:
        raise RuntimeError(result.diagnostics["message"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    main(parser.parse_args().device)
