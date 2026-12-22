"""Run python examples/quickstart.py, optionally with --device cuda:0."""

import argparse
import numpy as np
import pandas as pd
import astrafit as af


def main(device="cpu"):
    rng = np.random.default_rng(93)
    n = 80
    x = rng.normal(0, 0.8, n)
    ratio = np.clip(0.50 + 0.18 * x + rng.normal(0, 0.14, n), 0.04, 0.96)
    y = 1.4 * x + 0.8 * ratio + 0.3 + rng.normal(0, 0.12, n)
    df = pd.DataFrame(
        {
            "x": x + rng.normal(0, 0.035, n),
            "x_std": 0.035,
            "bt": ratio + rng.normal(0, 0.05, n),
            "bt_std": 0.05,
            "y": y + rng.normal(0, 0.05, n),
            "y_std": 0.05,
        }
    )
    # Mark one predictor as exact and provide an asymmetric bar for one response.
    df.loc[0, ["bt", "bt_std"]] = [ratio[0], 0.0]
    df.loc[1, ["y_std_minus", "y_std_plus"]] = [0.08, 0.04]
    models = af.EquationLibrary(
        {
            "line": "a*x+c",
            "with_fraction": "a*x+b*bt+c",
        }
    )
    results = models.fit(
        df, device=device, constraints={"bt": (0, 1)}, scatter_median=0.15, strict=True
    )
    fit = results["with_fraction"]
    print("Fit device", fit.device)
    print(fit.summary())
    print(fit.latex(error=True))
    print(fit.covariance)
    print(
        fit.predict(
            pd.DataFrame({"x": [0.3], "bt": [1.02]}), errors={"x": 0.04, "bt": 0.06, "y": 0.05}
        )
    )
    results.cross_validate(folds=3)
    print(results.rank("cv_nll")[["id", "cv_nll", "cv_rmse", "bic", "log_evidence"]])
    print(results.rank(lambda r: r.stats["cv_nll"] + 0.001 * r.complexity)[["id", "score"]])
    if results.cv_failures:
        raise RuntimeError(results.cv_failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu (default), cuda or cuda:N")
    main(parser.parse_args().device)
