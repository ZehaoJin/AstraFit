"""Fit PySR-style expressions without a Julia installation."""

import numpy as np
import pandas as pd
import astrafit as af

if __name__ == "__main__":
    x = np.linspace(-1, 1, 55)
    df = pd.DataFrame({"x": x, "x_std": 0.03, "y": 1.3 * x + 0.45 * x**2 + np.sin(25 * x) * 0.09})
    archive = pd.DataFrame(
        {
            "equation": ["1.24*x", "x/0.78", "1.28*x+0.35*x*x", "0.18"],
            "loss": [0.04, 0.05, 0.02, 0.72],
            "complexity": [3, 3, 9, 1],
        }
    )
    library = af.EquationLibrary.from_pysr(archive)
    library.validate_templates(df)
    print(library.lineage[["id", "original", "template"]])
    results = library.fit(df, strict=True, scatter_median=0.1)
    results.cross_validate(folds=3, statistics=True)
    path = results.calibrate()
    penalty = path.loc[path.chosen, "penalty"].item()
    print(path.to_string(index=False))
    print(results.rank("symbolic", penalty=penalty)[["id", "fitted_equation", "score", "cv_nll"]])
    print(results.pareto_front("cv_nll")[["complexity", "id", "cv_nll"]])
