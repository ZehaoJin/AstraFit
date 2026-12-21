"""Optional reproducibility check on an existing SRBH release, no catalog is bundled."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import astrafit as af


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Directory containing data/ and catalogs/")
    parser.add_argument(
        "--archive", action="store_true", help="Also verify all archived expressions"
    )
    args = parser.parse_args()
    root = args.release
    data = pd.read_csv(root / "catalogs/01_galaxies.csv", float_precision="round_trip")
    metrics = pd.read_csv(root / "catalogs/06_metrics.csv").set_index("id")
    fits = af.EquationLibrary({"SR0010": "a*x2+x9", "SR0012": "a*x2+b"})
    results = fits.fit(
        data,
        reference={"x2": (2.3, 0.2), "x9": (-0.4, 0.4)},
        constraints={"x9": (None, 0)},
        strict=True,
    )
    results.cross_validate(data.fold.to_numpy())
    for label, result in results.fits.items():
        row = metrics.loc[label]
        assert result.converged
        actual = [
            result.intrinsic_scatter,
            result.scatter_error,
            result.stats["bic"],
            result.stats["neg2log_evidence"],
            result.stats["cv_rmse"],
            result.stats["cv_nll"],
        ]
        reference = [
            row.scatter,
            row.scatter_se,
            row.BIC_cond,
            row.BIC_i_cond,
            row.cv_rmse,
            row.cv_nll,
        ]
        np.testing.assert_allclose(actual, reference, rtol=2e-4, atol=2e-5)
        print(label, result.summary(), result.cv.metrics, sep="\n")
    if args.archive:
        library = af.EquationLibrary.from_pysr(root / "data/pareto_easy_sim.csv.gz")
        library.validate_templates(data)
        print(f"Checked {len(library.lineage)} expressions, {len(library)} templates")


if __name__ == "__main__":
    main()
