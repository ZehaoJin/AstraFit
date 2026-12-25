"""Unit transformations are explicit and include all scale parameters."""
import numpy as np
import pytest
import astrafit as af


def test_change_response_units_and_origin_with_physical_priors():
    rng = np.random.default_rng(5)
    x = np.linspace(-2, 2, 80)
    y = 2 + .6*x + .3*rng.standard_normal(len(x))

    def estimate(scale, shift):
        fit = af.fit(
            "a+b*x", dict(x=x, y=scale*y+shift, y_std=.1*scale),
            priors={"a": (shift, 10.*scale), "b": (0., 10.*scale)},
            scatter_median=.4*scale, statistics=False,
        )
        assert fit.converged
        return [(fit.coefficients["a"]-shift)/scale, fit.coefficients["b"]/scale,
                fit.intrinsic_scatter/scale, fit.diagnostics["noise_scale"]/scale,
                fit.diagnostics["scatter_prior_mass_below_noise"]]

    assert estimate(100., 12.) == pytest.approx(estimate(1., 0.), abs=2e-5)
