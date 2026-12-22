"""Numerical references for truncated populations and arbitrary physical support."""

import numpy as np
import pytest
import torch
from scipy.integrate import quad_vec
from scipy.stats import norm

import astrafit as af
from astrafit.engine import Regression
from astrafit.inference import Problem
from astrafit.sampling import _latent


POP = af.GaussianMixture(("x",), [0.35, 0.65], [[-0.4], [0.8]], [[[0.49]], [[0.16]]])
CUTS = {"x": [(-0.3, 0.1), (-0.2, 0.3), (0.72, 0.83), (1.2, None)]}
LIMITS = [(-1.0, -0.3), (0.3, 0.72), (0.83, 1.2)]


def reference(x, y, left, right, signal, ranges=LIMITS):
    def integrand(t):
        density = 0.35 * norm.pdf(t, -0.4, 0.7) + 0.65 * norm.pdf(t, 0.8, 0.4)
        noise = norm.pdf((t - x) / (left if t < x else right)) * 2 / (left + right)
        f = signal(t)
        return density * np.array(
            [
                1,
                noise,
                t * noise,
                t * t * noise,
                f * noise,
                f * f * noise,
                norm.pdf(y, f, 0.25) * noise,
            ]
        )

    a, b, c, d, e, f, g = sum(
        quad_vec(integrand, l, h, epsabs=1.0e-12, points=[x])[0] for l, h in ranges
    )
    return [
        np.log(g / a),
        np.log(g / b),
        c / b,
        np.sqrt(d / b - (c / b) ** 2),
        e / b,
        np.sqrt(f / b - (e / b) ** 2 + 0.25**2),
        np.log(a),
    ]


@pytest.mark.parametrize("mode", ["analytic", "split", "domain"])
def test_mixture_normalizers_and_moments(mode):
    x = [0.0, 0.46, -0.63]
    y = [0.19, 0.3, -0.24]
    lo, hi = 0.21, 0.21 if mode == "analytic" else 0.35
    options = dict(
        constraints=[af.LowerBound({"x": 2}, -2)],
        exclude=CUTS,
        fixed_scatter=0.25,
        population=POP,
        statistics=False,
    )
    equation, signal = "1.2*x", lambda z: 1.2 * z
    ranges = LIMITS
    if mode == "domain":
        options["domain"] = lambda v: v["x"].square() <= 1
        ranges = [*LIMITS[:-1], (0.83, 1)]
    if mode != "analytic":
        equation, signal = "sqrt(x**2 - 0.08)", lambda z: np.sqrt(z * z - 0.08)
    r = af.general_fit(equation, dict(x=x, y=y), errors={"x": (lo, hi)}, samples=8192, **options)
    np.testing.assert_array_equal(r._engine.x[:, 0], x)
    expected = [reference(u, v, lo, hi, signal, ranges) for u, v in zip(x, y)]
    actual = np.column_stack(
        [
            r.log_likelihoods,
            r.latent_means.x,
            r.latent_sd.x,
            r.predictions.true_mean,
            r.predictions.measured_sd,
            np.repeat(r.diagnostics["min_log_allowed_mass"], len(x)),
        ]
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-10 if mode == "analytic" else 8e-4)
    assert (r.diagnostics["integration_samples"] == 0) == (mode == "analytic")
    assert r.diagnostics["support_strata"] == 3


def test_exact_endpoints_and_mixed_cells():
    opts = dict(
        exclude={"x": [(None, -1), (-0.5, 0), (0, 0.5), (1.0, None)]},
        fixed_scatter=0.3,
        population=POP,
        statistics=False,
    )
    data = dict(x=[-1, -0.5, 0, 0.5, 1.0, 0], x_std=[0] * 5 + [0.5], y=[0] * 6)
    fit = af.fit("x", data, **opts)
    np.testing.assert_allclose(fit.latent_means.x[:5], data["x"][:5])
    np.testing.assert_allclose(fit.latent_sd.x[:5], 0.0, atol=1e-14)
    xmass = sum(
        w * sum(norm.cdf(b, m, s) - norm.cdf(a, m, s) for a, b in [(-1, -0.5), (0.5, 1)])
        for w, m, s in [(0.35, -0.4, 0.7), (0.65, 0.8, 0.4)]
    )
    expected = np.log((0.35 * norm.pdf(0, -0.4, 0.7) + 0.65 * norm.pdf(0, 0.8, 0.4)) / xmass)
    assert fit.log_likelihoods.iloc[2].diff().iloc[-1] == pytest.approx(-expected)
    with pytest.raises(ValueError, match="exact.*excluded"):
        fit.predict(dict(x=[0.23]))
    assert np.isfinite(fit.predict(dict(x=[0.23], x_std=[0.5])).true_mean).all()
    with pytest.raises(ValueError, match="Empty continuous support"):
        af.fit(
            "x",
            dict(data, x_std=0.5),
            exclude={"x": [(None, 0), (0, None)]},
            fixed_scatter=0.3,
            population=POP,
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"x": [(1, 1)]},
        {"x": [(np.nan, 1)]},
        {"x": (0, 1)},
        {"y": [(0, 1)]},
        {"z": [(0, 1)]},
        {"x": [(True, 1)]},
        {"x": [("0", 1)]},
        ["x"],
        {"x": [(1, 0)]},
    ],
)
def test_bad_intervals(bad):
    with pytest.raises(ValueError, match="exclu|pairs"):
        af.fit("x", dict(x=[1, 2], y=[0, 1]), exclude=bad)


@pytest.mark.parametrize(
    "bad, message",
    [
        (lambda v: v["b"] < 2.0, "unknown predictor"),
        (lambda v: v["y"] < 2.0, "unknown predictor"),
        (lambda v: v["x"], "Boolean"),
        (lambda v: v["x"].sum() > 0, "shape"),
        (lambda v: True, "Boolean"),
        (lambda v: torch.empty_like(v["x"], device="meta", dtype=torch.bool), "cpu"),
        (lambda v: v["x"].add_(1) > 0, "mutate"),
        (lambda v: v["x"] > 1, "exact"),
    ],
)
def test_callback_contract(bad, message):
    with pytest.raises(ValueError, match=message):
        af.fit("b*x", dict(x=[1, 2], y=[0, 1]), domain=bad)


def test_callback_repeatability_and_support_failure():
    data = dict(x=[0.1, 0.2, 0.4], x_std=[0.1] * 3, y=[0.1, 0.2, 0.4])
    counter = iter([True, False])
    with pytest.raises(ValueError, match="deterministic"):
        af.fit("x", data, domain=lambda v: (v["x"] > 0) == next(counter))
    with pytest.raises(ValueError, match="allowed population nodes"):
        af.fit("x", data, domain=lambda v: v["x"] > 1000)
    with pytest.raises(ValueError, match="effective samples"):
        af.fit("x", data, domain=lambda v: v["x"].isfinite(), samples=2)
    with pytest.raises(ValueError, match="quadrature"):
        af.fit("x", data, domain=lambda v: v["x"] > 0, integration="tangent")
    with pytest.raises(ValueError, match="Empty continuous support"):
        af.fit("x", data, constraints={"x": (0, 1)}, exclude={"x": [(-1, 2)]})


def problem(device="cpu", callback=True, samples=256):
    data = dict(
        x=[0.1, 0.4, -0.2, -0.65],
        z=[-0.15, 0.5, 0.2, 0.1],
        y=[0.12, 0.4, 0.65, 0.8],
        x_std=[0.25, 0.0, 0.3, 0.2],
        z_std=[0.24, 0.15, 0.1, 0.2],
        w=[1.0, 1.1, 1.3, 1.0],
    )

    def disk(v):
        assert v["w"].device.type == device
        return (v["x"] ** 2 + v["z"] ** 2 <= 1.0) & (v["w"] > 0)

    options = dict(
        exclude={"x": [(-0.15, 0.15)]},
        constraints={"z": (-0.5, 0.6)},
        domain=disk if callback else None,
        fixed_scatter=0.4,
        samples=samples,
        statistics=False,
        device=device,
        prefit=False,
    )
    return Problem(Regression(*af.Model("a*x**2 + w*z")._prepare(data, **options)))


@pytest.mark.parametrize("callback", [True, False])
def test_population_gradients_and_hessian(callback):
    pr = problem(callback=callback)
    x = pr.start().requires_grad_()
    objective = lambda z: pr.objective(z, False)
    assert torch.autograd.gradcheck(objective, x, atol=1e-5)
    assert torch.autograd.gradgradcheck(objective, x, atol=3e-5)
    assert torch.isfinite(torch.autograd.functional.hessian(objective, x, vectorize=True)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires NVIDIA CUDA")
@pytest.mark.parametrize("callback", [True, False])
def test_support_cuda(callback):
    def evaluate(device):
        p = problem(device, callback)
        z = p.start().requires_grad_()
        f = lambda q: p.objective(q, True)
        loss = f(z)
        return [
            v.detach().cpu()
            for v in (
                loss,
                torch.autograd.grad(loss, z)[0],
                torch.autograd.functional.hessian(f, z, vectorize=True),
            )
        ]

    for a, b in zip(evaluate("cpu"), evaluate("cuda")):
        torch.testing.assert_close(a, b, atol=1.0e-7, rtol=1.0e-7)


def test_gap_is_never_evaluated_and_refits():
    data = dict(
        x=[-0.7, -0.6, -0.4, 0.0, 0.4, 0.6, 0.7, 0.85],
        x_std=[0.3] * 8,
        y=[0.5, 0.55, 0.4, 0.2, 0.27, 0.5, 0.7, 0.75],
    )
    symmetric = af.GaussianMixture(("x",), [1.0], [[0.0]], [[[1.0]]])
    opts = dict(population=symmetric, fixed_scatter=0.25, samples=256, statistics=False)
    r = af.Model("a*sqrt(x**2-.05)", exclude={"x": [(-0.25, 0.25)]}).fit(data, **opts)
    assert r.converged and abs(r.latent_means.x[3]) < 0.01
    assert np.isfinite(r.predictions.true_mean).all()
    assert (r._engine.anchor.abs() >= 0.25).all()
    assert r.cross_validate(2).metrics["rmse"] < 0.3
    assert np.isfinite(r.sensitivity({"wider": {"fixed_scatter": 0.3}}).nll).all()
    assert np.isfinite(r.check_integration().delta_joint_nll).all()
    for draws in [r.bootstrap(4), r.sample_posterior(draws=16, warmup=8, chains=2)]:
        assert np.isfinite(draws.predictive_interval(data, kind="signal").to_numpy()).all()


def test_sampling_analytic_and_fixed_domain():
    data = dict(x=[0.0, 0.1, -0.1], x_std=[0.5] * 3, y=[0] * 3)
    rng = np.random.default_rng(7)
    for fn in [None, lambda v: v["x"].abs() < 1]:
        r = af.fit(
            "x",
            data,
            domain=fn,
            exclude={"x": [(-0.25, 0.25)]},
            fixed_scatter=0.5,
            population=POP,
            statistics=False,
        )
        m = r._engine
        mu, cov = (None, None) if fn else (m.mixture[1][0], m.mixture[2][0])
        values = torch.stack([_latent(m, mu, cov, rng) * m.scale + m.center for _ in range(48)])
        assert (values.abs() >= 0.25).all() and values.min() < 0 < values.max()
        if fn:
            assert (values.abs() < 1.0).all()


def test_library_support_checkpoint_identity(tmp_path):
    library = af.EquationLibrary({"one": "a*x", "two": "a*x+b"})
    data = dict(
        x=[-0.9, -0.4, 0.1, 0.4, 0.9, 1.1], y=[-0.8, -0.5, 0.04, 0.3, 0.96, 0.98], x_std=[0.2] * 6
    )
    options = dict(statistics=False, fixed_scatter=0.25, checkpoint=tmp_path, strict=True)
    for width in [0.1, 0.2]:
        cuts = {"x": [(-width, width)]}
        assert not library.fit(data, exclude=cuts, **options).resumed
        assert len(library.fit(data, exclude=cuts, **options).resumed) == 2
    fn = lambda v: v["x"].abs() <= 2
    with pytest.raises(TypeError, match="domain"):
        library.fit(data, domain=fn, **options)
    del options["checkpoint"]
    results = library.fit(data, domain=fn, cv=2, **options)
    assert len(results.rank("cv_nll")) == 2


def test_narrow_exclusion_and_tail():
    pop = af.GaussianMixture(("x",), [1.0], [[0.0]], [[[1.0]]])
    fit = af.fit(
        "x",
        dict(x=[0.0, 1.0], y=[1.0, 2.0], x_std=[0.4, 0.6]),
        population=pop,
        fixed_scatter=0.4,
        exclude={"x": [(None, 12.0), (12.0001, None)]},
    )
    assert fit.diagnostics["min_log_allowed_mass"] < -70
    assert fit.latent_means.x.between(12.0, 12.0001).all()
    assert np.isfinite(fit.joint_log_likelihood)


def test_synthetic_recovery_and_linear_intersection():
    rng = np.random.default_rng(810)
    x = rng.normal(size=500)
    x = x[(abs(x) > 0.2) & (abs(x) < 1.4)][:120]
    obs = dict(
        x=x + rng.normal(0, 0.15, len(x)),
        x_std=0.15,
        y=0.7 + 1.6 * x + rng.normal(0, 0.18, len(x)),
        z=np.ones(len(x)),
    )
    r = af.fit(
        "a*z+b*x",
        obs,
        domain=lambda v: v["x"].abs() < 1.4,
        constraints=af.UpperBound({"x": 1, "z": -2}, 0),
        exclude={"x": [(-0.2, 0.2)]},
        samples=1024,
        statistics=False,
    )
    assert r.converged and r.hessian is not None
    assert r.coefficients["b"] == pytest.approx(1.6, abs=0.12)
    assert r.coefficients["a"] == pytest.approx(0.7, abs=0.08)
    assert r.intrinsic_scatter == pytest.approx(0.18, abs=0.08)


def test_moving_population_matches_analytic_derivatives():
    # Compare derivatives of two different integrators, including the
    # changing allowed mass, measurement correlation and an exact cell.
    data = dict(
        x=[8.1, 9.7, 10.2, 11.3], y=[0.1, -0.2, 0.3, 0.8], x_std=[0.4, 0.6, 0.2, 0], y_std=0.3
    )

    def derivatives(**selection):
        m = af.Model("a*(x-10)")
        pr = Problem(
            Regression(
                *m._prepare(
                    data,
                    fixed_scatter=0.4,
                    correlations={("x", "y"): 0.35},
                    samples=32768,
                    **selection
                )
            )
        )
        z = torch.tensor([0.35, -0.1, -0.25], dtype=torch.double, requires_grad=True)
        f = lambda t: pr.objective(t, False)
        return (f(z), torch.autograd.grad(f(z), z)[0], torch.autograd.functional.hessian(f, z))

    exact = derivatives(exclude={"x": [(9.4, 10.1)]})
    numerical = derivatives(domain=lambda v: (v["x"] <= 9.4) | (v["x"] >= 10.1))
    for a, b in zip(exact, numerical):
        torch.testing.assert_close(a, b, atol=0.003, rtol=0.001)


def test_exact_covariate_changes_population_normalization():
    # Independent standard normals restricted to a disk of row-specific radius.
    # P(X^2 + Z^2 <= r^2) = 1 - exp(-r^2 / 2).
    pop = af.GaussianMixture(("x", "z"), [1.0], [[0.0, 0.0]], [np.eye(2)])
    data = dict(x=[0.0, 0.0], z=[0.0, 0.0], r=[0.8, 1.2], x_std=0.5, z_std=0.5, y=[0.1, 0.2])
    r = af.fit(
        "x+z+r",
        data,
        population=pop,
        fixed_scatter=0.4,
        samples=32768,
        domain=lambda v: v["x"] ** 2 + v["z"] ** 2 <= v["r"] ** 2,
    )
    radius = np.asarray(data["r"])
    host = -np.log(2 * np.pi * 1.25) + np.log(
        np.expm1(-(radius**2) / 0.4) / np.expm1(-(radius**2) / 2)
    )
    np.testing.assert_allclose(
        r.log_likelihoods.joint - r.log_likelihoods.conditional, host, atol=0.003
    )
    np.testing.assert_array_equal(r.latent_means.r, radius)
    with pytest.raises(ValueError, match="Exact observation"):
        r.predict(dict(x=[2.0], z=[0.1], r=[0.8]))


def test_domain_with_censoring_robust_and_sampling():
    data = dict(
        x=[-0.6, -0.3, 0.1, 0.3, 0.7], y=[-0.2, -0.4, 0.1, 0.12, 0.45], x_std=0.2, y_std=0.05
    )
    opts = dict(
        fixed_scatter=0.2,
        population=POP,
        robust=(0.08, 4),
        domain=lambda v: v["x"].abs() < 1,
        samples=256,
    )
    r = af.fit("a*x", data, censoring=["upper", "lower"] + ["detected"] * 3, **opts)
    assert r.converged and np.isfinite(r.stats["bic"])
    draws = r.sample_posterior(draws=12, warmup=8, chains=2)
    assert np.isfinite(draws.predictive_interval(data).to_numpy()).all()


def test_no_new_restrictions_preserve_legacy_path():
    data = dict(x=[-0.5, -0.3, 0.1, 0.6], x_std=0.15, y=[-0.4, -0.3, 0.2, 0.55])
    opts = dict(fixed_scatter=0.2, constraints={"x": (-1, 1)}, statistics=False)
    original = af.fit("a*x", data, **opts)
    empty = af.fit("a*x", data, exclude={"x": []}, domain=None, **opts)
    np.testing.assert_array_equal(original.coordinates, empty.coordinates)
    np.testing.assert_array_equal(original.log_likelihoods, empty.log_likelihoods)
    assert empty._engine.grid is None and empty._engine.region is None
