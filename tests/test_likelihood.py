"""Checks against direct probability calculations, independent of optimization."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm
import torch

from astrafit import Bound
from astrafit.data import Observations, tensor
from astrafit.engine import Regression
from astrafit.inference import Options
from astrafit.integration import response_logpdf
from astrafit.symbolic import Formula


def split(r, a, b):
    return math.sqrt(2 / math.pi) / (a + b) * math.exp(-0.5 * (r / (a if r < 0 else b)) ** 2)


def test_split_convolution():
    r = tensor([0.3, -0.4, 0.2, 0.0])
    v = tensor([0.2, 0.13, 0.09, 0.1])
    a, b = tensor([0.11, 0.22, 0, 0.4]), tensor([0.3, 0.1, 0, 0.4])
    vals = response_logpdf(r, v, a, b).exp()
    for i in range(2):
        f = lambda x: norm.pdf(x, float(r[i]), float(v[i].sqrt())) * split(
            x, float(a[i]), float(b[i])
        )
        assert float(vals[i]) == pytest.approx(quad(f, -np.inf, np.inf)[0], rel=1e-9)
    np.testing.assert_allclose(vals[2:], norm.pdf(r[2:], scale=np.sqrt([0.09, 0.26])))


def test_correlated_response_and_two_predictors():
    d = pd.DataFrame({"u": [0.2, 0.8, 0.3], "v": [0.7, 0.2, 0.1], "y": [1.1, 1.3, 0.5]})
    f = Formula("1.2*u+0.6*v", d.columns, "y")
    S = np.array([[0.04, 0.006, -0.01], [0.006, 0.09, 0.02], [-0.01, 0.02, 0.16]])
    obs = Observations.read(
        d,
        f.variables,
        "y",
        errors={"u": 0.2, "v": 0.3, "y": 0.4},
        correlations={("u", "v"): 0.1},
        covariance={("u", "y"): -0.01, ("v", "y"): 0.02},
    )
    m = Regression(f, obs, Options())
    mu = tensor([0.1, -0.2])
    T = tensor([[1.0, 0.6], [0.6, 0.9]])
    joint, cond, out = m.evaluate([], tensor(0.25), mu, T, report=True)
    mean = (m.center + mu * m.scale).numpy()
    var = (T * torch.outer(m.scale, m.scale)).numpy()
    A = np.array([[1.0, 0], [0, 1.0], [1.2, 0.6]])
    cov = A @ var @ A.T + S + np.diag([0, 0, 0.25**2])
    ll = multivariate_normal.logpdf(d, A @ mean, cov)
    xll = multivariate_normal.logpdf(d[["u", "v"]], mean, cov[:2, :2])
    np.testing.assert_allclose(joint.detach(), ll, atol=1e-10)
    np.testing.assert_allclose(cond.detach(), ll - xll, atol=1e-10)
    q = cov[2, :2] @ np.linalg.inv(cov[:2, :2])
    np.testing.assert_allclose(out["predictions"].measured_sd ** 2, cov[2, 2] - q @ cov[:2, 2])


@pytest.mark.parametrize("direct,split_errors", [(False, False), (True, False), (True, True)])
def test_latent_integral(direct, split_errors):
    d = pd.DataFrame(dict(x=[1.06, 0.7, 0.4], y=[1.17, 0.2, 0.6]))
    f = Formula("x**2" if direct else "x", d.columns, "y")
    lower = 0.2
    upper = 0.08 if split_errors else 0.2
    lo, hi = (0.23, 0.06) if split_errors else (0.0, 0.0)
    obs = Observations.read(
        d, f.variables, "y", errors={"x": ([lower, 0.1, 0], [upper, 0.1, 0]), "y": (lo, hi)}
    )
    m = Regression(
        f,
        obs,
        Options(
            constraints=(Bound("x", 0.0, 1.0),),
            integration="quadrature" if direct else "tangent",
            samples=16384,
        ),
    )
    mu, T = tensor([0.27]), tensor([[1.21]])
    joint, cond, out = m.evaluate([], tensor(0.3), mu, T, report=True)
    center = float(m.center + mu * m.scale)
    sd = float(m.scale * 1.1)

    def xpart(x):
        prior = norm.pdf(x, center, sd) / (norm.cdf(1, center, sd) - norm.cdf(0, center, sd))
        return prior * split(x - 1.06, lower, upper)

    def signal(x):
        return x**2 if direct else x

    def ypart(x):
        if not split_errors:
            return norm.pdf(1.17, signal(x), 0.3)

        def integrand(r):
            return math.exp(-0.5 * ((r + 1.17 - signal(x)) / 0.3) ** 2) * split(r, lo, hi)

        return quad(integrand, -np.inf, np.inf)[0] / (math.sqrt(2 * math.pi) * 0.3)

    px = quad(xpart, 0, 1)[0]
    pxy = quad(lambda x: xpart(x) * ypart(x), 0, 1)[0]
    tol = 1e-4 if direct else 1e-10
    assert float(joint[0].detach().exp()) == pytest.approx(pxy, rel=tol)
    assert float(cond[0].detach().exp()) == pytest.approx(pxy / px, rel=tol)
    assert out["predictions"].true_mean[0] == pytest.approx(
        quad(lambda x: xpart(x) * signal(x), 0, 1)[0] / px, abs=tol
    )
    assert out["latent_means"].x[2] == 0.4
    assert out["latent_sd"].x[2] == 0
