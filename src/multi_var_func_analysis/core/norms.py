"""Numerical exploration of a candidate norm N on R^2.

These checks are evidence, not proofs: they sample many vectors and report whether
a norm axiom failed on any of them, and find the best constants c, C with
c‖v‖ ≤ N(v) ≤ C‖v‖ by optimizing N over the Euclidean unit circle.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sympy as sp

NormFunc = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Extremum:
    value: float
    point: tuple[float, float]  # a unit vector where it is attained


@dataclass(frozen=True)
class NormReport:
    c: Extremum  # min of N on the unit circle
    C: Extremum  # max of N on the unit circle
    positive: bool  # N(v) > 0 for v ≠ 0, and N(0) = 0
    homogeneous: bool  # N(λv) = |λ| N(v)
    triangle: bool  # N(u+v) ≤ N(u) + N(v)
    parallelogram: bool  # N(u+v)² + N(u−v)² = 2N(u)² + 2N(v)²

    @property
    def looks_like_norm(self) -> bool:
        return self.positive and self.homogeneous and self.triangle


def _refine(N: NormFunc, theta: float, step: float, sign: float, rounds: int = 4) -> float:
    """Zoom in around ``theta`` to sharpen an extremum of sign*N(cos t, sin t)."""
    for _ in range(rounds):
        ts = np.linspace(theta - step, theta + step, 401)
        theta = float(ts[np.nanargmax(sign * N(np.cos(ts), np.sin(ts)))])
        step /= 100
    return theta


def _extremum(N: NormFunc, sign: float, n: int = 3600) -> Extremum:
    ts = np.linspace(0, 2 * np.pi, n, endpoint=False)
    theta = float(ts[np.nanargmax(sign * N(np.cos(ts), np.sin(ts)))])
    theta = _refine(N, theta, 2 * np.pi / n, sign)
    u = (float(np.cos(theta)), float(np.sin(theta)))
    return Extremum(float(N(np.array(u[0]), np.array(u[1]))), u)


def analyze_norm(N: NormFunc, samples: int = 4000, seed: int = 0) -> NormReport:
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(2, samples)) * rng.exponential(2.0, size=samples)
    V = rng.normal(size=(2, samples)) * rng.exponential(2.0, size=samples)
    lam = rng.normal(scale=3.0, size=samples)

    nu, nv = N(*U), N(*V)
    n_sum, n_diff = N(*(U + V)), N(*(U - V))
    zero = float(N(np.array(0.0), np.array(0.0)))

    def close(a, b):
        return bool(np.all(np.isfinite(a)) and np.allclose(a, b, rtol=1e-7, atol=1e-9))

    return NormReport(
        c=_extremum(N, -1.0),
        C=_extremum(N, +1.0),
        positive=bool(np.all(nu > 0)) and abs(zero) < 1e-12,
        homogeneous=close(N(*(lam * U)), np.abs(lam) * nu),
        triangle=bool(np.all(n_sum <= nu + nv + 1e-9 * (1 + nu + nv))),
        parallelogram=close(n_sum**2 + n_diff**2, 2 * nu**2 + 2 * nv**2),
    )


def guess_closed_form(value: float, max_denominator: int = 100) -> sp.Expr | None:
    """If value ≈ sqrt(p/q) for a small fraction p/q, return that exact form."""
    if not np.isfinite(value) or value <= 0:
        return None
    sq = sp.Rational(value**2).limit_denominator(max_denominator)
    candidate = sp.sqrt(sq)
    if abs(float(candidate) - value) < 1e-6 * max(1.0, value):
        return candidate
    return None
