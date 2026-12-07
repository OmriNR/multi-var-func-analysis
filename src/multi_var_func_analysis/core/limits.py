"""Limit of f(x, y) at a point (a, b), worked out the way it is done by hand.

1. Substitution: if f(a, b) is defined, f is continuous there and the limit is f(a, b).
2. Paths: limits along axes, lines y-b = m(x-a), and curves y-b = k(x-a)^p, x-a = k(y-b)^p.
   A path with no limit, or two paths with different limits, prove the limit does not exist.
3. Polar coordinates: if f - L = g(r) h(θ) with g(r) → 0 and h bounded, the limit is L (proof).
4. Numerics: max |f - L| over small circles. If it does not shrink, the points where it is
   largest suggest a curve, which is then tried as one more path.
Iterated limits are computed separately.
"""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import sympy as sp
from sympy.calculus.accumulationbounds import AccumBounds

from multi_var_func_analysis.core.parsing import symbols
from multi_var_func_analysis.core.plotting import evaluate

X, Y = symbols("x y")
T = sp.Symbol("t", real=True)
M = sp.Symbol("m", real=True, nonzero=True)
K = sp.Symbol("k", real=True, nonzero=True)
R = sp.Symbol("r", positive=True)
TH = sp.Symbol("theta", real=True)

PARAMETER_SAMPLES = (sp.Integer(1), sp.Integer(-1), sp.Integer(2), sp.Rational(1, 2))
RADII = np.logspace(-1, -4, 10)


class Verdict(Enum):
    CONTINUOUS = "continuous"  # substitution works: the limit is f(a, b)
    DOES_NOT_EXIST = "dne"  # proven by paths
    PROVEN = "proven"  # proven by a polar bound
    LIKELY = "likely"  # all paths agree and max |f - L| on small circles → 0 numerically
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Path:
    equation: sp.Basic  # the curve in x, y, e.g. Eq(y, x**2)
    u: sp.Expr  # x - a as a function of t
    v: sp.Expr  # y - b as a function of t
    parameter: sp.Symbol | None = None
    two_sided: bool = True  # also take t → 0⁻

    def with_parameter(self, value: sp.Expr, a: sp.Expr, b: sp.Expr) -> "Path":
        u, v = self.u.subs(self.parameter, value), self.v.subs(self.parameter, value)
        return Path(_label(u, v, a, b), u, v, None, self.two_sided)

    @property
    def label(self) -> str:
        """LaTeX, e.g. ``y = x^{2}``."""
        return sp.latex(self.equation)

    @property
    def text(self) -> str:
        """Plain text for plot legends, e.g. ``y = x^2``."""
        lhs, rhs = self.equation.args
        return f"{sp.sstr(lhs)} = {sp.sstr(rhs)}".replace("**", "^")


@dataclass(frozen=True)
class PathResult:
    path: Path
    restricted: sp.Expr  # f along the path, as a function of t
    plus: sp.Expr | None  # limit as t → 0⁺; sp.nan if it does not exist; None if SymPy failed
    minus: sp.Expr | None
    in_domain: bool = True  # False: f is undefined along the path, so it says nothing

    def values(self) -> list[tuple[str, sp.Expr]]:
        if not self.in_domain:
            return []
        out = [("+", self.plus)] if self.plus is not None else []
        if self.path.two_sided and self.minus is not None:
            out.append(("-", self.minus))
        return out

    @property
    def depends_on_parameter(self) -> bool:
        p = self.path.parameter
        return p is not None and any(val.has(p) for _, val in self.values())


@dataclass(frozen=True)
class PolarResult:
    expr: sp.Expr  # f - L in polar coordinates around (a, b)
    radial: sp.Expr | None = None  # g(r) with f - L = g(r) h(θ)
    angular: sp.Expr | None = None  # h(θ)
    bound: sp.Expr | None = None  # |h(θ)| ≤ bound
    rigorous: bool = False  # bound proven (h is a polynomial in sin θ, cos θ)


@dataclass(frozen=True)
class Profile:
    radii: np.ndarray
    sup: np.ndarray  # max over the circle of |f - L| (or 1/|f| when L is infinite)
    argmax: np.ndarray  # (len(radii), 2): the (x - a, y - b) where it is attained
    tends_to_zero: bool


@dataclass
class LimitAnalysis:
    f: sp.Expr
    a: sp.Expr
    b: sp.Expr
    value_at_point: sp.Expr | None = None
    verdict: Verdict = Verdict.INCONCLUSIVE
    limit: sp.Expr | None = None
    families: list[PathResult] = field(default_factory=list)  # every path tried, in order
    witnesses: tuple[tuple[PathResult, str], ...] = ()  # the paths that settle the question
    polar: PolarResult | None = None
    profile: Profile | None = None
    suggested: PathResult | None = None  # curve found from the numerics
    iterated_xy: sp.Expr | None = None  # lim_{x→a} lim_{y→b} f
    iterated_yx: sp.Expr | None = None  # lim_{y→b} lim_{x→a} f


# ---------------------------------------------------------------- helpers

def _label(u: sp.Expr, v: sp.Expr, a: sp.Expr, b: sp.Expr) -> sp.Basic:
    """Equation of the path (a + u(t), b + v(t)) in x, y, when one coordinate is t itself."""
    dx, dy = X - a, Y - b
    if u == 0:
        return sp.Eq(X, a, evaluate=False)
    if v == 0:
        return sp.Eq(Y, b, evaluate=False)
    if u.has(T) and sp.Poly(u, T).degree() == 1 and u.coeff(T) in (1, -1):
        return sp.Eq(dy, v.subs(T, dx / u.coeff(T)), evaluate=False)
    return sp.Eq(dx, u.subs(T, dy / v.coeff(T)), evaluate=False)


def _families(a: sp.Expr, b: sp.Expr) -> list[Path]:
    dx, dy = X - a, Y - b
    lat = lambda eq: sp.Eq(*eq.args, evaluate=False)  # noqa: E731
    return [
        Path(_label(T, sp.S.Zero, a, b), T, sp.S.Zero),
        Path(_label(sp.S.Zero, T, a, b), sp.S.Zero, T),
        Path(lat(sp.Eq(dy, M * dx)), T, M * T, M),
        Path(_label(T, T, a, b), T, T),
        Path(_label(T, -T, a, b), T, -T),
        Path(lat(sp.Eq(dy, K * dx**2)), T, K * T**2, K),
        Path(lat(sp.Eq(dx, K * dy**2)), K * T**2, T, K),
        Path(lat(sp.Eq(dy, K * dx**3)), T, K * T**3, K),
        Path(lat(sp.Eq(dx, K * dy**3)), K * T**3, T, K),
    ]


def _clean(value: sp.Expr | None) -> sp.Expr | None:
    if value is None or isinstance(value, sp.Limit) or value.has(sp.Limit):
        return None
    if value is sp.nan or value.has(AccumBounds) or value.has(sp.nan):
        return sp.nan
    return value


def limit_or_none(expr: sp.Expr, var: sp.Symbol, at: sp.Expr, direction: str) -> sp.Expr | None:
    try:
        return _clean(sp.limit(expr, var, at, direction))
    except Exception:  # PoleError, NotImplementedError, ... : SymPy could not decide
        return None


def _restrict(f: sp.Expr, a: sp.Expr, b: sp.Expr, path: Path) -> sp.Expr:
    g = sp.together(f.subs({X: a + path.u, Y: b + path.v}, simultaneous=True))
    return sp.cancel(g) if g.is_rational_function(T) else g


def run_path(f: sp.Expr, a: sp.Expr, b: sp.Expr, path: Path) -> PathResult:
    g = _restrict(f, a, b, path)
    if g.has(sp.nan, sp.zoo, AccumBounds):
        return PathResult(path, g, None, None, in_domain=False)
    plus = limit_or_none(g, T, sp.S.Zero, "+")
    minus = limit_or_none(g, T, sp.S.Zero, "-") if path.two_sided else None
    return PathResult(path, g, plus, minus)


def same_value(p: sp.Expr, q: sp.Expr) -> bool:
    if p is sp.nan or q is sp.nan:
        return False
    if p.is_infinite or q.is_infinite:
        return p == q
    try:
        return sp.simplify(p - q) == 0
    except Exception:
        return abs(complex(p - q)) < 1e-12


def substitution(f: sp.Expr, a: sp.Expr, b: sp.Expr) -> sp.Expr | None:
    """f(a, b) if it is a finite real number, else None."""
    value = f.subs({X: a, Y: b}, simultaneous=True)
    if value.has(sp.nan, sp.zoo, sp.oo, -sp.oo, AccumBounds) or value.free_symbols:
        return None
    value = sp.simplify(value)
    return value if value.is_real and value.is_finite else None


def _factor_bound(h: sp.Expr) -> sp.Expr | None:
    """Bound |h| factor by factor: |sin(·)|, |cos(·)| ≤ 1 and constants are themselves."""
    if h.is_number:
        return abs(h)
    if isinstance(h, (sp.sin, sp.cos)) and h.args[0].is_real:
        return sp.S.One
    if isinstance(h, sp.Abs):
        return _factor_bound(h.args[0])
    if isinstance(h, sp.Pow) and h.exp.is_positive:
        base = _factor_bound(h.base)
        return None if base is None else base**h.exp
    if isinstance(h, sp.Mul):
        bounds = [_factor_bound(arg) for arg in h.args]
        return None if any(bd is None for bd in bounds) else sp.Mul(*bounds)
    return None


def _trig_bound(h: sp.Expr) -> sp.Expr | None:
    """A proven bound for |h(θ)|: factor by factor, or for a polynomial in sin θ, cos θ
    the sum of the absolute values of its coefficients."""
    bound = _factor_bound(h)
    if bound is not None:
        return bound
    c, s = sp.symbols("c s")
    expr = h.args[0] if isinstance(h, sp.Abs) else h
    expr = sp.expand(sp.expand_trig(expr)).subs({sp.cos(TH): c, sp.sin(TH): s})
    if expr.has(TH) or not expr.is_polynomial(c, s):
        return None
    return sum((abs(coeff) for coeff in sp.Poly(expr, c, s).coeffs()), sp.S.Zero)


def polar(f: sp.Expr, a: sp.Expr, b: sp.Expr, limit: sp.Expr) -> PolarResult:
    expr = sp.simplify(f.subs({X: a + R * sp.cos(TH), Y: b + R * sp.sin(TH)}, simultaneous=True) - limit)
    if expr == 0:
        return PolarResult(expr, sp.S.Zero, sp.S.One, sp.S.Zero, True)
    parts = sp.separatevars(expr, symbols=[R, TH], dict=True, force=True)
    if not parts:
        return PolarResult(expr)
    radial, angular = parts["coeff"] * parts[R], parts[TH]
    if limit_or_none(radial, R, sp.S.Zero, "+") != 0:
        return PolarResult(expr, radial, angular)
    bound = _trig_bound(angular)
    if bound is not None:
        return PolarResult(expr, radial, angular, bound, rigorous=True)
    theta = np.linspace(0, 2 * np.pi, 20001)
    values = evaluate(angular, (TH,), theta)
    if np.isnan(values).any():
        return PolarResult(expr, radial, angular)
    return PolarResult(expr, radial, angular, sp.Float(float(np.max(np.abs(values))), 4), rigorous=False)


def profile(f: sp.Expr, a: sp.Expr, b: sp.Expr, limit: sp.Expr, n: int = 20000) -> Profile | None:
    """max over |(x,y) - (a,b)| = r of the distance of f from the limit, for shrinking r."""
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a_f, b_f = float(a), float(b)

    def deviation(r: float, th: np.ndarray) -> np.ndarray:
        values = evaluate(f, (X, Y), a_f + r * np.cos(th), b_f + r * np.sin(th))
        if limit.is_infinite:
            sign = 1.0 if limit == sp.oo else -1.0
            with np.errstate(divide="ignore"):
                out = np.where(sign * values > 0, 1.0 / np.abs(values), np.inf)
            return np.where(np.isnan(values), np.nan, out)
        return np.abs(values - float(limit))

    sups, points = [], []
    for r in RADII:
        dev = deviation(r, theta)
        if np.isnan(dev).all():
            return None
        best = float(theta[np.nanargmax(dev)])
        step = 2 * np.pi / n
        for _ in range(3):  # zoom in around the maximum
            local = np.linspace(best - 3 * step, best + 3 * step, 601)
            local_dev = deviation(r, local)
            best = float(local[np.nanargmax(local_dev)])
            step /= 100
        sups.append(float(np.nanmax(deviation(r, np.array([best])))) if np.isfinite(best) else np.nan)
        sups[-1] = max(sups[-1], float(np.nanmax(dev)))
        points.append((r * np.cos(best), r * np.sin(best)))
    sup = np.array(sups)
    tends = bool(np.isfinite(sup).all() and (sup[-1] < 1e-4 or sup[-1] <= 0.05 * sup[0]))
    return Profile(RADII.copy(), sup, np.array(points), tends)


_POWERS = (sp.Integer(1), sp.Rational(3, 2), sp.Integer(2), sp.Rational(5, 2), sp.Integer(3), sp.Integer(4))


def suggest_path(points: np.ndarray, a: sp.Expr, b: sp.Expr) -> Path | None:
    """Fit |dependent| = k |t|^p to the points where |f - L| is largest on small circles."""
    pts = points[-6:]
    us, vs = pts[:, 0], pts[:, 1]
    for indep, dep, swapped in ((us, vs, False), (vs, us, True)):
        ai, ad = np.abs(indep), np.abs(dep)
        if np.any(ai < 1e-15) or np.any(ad < 1e-15):
            continue
        p_fit = np.polyfit(np.log(ai), np.log(ad), 1)[0]
        if p_fit < 0.85:  # the other variable is the independent one
            continue
        p = min(_POWERS, key=lambda q: abs(float(q) - p_fit))
        if abs(float(p) - p_fit) > 0.2:
            return None
        k_num = float(np.median(ad / ai ** float(p)))
        k = sp.Rational(k_num).limit_denominator(10)
        if k == 0 or abs(float(k) - k_num) > 0.05 * k_num:
            return None
        s_i, s_d = int(np.sign(np.median(indep))), int(np.sign(np.median(dep)))
        free, bound_ = s_i * T, s_d * k * T**p
        u, v = (bound_, free) if swapped else (free, bound_)
        return Path(_label(u, v, a, b), u, v, None, two_sided=False)
    return None


def iterated(f: sp.Expr, a: sp.Expr, b: sp.Expr) -> tuple[sp.Expr | None, sp.Expr | None]:
    def twice(first, at_first, second, at_second):
        inner = limit_or_none(f, first, at_first, "+-")
        if inner is None or inner is sp.nan:
            return inner
        return limit_or_none(inner, second, at_second, "+-")

    return twice(Y, b, X, a), twice(X, a, Y, b)


# ---------------------------------------------------------------- main entry

def _check_paths(results: list[PathResult]) -> tuple[tuple[tuple[PathResult, str], ...], sp.Expr | None]:
    """Return (witnesses, common value). Two witnesses with different values = limit does not exist."""
    concrete: list[tuple[PathResult, str, sp.Expr]] = []
    for res in results:
        concrete.extend((res, d, val) for d, val in res.values())
    for res, d, val in concrete:
        if val is sp.nan:
            return ((res, d),), None
    for i, (res1, d1, v1) in enumerate(concrete):
        for res2, d2, v2 in concrete[i + 1:]:
            if not same_value(v1, v2):
                return ((res1, d1), (res2, d2)), None
    return (), (concrete[0][2] if concrete else None)


def analyze_limit(f: sp.Expr, a: sp.Expr, b: sp.Expr) -> LimitAnalysis:
    a, b = sp.sympify(a), sp.sympify(b)
    out = LimitAnalysis(f, a, b)
    out.iterated_xy, out.iterated_yx = iterated(f, a, b)

    out.value_at_point = substitution(f, a, b)
    if out.value_at_point is not None:
        out.verdict, out.limit = Verdict.CONTINUOUS, out.value_at_point
        return out

    results: list[PathResult] = []
    for path in _families(a, b):
        res = run_path(f, a, b, path)
        out.families.append(res)
        if res.depends_on_parameter:  # make it concrete: two members with different limits
            results.extend(run_path(f, a, b, path.with_parameter(p, a, b)) for p in PARAMETER_SAMPLES)
        else:
            results.append(res)
    witnesses, common = _check_paths(results)
    if witnesses:
        out.verdict, out.witnesses = Verdict.DOES_NOT_EXIST, witnesses
        return out
    if common is None:
        return out
    out.limit = common

    if common.is_finite:
        out.polar = polar(f, a, b, common)
        if out.polar.rigorous:
            out.verdict = Verdict.PROVEN
            out.profile = profile(f, a, b, common)
            return out

    out.profile = profile(f, a, b, common)
    if out.profile is None:
        return out
    if out.profile.tends_to_zero:
        out.verdict = Verdict.LIKELY
        return out
    path = suggest_path(out.profile.argmax, a, b)
    if path is not None:
        out.suggested = run_path(f, a, b, path)
        witnesses, _ = _check_paths([*results, out.suggested])
        if witnesses:
            out.verdict, out.witnesses = Verdict.DOES_NOT_EXIST, witnesses
    return out
