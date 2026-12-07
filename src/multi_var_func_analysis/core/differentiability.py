"""Is f differentiable at (a, b)? Worked out in the order a solution is written.

f is given by a formula, and equals ``value`` at (a, b) and wherever the formula is undefined
(the usual "f(x, y) = ... for (x, y) ≠ (0, 0), f(0, 0) = 0").

0. Shortcut: if the formula's partial derivatives are defined (hence continuous) at the point,
   f is C¹ there and therefore differentiable.
1. Continuity: not continuous ⇒ not differentiable.
2. Partial derivatives by definition: one does not exist ⇒ not differentiable.
3. Directional derivatives: differentiable ⇒ D_u f = ∇f·u for every unit u. A mismatch ⇒ not.
4. The definition: ε(x, y) = [f - f(a,b) - f_x h - f_y k] / ‖(h, k)‖ → 0 ⇔ differentiable.
"""

from dataclasses import dataclass, field
from enum import Enum

import sympy as sp
from sympy.calculus.accumulationbounds import AccumBounds

from multi_var_func_analysis.core.limits import (
    LimitAnalysis,
    Verdict,
    X,
    Y,
    analyze_limit,
    limit_or_none,
    same_value,
    substitution,
)

H = sp.Symbol("h", real=True)
T = sp.Symbol("t", real=True)
P, Q = sp.symbols("p q", real=True, nonzero=True)

# Their derivatives (sign, Heaviside...) look defined at kinks, so the C¹ shortcut must not trust them.
_NON_SMOOTH = (sp.Abs, sp.sign, sp.Heaviside, sp.DiracDelta, sp.Max, sp.Min, sp.Piecewise, sp.floor, sp.ceiling)

DIRECTIONS = (
    (1 / sp.sqrt(2), 1 / sp.sqrt(2)),
    (1 / sp.sqrt(2), -1 / sp.sqrt(2)),
    (1 / sp.sqrt(5), 2 / sp.sqrt(5)),
    (2 / sp.sqrt(5), -1 / sp.sqrt(5)),
)


class DiffVerdict(Enum):
    DIFFERENTIABLE = "differentiable"
    LIKELY = "likely"  # the remainder tends to 0 numerically, proof still needed
    NOT_DIFFERENTIABLE = "not"
    UNKNOWN = "unknown"


class Stage(Enum):
    SMOOTH = "smooth"
    CONTINUITY = "continuity"
    PARTIALS = "partials"
    DIRECTIONAL = "directional"
    REMAINDER = "remainder"


@dataclass(frozen=True)
class OneSided:
    quotient: sp.Expr  # difference quotient as a function of h
    plus: sp.Expr | None
    minus: sp.Expr | None

    @property
    def value(self) -> sp.Expr | None:
        """The derivative, if both one-sided limits exist, are finite and agree."""
        p, m = self.plus, self.minus
        if p is None or m is None or p is sp.nan or m is sp.nan or not p.is_finite:
            return None
        return p if same_value(p, m) else None


@dataclass(frozen=True)
class DirectionCheck:
    unit: tuple[sp.Expr, sp.Expr]
    actual: sp.Expr | None  # lim_{t→0+} [f(p + t u) - f(p)] / t
    predicted: sp.Expr  # ∇f · u

    @property
    def matches(self) -> bool | None:
        if self.actual is None:
            return None
        return same_value(self.actual, self.predicted)


@dataclass
class DiffAnalysis:
    f: sp.Expr
    a: sp.Expr
    b: sp.Expr
    value: sp.Expr
    fx: sp.Expr  # derivatives of the formula (valid where the formula applies)
    fy: sp.Expr
    verdict: DiffVerdict = DiffVerdict.UNKNOWN
    stage: Stage = Stage.SMOOTH
    gradient: tuple[sp.Expr, sp.Expr] | None = None
    continuity: LimitAnalysis | None = None
    partial_x: OneSided | None = None
    partial_y: OneSided | None = None
    general_direction: sp.Expr | None = None  # D_u f for u = (p, q), if SymPy finds it
    directions: list[DirectionCheck] = field(default_factory=list)
    remainder_expr: sp.Expr | None = None
    remainder: LimitAnalysis | None = None


def along(f: sp.Expr, value: sp.Expr, x: sp.Expr, y: sp.Expr) -> sp.Expr:
    """f at (x, y), using ``value`` where the formula is undefined."""
    g = f.subs({X: x, Y: y}, simultaneous=True)
    if g.has(sp.nan, sp.zoo, AccumBounds):
        return value
    return g


def _quotient(expr: sp.Expr, var: sp.Symbol) -> sp.Expr:
    expr = sp.together(expr)
    return sp.cancel(expr) if expr.is_rational_function(var) else sp.simplify(expr)


def _partial(f: sp.Expr, value: sp.Expr, a: sp.Expr, b: sp.Expr, axis: int) -> OneSided:
    point = (a + H, b) if axis == 0 else (a, b + H)
    q = _quotient((along(f, value, *point) - value) / H, H)
    return OneSided(q, limit_or_none(q, H, 0, "+"), limit_or_none(q, H, 0, "-"))


def is_smooth_at(f: sp.Expr, a: sp.Expr, b: sp.Expr) -> tuple[sp.Expr, sp.Expr] | None:
    """∇f(a, b) when the formula is C¹ near the point, else None."""
    if f.has(*_NON_SMOOTH):
        return None
    fx, fy = sp.diff(f, X), sp.diff(f, Y)
    gx, gy = substitution(fx, a, b), substitution(fy, a, b)
    return (gx, gy) if gx is not None and gy is not None else None


def analyze_differentiability(f: sp.Expr, a: sp.Expr, b: sp.Expr, value: sp.Expr | None = None) -> DiffAnalysis:
    a, b = sp.sympify(a), sp.sympify(b)
    at_point = substitution(f, a, b)
    if value is None:
        if at_point is None:
            raise ValueError("הנוסחה לא מוגדרת בנקודה — יש להגדיר את f(a,b)")
        value = at_point
    out = DiffAnalysis(f, a, b, sp.sympify(value), sp.diff(f, X), sp.diff(f, Y))

    # 0. C¹ shortcut
    if at_point is not None and same_value(at_point, out.value):
        grad = is_smooth_at(f, a, b)
        if grad is not None:
            out.verdict, out.stage, out.gradient = DiffVerdict.DIFFERENTIABLE, Stage.SMOOTH, grad
            return out

    # 1. continuity
    out.stage = Stage.CONTINUITY
    out.continuity = cont = analyze_limit(f, a, b)
    if cont.verdict is Verdict.DOES_NOT_EXIST or (cont.limit is not None and not same_value(cont.limit, out.value)):
        out.verdict = DiffVerdict.NOT_DIFFERENTIABLE
        return out

    # 2. partial derivatives
    out.stage = Stage.PARTIALS
    out.partial_x = _partial(f, out.value, a, b, 0)
    out.partial_y = _partial(f, out.value, a, b, 1)
    fx0, fy0 = out.partial_x.value, out.partial_y.value
    if fx0 is None or fy0 is None:
        both_computed = all(
            s.plus is not None and s.minus is not None for s in (out.partial_x, out.partial_y)
        )
        out.verdict = DiffVerdict.NOT_DIFFERENTIABLE if both_computed else DiffVerdict.UNKNOWN
        return out
    out.gradient = (fx0, fy0)

    # 3. directional derivatives
    out.stage = Stage.DIRECTIONAL
    general = _quotient((along(f, out.value, a + T * P, b + T * Q) - out.value) / T, T)
    out.general_direction = limit_or_none(general, T, 0, "+")
    for p, q in DIRECTIONS:
        quotient = _quotient((along(f, out.value, a + T * p, b + T * q) - out.value) / T, T)
        actual = limit_or_none(quotient, T, 0, "+")
        out.directions.append(DirectionCheck((p, q), actual, sp.simplify(fx0 * p + fy0 * q)))
    if any(d.matches is False for d in out.directions):
        out.verdict = DiffVerdict.NOT_DIFFERENTIABLE
        return out

    # 4. the definition
    out.stage = Stage.REMAINDER
    h, k = X - a, Y - b
    out.remainder_expr = (f - out.value - fx0 * h - fy0 * k) / sp.sqrt(h**2 + k**2)
    out.remainder = rem = analyze_limit(out.remainder_expr, a, b)
    if rem.verdict is Verdict.DOES_NOT_EXIST or (rem.limit is not None and rem.limit != 0):
        out.verdict = DiffVerdict.NOT_DIFFERENTIABLE
    elif rem.limit == 0 and rem.verdict in (Verdict.PROVEN, Verdict.CONTINUOUS):
        out.verdict = DiffVerdict.DIFFERENTIABLE
    elif rem.limit == 0 and rem.verdict is Verdict.LIKELY:
        out.verdict = DiffVerdict.LIKELY
    return out
