"""Symbolic calculus tools: directional derivative, tangent plane, chain rule, Jacobians,
higher-order partial derivatives and Taylor polynomials. Every function returns the
intermediate results too, so the UI can show the work step by step."""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import sympy as sp


def simplify(e: sp.Expr) -> sp.Expr:
    return sp.simplify(e)


def gradient(f: sp.Expr, variables: Sequence[sp.Symbol]) -> list[sp.Expr]:
    return [sp.diff(f, v) for v in variables]


def at(e: sp.Expr | sp.Matrix, variables: Sequence[sp.Symbol], point: Sequence[sp.Expr]):
    """Exact value at a point."""
    subs = dict(zip(variables, point))
    if isinstance(e, sp.MatrixBase):
        return e.subs(subs, simultaneous=True).applyfunc(sp.simplify)
    return sp.simplify(e.subs(subs, simultaneous=True))


def is_defined(e: sp.Expr) -> bool:
    return not e.has(sp.nan, sp.zoo, sp.oo, -sp.oo) and e.is_finite is not False


# ---------------------------------------------------------------- directional derivative

@dataclass(frozen=True)
class Directional:
    gradient: list[sp.Expr]
    gradient_at: list[sp.Expr]
    direction: list[sp.Expr]
    norm: sp.Expr
    unit: list[sp.Expr]
    value: sp.Expr


def directional_derivative(
    f: sp.Expr, variables: Sequence[sp.Symbol], point: Sequence[sp.Expr], direction: Sequence[sp.Expr]
) -> Directional:
    grad = gradient(f, variables)
    grad_at = [at(g, variables, point) for g in grad]
    norm = sp.sqrt(sum(sp.sympify(d) ** 2 for d in direction))
    if norm == 0:
        raise ValueError("וקטור הכיוון הוא וקטור האפס")
    unit = [sp.simplify(d / norm) for d in direction]
    value = sp.simplify(sum(g * u for g, u in zip(grad_at, unit)))
    return Directional(grad, grad_at, list(direction), sp.simplify(norm), unit, value)


# ---------------------------------------------------------------- tangent plane

@dataclass(frozen=True)
class TangentPlane:
    normal: list[sp.Expr]  # ∇F(P)
    level: sp.Expr  # F(P)
    lhs: sp.Expr  # ∇F(P)·(X - P), the plane is lhs = 0
    expanded: sp.Eq  # a x + b y + c z = d
    intercepts: list[sp.Expr | None]  # where the plane meets each axis (None: parallel to it)


def tangent_plane(F: sp.Expr, variables: Sequence[sp.Symbol], point: Sequence[sp.Expr]) -> TangentPlane:
    normal = [at(g, variables, point) for g in gradient(F, variables)]
    if any(not is_defined(n) for n in normal):
        raise ValueError("הגרדיאנט לא מוגדר בנקודה")
    if all(n == 0 for n in normal):
        raise ValueError("∇F(P) = 0, ולכן משפט המישור המשיק לא חל בנקודה זו")
    lhs = sum((n * (v - p) for n, v, p in zip(normal, variables, point)), sp.S.Zero)
    rhs = sp.simplify(sum(n * p for n, p in zip(normal, point)))
    expanded = sp.Eq(sum(n * v for n, v in zip(normal, variables)), rhs, evaluate=False)
    intercepts = [sp.simplify(rhs / n) if n != 0 else None for n in normal]
    return TangentPlane(normal, at(F, variables, point), lhs, expanded, intercepts)


# ---------------------------------------------------------------- chain rule

@dataclass(frozen=True)
class ChainRule:
    parameter: sp.Symbol
    terms: list[tuple[sp.Symbol, sp.Expr, sp.Expr]]  # (x_i, ∂f/∂x_i, dx_i/dt)
    by_chain_rule: sp.Expr  # Σ ∂f/∂x_i(x(t)) · dx_i/dt, in terms of the parameters
    direct: sp.Expr  # d/dt f(x(t)) computed after substituting
    agree: bool


def chain_rule(
    f: sp.Expr,
    outer: Sequence[sp.Symbol],
    inner: Sequence[sp.Expr],
    parameters: Sequence[sp.Symbol],
) -> list[ChainRule]:
    subs = dict(zip(outer, inner))
    composed = f.subs(subs, simultaneous=True)
    out = []
    for t in parameters:
        terms = [(v, sp.diff(f, v), sp.diff(x_t, t)) for v, x_t in zip(outer, inner)]
        total = sp.simplify(sum(df.subs(subs, simultaneous=True) * dx for _, df, dx in terms))
        direct = sp.simplify(sp.diff(composed, t))
        out.append(ChainRule(t, terms, total, direct, sp.simplify(total - direct) == 0))
    return out


# ---------------------------------------------------------------- Jacobians

def jacobian(components: Sequence[sp.Expr], variables: Sequence[sp.Symbol]) -> sp.Matrix:
    return sp.Matrix(components).jacobian(sp.Matrix(variables))


@dataclass(frozen=True)
class CompositionJacobian:
    f_at: list[sp.Expr]  # f(p)
    jf_at: sp.Matrix  # J_f(p)
    jg_at: sp.Matrix  # J_g(f(p))
    product: sp.Matrix  # J_g(f(p)) · J_f(p)
    direct: sp.Matrix  # J_{g∘f}(p) computed from the composition
    determinant: sp.Expr | None


def composition_jacobian(
    g: Sequence[sp.Expr], f: Sequence[sp.Expr], variables: Sequence[sp.Symbol], point: Sequence[sp.Expr]
) -> CompositionJacobian:
    """J_{g∘f}(p) = J_g(f(p)) · J_f(p), where g is written in the same variable names."""
    if len(f) != len(variables):
        raise ValueError(f"ל-f צריכים להיות {len(variables)} רכיבים (כמספר המשתנים), כדי ש-g∘f יוגדר")
    f_at = [at(c, variables, point) for c in f]
    jf_at = at(jacobian(f, variables), variables, point)
    jg_at = at(jacobian(g, variables), variables, f_at)
    product = (jg_at * jf_at).applyfunc(sp.simplify)
    composed = [c.subs(dict(zip(variables, f)), simultaneous=True) for c in g]
    direct = at(jacobian(composed, variables), variables, point)
    det = sp.simplify(product.det()) if product.is_square else None
    return CompositionJacobian(f_at, jf_at, jg_at, product, direct, det)


# ---------------------------------------------------------------- higher-order partials

def partial_sequence(f: sp.Expr, order: Sequence[sp.Symbol]) -> sp.Expr:
    """Differentiate by order[0], then order[1], ... (f_{xyy} = ((f_x)_y)_y)."""
    for v in order:
        f = sp.diff(f, v)
    return sp.simplify(f)


@dataclass(frozen=True)
class HigherPartial:
    order: list[sp.Symbol]  # as requested
    steps: list[tuple[sp.Symbol, sp.Expr]]  # (variable, result after differentiating by it)
    result: sp.Expr
    smart_order: list[sp.Symbol]  # an order with the smallest intermediate expressions
    smart_steps: list[tuple[sp.Symbol, sp.Expr]]


def _steps(f: sp.Expr, order: Sequence[sp.Symbol]) -> list[tuple[sp.Symbol, sp.Expr]]:
    steps = []
    for v in order:
        f = sp.simplify(sp.diff(f, v))
        steps.append((v, f))
    return steps


def higher_partial(f: sp.Expr, order: Sequence[sp.Symbol]) -> HigherPartial:
    steps = _steps(f, order)
    # By Schwarz the order does not matter (for C^k functions). Greedy: at each step take the
    # variable whose derivative is shortest, e.g. one that kills a complicated term.
    remaining, current, smart = list(order), f, []
    while remaining:
        options = {v: sp.simplify(sp.diff(current, v)) for v in dict.fromkeys(remaining)}
        best = min(options, key=lambda v: sp.count_ops(options[v]))
        current = options[best]
        smart.append((best, current))
        remaining.remove(best)
    return HigherPartial(list(order), steps, steps[-1][1] if steps else f, [v for v, _ in smart], smart)


# ---------------------------------------------------------------- Taylor

@dataclass(frozen=True)
class Taylor:
    degree_terms: list[sp.Expr]  # term of each total degree 0..n
    polynomial: sp.Expr
    derivatives: dict[tuple[int, ...], sp.Expr]  # α → ∂^α f(a), read off as coefficient · α!
    gradient_at: list[sp.Expr]
    hessian_at: sp.Matrix


def taylor(f: sp.Expr, variables: Sequence[sp.Symbol], point: Sequence[sp.Expr], n: int) -> Taylor:
    """P_n(x) = Σ_{|α| ≤ n} ∂^α f(a) / α! · (x - a)^α."""
    shifts = [v - p for v, p in zip(variables, point)]
    degree_terms = []
    derivatives: dict[tuple[int, ...], sp.Expr] = {}
    for k in range(n + 1):
        term = sp.S.Zero
        for combo in itertools.combinations_with_replacement(range(len(variables)), k):
            alpha = [combo.count(i) for i in range(len(variables))]
            deriv = f
            for i, m in enumerate(alpha):
                if m:
                    deriv = sp.diff(deriv, variables[i], m)
            value = at(deriv, variables, point)
            derivatives[tuple(alpha)] = value
            coeff = value / math.prod(math.factorial(m) for m in alpha)
            if coeff != 0:
                term += coeff * sp.Mul(*(s**m for s, m in zip(shifts, alpha)))
        degree_terms.append(term)
    grad_at = [at(g, variables, point) for g in gradient(f, variables)]
    hess_at = at(sp.hessian(f, variables), variables, point)
    return Taylor(degree_terms, sp.Add(*degree_terms), derivatives, grad_at, hess_at)
