"""Critical points, quadratic forms and Lagrange multipliers, following the course notes:

* Quadratic forms: Sylvester's criterion on the leading principal minors.
* Unconstrained: at a critical point, Φ(h) = hᵀ H_f h decides (for two variables
  Δ = f_xx f_yy − f_xy²). When H is singular and semidefinite the test says nothing, and the
  sign of f(p + t d) − f(p) along lines is examined instead.
* Constrained: L = f + Σ λ_i g_i, solve ∇L = 0 with g = 0, and classify each candidate by Φ
  (the Hessian of L) on T = {h : g'(x₀) h = 0}.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import sympy as sp

from multi_var_func_analysis.core.plotting import evaluate

T = sp.Symbol("t", real=True)


class Definiteness(Enum):
    POSITIVE = "positive"  # positive definite
    NEGATIVE = "negative"
    INDEFINITE = "indefinite"  # takes both signs
    POS_SEMI = "positive semidefinite"  # ≥ 0 and singular
    NEG_SEMI = "negative semidefinite"
    ZERO = "zero"
    UNKNOWN = "unknown"  # signs depend on parameters SymPy cannot decide


class Kind(Enum):
    MIN = "min"
    MAX = "max"
    SADDLE = "saddle"  # no extremum
    LIKELY_MIN = "likely min"  # numerical evidence only
    LIKELY_MAX = "likely max"
    LIKELY_SADDLE = "likely saddle"
    UNKNOWN = "unknown"


def sign(e: sp.Expr) -> int | None:
    e = sp.simplify(e)
    if e.is_zero:
        return 0
    if e.is_positive:
        return 1
    if e.is_negative:
        return -1
    if not e.free_symbols:
        v = float(e)
        return 0 if abs(v) < 1e-14 else (1 if v > 0 else -1)
    return None


# ---------------------------------------------------------------- quadratic forms

@dataclass(frozen=True)
class QuadraticForm:
    matrix: sp.Matrix
    minors: list[sp.Expr]  # leading principal minors D_1 .. D_n
    eigenvalues: list[sp.Expr] | None
    definiteness: Definiteness
    by_sylvester: bool  # decided by the minors alone


def leading_minors(m: sp.Matrix) -> list[sp.Expr]:
    return [sp.simplify(m[:k, :k].det()) for k in range(1, m.rows + 1)]


def classify_form(m: sp.Matrix) -> QuadraticForm:
    m = m.applyfunc(sp.simplify)
    minors = leading_minors(m)
    signs = [sign(d) for d in minors]
    eig = None
    if all(s is not None for s in signs):
        if all(s == 1 for s in signs):
            return QuadraticForm(m, minors, None, Definiteness.POSITIVE, True)
        if all(s == (-1) ** (k + 1) for k, s in enumerate(signs)):
            return QuadraticForm(m, minors, None, Definiteness.NEGATIVE, True)
        if signs[-1] != 0:  # invertible and not definite
            return QuadraticForm(m, minors, None, Definiteness.INDEFINITE, True)
    # Singular (or undecided): look at the eigenvalues.
    try:
        eig = [sp.simplify(ev) for ev, mult in m.eigenvals().items() for _ in range(mult)]
        eig_signs = [sign(ev) for ev in eig]
    except Exception:
        eig_signs = [None]
    if None in eig_signs:
        return QuadraticForm(m, minors, eig, Definiteness.UNKNOWN, False)
    pos, neg = 1 in eig_signs, -1 in eig_signs
    if pos and neg:
        d = Definiteness.INDEFINITE
    elif pos:
        d = Definiteness.POS_SEMI if 0 in eig_signs else Definiteness.POSITIVE
    elif neg:
        d = Definiteness.NEG_SEMI if 0 in eig_signs else Definiteness.NEGATIVE
    else:
        d = Definiteness.ZERO
    return QuadraticForm(m, minors, eig, d, False)


def form_matrix(phi: sp.Expr, h: Sequence[sp.Symbol]) -> sp.Matrix:
    """Symmetric matrix A with Φ(h) = hᵀ A h (Φ must be a quadratic form)."""
    return sp.hessian(phi, h) / 2


# ---------------------------------------------------------------- unconstrained

@dataclass(frozen=True)
class LineWitness:
    direction: tuple[sp.Expr, ...]
    leading: sp.Expr  # lowest-order nonzero term of f(p + t d) − f(p), or 0


@dataclass
class CriticalPoint:
    point: tuple[sp.Expr, ...]
    value: sp.Expr
    hessian: sp.Matrix
    form: QuadraticForm
    kind: Kind = Kind.UNKNOWN
    lines: list[LineWitness] = field(default_factory=list)  # used when the Hessian is not enough
    numeric_example: tuple[float, ...] | None = None  # a nearby point on the other side


@dataclass
class CriticalAnalysis:
    f: sp.Expr
    variables: tuple[sp.Symbol, ...]
    gradient: list[sp.Expr]
    points: list[CriticalPoint]
    families: list[dict]  # solutions that are curves/surfaces of critical points
    complete: bool  # False when SymPy could not solve ∇f = 0


def _directions(n: int) -> list[tuple[int, ...]]:
    base = [v for v in itertools.product((-2, -1, 0, 1, 2), repeat=n) if any(v)]
    seen, out = set(), []
    for v in base:  # one per line through the origin, simplest first
        g = int(np.gcd.reduce([abs(c) for c in v]))
        prim = tuple(int(c) // g for c in v)
        first = next(c for c in prim if c)
        prim = tuple(c * (1 if first > 0 else -1) for c in prim)
        if prim not in seen:
            seen.add(prim)
            out.append(prim)
    return sorted(out, key=lambda d: (sum(abs(c) for c in d), d))


def _leading(g: sp.Expr, order: int = 9) -> sp.Expr:
    if sp.simplify(g) == 0:
        return sp.S.Zero
    s = sp.series(g, T, 0, order).removeO()
    for term in sorted(sp.Add.make_args(sp.expand(s)), key=lambda e: sp.degree(e, T)):
        if term != 0:
            return term
    return sp.S.Zero


def _line_test(f, variables, point, value) -> tuple[Kind, list[LineWitness]]:
    """Signs of f(p + t d) − f(p) along lines: an odd leading power, or two opposite signs, prove a saddle."""
    witnesses: list[LineWitness] = []
    pos = neg = None
    for d in _directions(len(variables)):
        g = f.subs({v: p + T * c for v, p, c in zip(variables, point, d)}, simultaneous=True) - value
        lead = _leading(g)
        w = LineWitness(d, lead)
        if lead == 0:
            continue
        deg = sp.degree(lead, T)
        coeff = sign(lead / T**deg)
        if coeff is None:
            continue
        if deg % 2 == 1:
            return Kind.SADDLE, [w]
        if coeff > 0 and pos is None:
            pos = w
        if coeff < 0 and neg is None:
            neg = w
        if pos and neg:
            return Kind.SADDLE, [pos, neg]
        if len(witnesses) < 4:
            witnesses.append(w)
    if pos and not neg:
        return Kind.LIKELY_MIN, witnesses
    if neg and not pos:
        return Kind.LIKELY_MAX, witnesses
    return Kind.UNKNOWN, witnesses


def _sphere(n: int, count: int = 2000) -> np.ndarray:
    if n == 1:
        return np.array([[1.0], [-1.0]])
    if n == 2:
        t = np.linspace(0, 2 * np.pi, count, endpoint=False)
        return np.stack([np.cos(t), np.sin(t)], axis=1)
    pts = np.random.default_rng(0).normal(size=(count * 4, n))
    return pts / np.linalg.norm(pts, axis=1, keepdims=True)


def _numeric_side(f, variables, point, value, expect: int) -> tuple[float, ...] | None:
    """A point near p where f − f(p) has the sign opposite to ``expect`` (None if not found)."""
    p = np.array([float(c) for c in point])
    fp = float(value)
    for r in (1e-1, 3e-2, 1e-2):
        pts = p + r * _sphere(len(variables))
        vals = evaluate(f, variables, *pts.T) - fp
        bad = np.where(expect * vals < -1e-12 * max(1.0, abs(fp)))[0]
        if bad.size:
            return tuple(pts[bad[0]])
    return None


def classify_critical_point(f, variables, point) -> CriticalPoint:
    subs = dict(zip(variables, point))
    value = sp.simplify(f.subs(subs, simultaneous=True))
    hess = sp.hessian(f, variables).subs(subs, simultaneous=True).applyfunc(sp.simplify)
    form = classify_form(hess)
    cp = CriticalPoint(tuple(point), value, hess, form)
    simple = {
        Definiteness.POSITIVE: Kind.MIN,
        Definiteness.NEGATIVE: Kind.MAX,
        Definiteness.INDEFINITE: Kind.SADDLE,
    }
    if form.definiteness in simple:
        cp.kind = simple[form.definiteness]
        return cp
    if form.definiteness is Definiteness.UNKNOWN:
        return cp
    # Semidefinite or zero Hessian: the second-order test is inconclusive.
    cp.kind, cp.lines = _line_test(f, variables, point, value)
    if cp.kind in (Kind.LIKELY_MIN, Kind.LIKELY_MAX) and not any(c.free_symbols for c in point):
        expect = 1 if cp.kind is Kind.LIKELY_MIN else -1
        cp.numeric_example = _numeric_side(f, variables, point, value, expect)
        if cp.numeric_example is not None:
            cp.kind = Kind.LIKELY_SADDLE
    return cp


def _is_real_point(sol: dict, variables) -> bool:
    return all(sol[v].is_real is not False for v in variables)


def critical_points(f: sp.Expr, variables: Sequence[sp.Symbol]) -> CriticalAnalysis:
    variables = tuple(variables)
    grad = [sp.diff(f, v) for v in variables]
    out = CriticalAnalysis(f, variables, grad, [], [], True)
    try:
        solutions = sp.solve(grad, variables, dict=True)
    except NotImplementedError:
        out.complete = False
        return out
    for sol in solutions:
        if not set(variables) <= sol.keys():
            out.families.append(sol)
            continue
        if not _is_real_point(sol, variables):
            continue
        point = tuple(sp.simplify(sol[v]) for v in variables)
        subs = dict(zip(variables, point))
        if any(e.subs(subs, simultaneous=True).has(sp.nan, sp.zoo) for e in (f, *grad)):
            continue  # not in the domain (e.g. on the boundary of a square root)
        out.points.append(classify_critical_point(f, variables, point))
    return out


# ---------------------------------------------------------------- Lagrange

@dataclass
class Candidate:
    point: tuple[sp.Expr, ...]
    multipliers: tuple[sp.Expr, ...]
    value: sp.Expr
    regular: bool  # rank g'(x₀) = m
    tangent_basis: sp.Matrix | None = None  # columns span T_{x₀}
    restricted: QuadraticForm | None = None  # Φ on T, in the basis coordinates
    kind: Kind = Kind.UNKNOWN


@dataclass
class LagrangeAnalysis:
    f: sp.Expr
    constraints: list[sp.Expr]
    variables: tuple[sp.Symbol, ...]
    multipliers: tuple[sp.Symbol, ...]
    lagrangian: sp.Expr
    equations: list[sp.Expr]
    candidates: list[Candidate]
    singular_points: list[tuple[sp.Expr, ...]]  # g = 0 and rank g' < m (checked separately)
    complete: bool = True


def lagrange(f: sp.Expr, constraints: Sequence[sp.Expr], variables: Sequence[sp.Symbol]) -> LagrangeAnalysis:
    variables = tuple(variables)
    m = len(constraints)
    lams = tuple(sp.symbols(f"lambda1:{m + 1}", real=True)) if m > 1 else (sp.Symbol("lambda", real=True),)
    L = f + sum(lam * g for lam, g in zip(lams, constraints))
    equations = [sp.diff(L, v) for v in variables] + list(constraints)
    out = LagrangeAnalysis(f, list(constraints), variables, lams, L, equations, [], [])
    jac = sp.Matrix(constraints).jacobian(sp.Matrix(variables))
    hess_L = sp.hessian(L, variables)
    try:
        solutions = sp.solve(equations, (*variables, *lams), dict=True)
    except NotImplementedError:
        out.complete = False
        solutions = []
    for sol in solutions:
        if not set(variables) <= sol.keys() or not _is_real_point(sol, variables):
            continue
        point = tuple(sp.simplify(sol[v]) for v in variables)
        mult = tuple(sp.simplify(sol.get(lam, lam)) for lam in lams)
        subs = {**dict(zip(variables, point)), **dict(zip(lams, mult))}
        value = sp.simplify(f.subs(subs, simultaneous=True))
        J = jac.subs(subs, simultaneous=True).applyfunc(sp.simplify)
        cand = Candidate(point, mult, value, J.rank() == m)
        if cand.regular:
            basis = J.nullspace()
            if not basis:
                cand.kind = Kind.UNKNOWN  # T = {0}: isolated point of the constraint set
            else:
                B = sp.Matrix.hstack(*basis)
                H = hess_L.subs(subs, simultaneous=True)
                cand.tangent_basis = B
                cand.restricted = classify_form((B.T * H * B).applyfunc(sp.simplify))
                cand.kind = {
                    Definiteness.POSITIVE: Kind.MIN,
                    Definiteness.NEGATIVE: Kind.MAX,
                    Definiteness.INDEFINITE: Kind.SADDLE,
                }.get(cand.restricted.definiteness, Kind.UNKNOWN)
        out.candidates.append(cand)
    out.candidates.sort(key=lambda c: float(c.value) if not c.value.free_symbols else 0.0)
    if m == 1:  # points of the constraint where ∇g = 0 are not covered by the theorem
        try:
            sing = sp.solve([*[sp.diff(constraints[0], v) for v in variables], constraints[0]], variables, dict=True)
            out.singular_points = [
                tuple(s[v] for v in variables) for s in sing if set(variables) <= s.keys() and _is_real_point(s, variables)
            ]
        except NotImplementedError:
            pass
    return out
