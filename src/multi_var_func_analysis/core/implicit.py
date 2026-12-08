"""Implicit and inverse function theorems.

Implicit: equations F(x, y) = 0 (k equations, k dependent variables y). At a point P with
F(P) = 0, if det ∂F/∂y (P) ≠ 0 then near P the y's are C¹ functions of the rest. Their
derivatives come from differentiating the equations (implicit differentiation) and solving
the resulting linear systems, order by order.

Inverse: F: ℝⁿ → ℝⁿ with det J_F(p) ≠ 0 is locally invertible near p, and
J_{F⁻¹}(F(p)) = J_F(p)⁻¹.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field

import sympy as sp


def _nonzero_everywhere(e: sp.Expr) -> bool | None:
    """True if SymPy can show e ≠ 0 for all real values of its symbols."""
    e = sp.simplify(e)
    if e.is_positive or e.is_negative:
        return True
    if e.is_zero:
        return False
    return None


@dataclass
class ImplicitAnalysis:
    equations: list[sp.Expr]
    dependent: tuple[sp.Symbol, ...]
    independent: tuple[sp.Symbol, ...]
    point: dict[sp.Symbol, sp.Expr]
    residuals: list[sp.Expr]  # F(P); must all be 0
    jacobian_dep: sp.Matrix  # ∂F/∂(dependent), symbolic
    jacobian_dep_at: sp.Matrix | None
    determinant: sp.Expr | None  # at P
    det_symbolic: sp.Expr
    det_nonzero_everywhere: bool | None
    applies: bool
    general_first: dict[tuple[sp.Symbol, sp.Symbol], sp.Expr] = field(default_factory=dict)  # (y, x) → ∂y/∂x
    first: dict[tuple[sp.Symbol, sp.Symbol], sp.Expr] = field(default_factory=dict)  # at P
    second: dict[tuple[sp.Symbol, sp.Symbol, sp.Symbol], sp.Expr] = field(default_factory=dict)  # (y, x1, x2) at P


def implicit_analysis(
    equations: Sequence[sp.Expr],
    variables: Sequence[sp.Symbol],
    dependent: Sequence[sp.Symbol],
    point: Sequence[sp.Expr] | None,
    second_order: bool = True,
) -> ImplicitAnalysis:
    equations, variables, dependent = list(equations), tuple(variables), tuple(dependent)
    if len(dependent) != len(equations):
        raise ValueError(f"צריך בדיוק {len(equations)} משתנים תלויים (כמספר המשוואות)")
    independent = tuple(v for v in variables if v not in dependent)
    if not independent:
        raise ValueError("צריך לפחות משתנה בלתי תלוי אחד")
    jac = sp.Matrix(equations).jacobian(sp.Matrix(dependent))
    det_sym = sp.simplify(jac.det())

    if point is None:
        return ImplicitAnalysis(
            equations, dependent, independent, {}, [], jac, None, None, det_sym,
            _nonzero_everywhere(det_sym), False, _general_first(equations, dependent, independent),
        )

    P = dict(zip(variables, point))
    residuals = [sp.simplify(eq.subs(P, simultaneous=True)) for eq in equations]
    jac_at = jac.subs(P, simultaneous=True).applyfunc(sp.simplify)
    det = sp.simplify(jac_at.det())
    applies = all(r == 0 for r in residuals) and det != 0 and not det.has(sp.nan, sp.zoo)
    out = ImplicitAnalysis(
        equations, dependent, independent, P, residuals, jac, jac_at, det, det_sym,
        _nonzero_everywhere(det_sym), applies, _general_first(equations, dependent, independent),
    )
    if applies:
        out.first, out.second = _derivatives_at(equations, dependent, independent, P, second_order)
    return out


def _general_first(equations, dependent, independent) -> dict:
    """∂y/∂x = −(∂F/∂y)⁻¹ ∂F/∂x, as formulas (only when small enough to be readable)."""
    Fy = sp.Matrix(equations).jacobian(sp.Matrix(dependent))
    Fx = sp.Matrix(equations).jacobian(sp.Matrix(independent))
    if Fy.det() == 0 or len(dependent) > 2:
        return {}
    sol = (-Fy.inv() * Fx).applyfunc(sp.simplify)
    return {(y, x): sol[i, j] for i, y in enumerate(dependent) for j, x in enumerate(independent)}


def _derivatives_at(equations, dependent, independent, P, second_order):
    funcs = {y: sp.Function(y.name)(*independent) for y in dependent}
    eqs = [eq.subs(funcs, simultaneous=True) for eq in equations]
    point_subs = {**{funcs[y]: P[y] for y in dependent}, **{x: P[x] for x in independent}}

    def at_point(expr, derivative_subs):
        # Replace derivatives first (highest order first), then the functions, then the variables.
        ordered = sorted(derivative_subs.items(), key=lambda kv: -sp.count_ops(kv[0]))
        for k, v in ordered:
            expr = expr.subs(k, v)
        return expr.subs(point_subs)

    first: dict = {}
    first_subs: dict = {}
    for x in independent:
        unknowns = {y: sp.Symbol(f"d_{y.name}_{x.name}") for y in dependent}
        lin = [at_point(sp.diff(e, x), {sp.diff(funcs[y], x): unknowns[y] for y in dependent}) for e in eqs]
        sol = sp.solve(lin, list(unknowns.values()), dict=True)[0]
        for y in dependent:
            value = sp.simplify(sol[unknowns[y]])
            first[(y, x)] = value
            first_subs[sp.diff(funcs[y], x)] = value

    second: dict = {}
    if second_order:
        for x1, x2 in itertools.combinations_with_replacement(independent, 2):
            unknowns = {y: sp.Symbol(f"d2_{y.name}_{x1.name}{x2.name}") for y in dependent}
            subs = {**{sp.diff(funcs[y], x1, x2): unknowns[y] for y in dependent}, **first_subs}
            lin = [at_point(sp.diff(e, x1, x2), subs) for e in eqs]
            sol = sp.solve(lin, list(unknowns.values()), dict=True)[0]
            for y in dependent:
                second[(y, x1, x2)] = sp.simplify(sol[unknowns[y]])
    return first, second


def solvable_for_each(equation: sp.Expr, variables: Sequence[sp.Symbol], point: Sequence[sp.Expr]):
    """For one equation: for each variable, ∂F/∂v(P) and whether the theorem lets us solve for v."""
    P = dict(zip(variables, point))
    rows = []
    for v in variables:
        d = sp.diff(equation, v)
        val = sp.simplify(d.subs(P, simultaneous=True))
        rows.append((v, d, val, val != 0 and not val.has(sp.nan, sp.zoo)))
    return rows


# ---------------------------------------------------------------- inverse function

@dataclass
class InverseAnalysis:
    components: list[sp.Expr]
    variables: tuple[sp.Symbol, ...]
    jacobian: sp.Matrix
    det: sp.Expr
    det_nonzero_everywhere: bool | None
    inverse_jacobian: sp.Matrix | None  # J_F⁻¹ as formulas in the original variables
    point: tuple[sp.Expr, ...] | None = None
    image: tuple[sp.Expr, ...] | None = None  # F(p)
    det_at: sp.Expr | None = None
    inverse_jacobian_at: sp.Matrix | None = None
    explicit: list[tuple[sp.Expr, ...]] | None = None  # solutions of F(v) = w for v, in the new variables
    new_variables: tuple[sp.Symbol, ...] = ()
    inverse_jacobian_new: sp.Matrix | None = None  # J_{F⁻¹} written in the new variables (if explicit is unique)


def _round_trips(solution, new_variables, image, point) -> bool:
    """Does this branch of F⁻¹ send F(p) back to p? (Picks the branch of the local inverse at p.)"""
    try:
        back = [complex(c.subs(dict(zip(new_variables, image)), simultaneous=True).evalf()) for c in solution]
        return all(abs(b - complex(sp.N(p))) < 1e-9 for b, p in zip(back, point))
    except (TypeError, ValueError, ZeroDivisionError):
        return False


def inverse_analysis(
    components: Sequence[sp.Expr],
    variables: Sequence[sp.Symbol],
    point: Sequence[sp.Expr] | None = None,
    new_variables: Sequence[sp.Symbol] = (),
    try_explicit: bool = True,
) -> InverseAnalysis:
    components, variables = list(components), tuple(variables)
    if len(components) != len(variables):
        raise ValueError("F צריכה להיות מ-ℝⁿ ל-ℝⁿ: מספר הרכיבים חייב להיות שווה למספר המשתנים")
    J = sp.Matrix(components).jacobian(sp.Matrix(variables))
    det = sp.simplify(J.det())
    inv = J.inv().applyfunc(sp.simplify) if det != 0 else None
    out = InverseAnalysis(components, variables, J, det, _nonzero_everywhere(det), inv)
    if point is not None:
        P = dict(zip(variables, point))
        out.point = tuple(point)
        out.image = tuple(sp.simplify(c.subs(P, simultaneous=True)) for c in components)
        out.det_at = sp.simplify(det.subs(P, simultaneous=True))
        if out.det_at != 0 and inv is not None:
            out.inverse_jacobian_at = inv.subs(P, simultaneous=True).applyfunc(sp.simplify)
    if try_explicit and new_variables:
        new_variables = tuple(new_variables)
        out.new_variables = new_variables
        try:
            sols = sp.solve([c - w for c, w in zip(components, new_variables)], variables, dict=True)
            out.explicit = [tuple(sp.simplify(s[v]) for v in variables) for s in sols if set(variables) <= s.keys()]
        except NotImplementedError:
            out.explicit = None
        if out.explicit and len(out.explicit) > 1 and point is not None:
            out.explicit = [s for s in out.explicit if _round_trips(s, new_variables, out.image, point)]
        if out.explicit and len(out.explicit) == 1 and inv is not None:
            back = dict(zip(variables, out.explicit[0]))
            out.inverse_jacobian_new = inv.subs(back, simultaneous=True).applyfunc(
                lambda e: sp.simplify(sp.expand_trig(e))
            )
    return out
