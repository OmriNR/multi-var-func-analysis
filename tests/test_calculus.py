import pytest
import sympy as sp

from multi_var_func_analysis.core.calculus import (
    chain_rule,
    composition_jacobian,
    directional_derivative,
    higher_partial,
    tangent_plane,
    taylor,
)
from multi_var_func_analysis.core.differentiability import DiffVerdict, Stage, analyze_differentiability
from multi_var_func_analysis.core.limits import X, Y
from multi_var_func_analysis.core.parsing import parse_expression, parse_symbols

x, y, z = parse_symbols("x, y, z")
t = parse_symbols("t")[0]


def P(text, variables=(x, y, z)):
    return parse_expression(text, variables)


# ------------------------------------------------------------ HW3 Q2: differentiability at the origin


@pytest.mark.parametrize(
    "text, value, verdict, stage",
    [
        ("(x^3+y^4)/(x^2+y^4)", 0, DiffVerdict.NOT_DIFFERENTIABLE, Stage.CONTINUITY),  # → 1 along x = 0
        ("(x^3-y^2)/sqrt(x^2+y^2)", 0, DiffVerdict.NOT_DIFFERENTIABLE, Stage.PARTIALS),  # f_y: ∓1
        ("x sin(y^2/x)", 0, DiffVerdict.LIKELY, Stage.REMAINDER),  # |ε| ≤ y²/r ≤ r, needs a hand bound
        ("xy/sqrt(x^2+y^2)", 0, DiffVerdict.NOT_DIFFERENTIABLE, Stage.DIRECTIONAL),  # D_u = 1/2 ≠ 0
        ("(x^2+y^2) sin(1/sqrt(x^2+y^2))", 0, DiffVerdict.DIFFERENTIABLE, Stage.REMAINDER),  # not C¹ though
        ("x^3y/(x^2+y^2)", 0, DiffVerdict.DIFFERENTIABLE, Stage.REMAINDER),
        ("x^2 + 3xy", None, DiffVerdict.DIFFERENTIABLE, Stage.SMOOTH),
        ("|x| + |y|", None, DiffVerdict.NOT_DIFFERENTIABLE, Stage.PARTIALS),  # |x|' = sign must not fool C¹
        ("sqrt(|xy|)", None, DiffVerdict.NOT_DIFFERENTIABLE, Stage.DIRECTIONAL),
    ],
)
def test_differentiability(text, value, verdict, stage):
    an = analyze_differentiability(parse_expression(text, (X, Y)), 0, 0, value)
    assert (an.verdict, an.stage) == (verdict, stage)


def test_partials_use_the_value_where_the_formula_is_undefined():
    an = analyze_differentiability(parse_expression("x sin(y^2/x)", (X, Y)), 0, 0, 0)
    assert an.gradient == (0, 0)  # f(0, k) = 0 by definition, so f_y(0,0) = 0


def test_value_override_breaks_continuity():
    an = analyze_differentiability(parse_expression("x^2 + y^2", (X, Y)), 0, 0, 1)
    assert (an.verdict, an.stage) == (DiffVerdict.NOT_DIFFERENTIABLE, Stage.CONTINUITY)


# ------------------------------------------------------------ HW3 Q3


def test_hw3_q3a_gradient_at_origin():
    d = directional_derivative(P("xe^y - ye^x", (x, y)), (x, y), (0, 0), (1, 0))
    assert d.gradient_at == [1, -1]  # positive along (1,-1), negative along (-1,1), zero along (1,1)


def test_hw3_q3b_directional_derivative():
    # ∇(xy²z³)(1,2,3) = (108, 108, 108), u = (2,3,6)/7  →  108·11/7
    d = directional_derivative(P("x y^2 z^3"), (x, y, z), (1, 2, 3), (2, 3, 6))
    assert d.norm == 7 and d.value == sp.Rational(1188, 7)


@pytest.mark.parametrize("point", [(1, 1, 1), (4, sp.Rational(1, 4), sp.Rational(1, 4))])
def test_hw3_q3c_intercepts_sum_to_a(point):
    # √x + √y + √z = √a with a = 9: the intercepts of every tangent plane sum to a.
    tp = tangent_plane(P("sqrt(x) + sqrt(y) + sqrt(z)"), (x, y, z), point)
    assert tp.level == 3
    assert sum(tp.intercepts) == 9


def test_tangent_plane_rejects_zero_gradient():
    with pytest.raises(ValueError):
        tangent_plane(P("x^2 + y^2 + z^2"), (x, y, z), (0, 0, 0))


# ------------------------------------------------------------ HW3 Q4


def test_hw3_q4a_chain_rule_matches_substitution():
    (res,) = chain_rule(P("ln(3x^2 - 2y + 4z^3)"), (x, y, z), [t, t ** sp.Rational(2, 3), 1 / sp.sqrt(t)], (t,))
    assert res.agree
    assert len(res.terms) == 3


def test_hw3_q4b_composition_jacobian():
    f = [P("x^2 sin(y)"), P("x/z"), P("z cos(y)")]
    g = [P("x^4 z^2"), P("x^2 ln(2y)"), P("xyz")]
    cj = composition_jacobian(g, f, (x, y, z), (1, sp.pi / 4, 2))
    assert cj.f_at == [sp.sqrt(2) / 2, sp.Rational(1, 2), sp.sqrt(2)]
    assert (cj.product - cj.direct).applyfunc(sp.simplify) == sp.zeros(3, 3)


def test_composition_needs_matching_dimensions():
    with pytest.raises(ValueError):
        composition_jacobian([x], [x, y], (x, y, z), (0, 0, 0))


# ------------------------------------------------------------ HW3 Q5


def test_hw3_q5a_order_xxyyx_is_zero():
    # ∂⁵f/∂x∂y²∂x²: after ∂²/∂x² and ∂²/∂y² only 72e^{-6y} is left, and ∂/∂x kills it.
    hp = higher_partial(P("x^2 e^(-6y) + cos(x^6 - 7x^3 + 2x + e)", (x, y)), [x, x, y, y, x])
    assert hp.result == 0
    assert hp.smart_order[0] in (x, y) and sorted(map(str, hp.smart_order)) == sorted(map(str, hp.order))


def test_hw3_q5b():
    # f_yyyxxxxy of y⁴ sin 2x + x²(y¹⁰ − cos² y): (y⁴)'''' · (sin 2x)'''' = 24 · 16 sin 2x
    hp = higher_partial(P("y^4 sin(2x) + x^2(y^10 - cos(y)^2)", (x, y)), [y, y, y, x, x, x, x, y])
    assert sp.simplify(hp.result - 384 * sp.sin(2 * x)) == 0


@pytest.mark.parametrize("text", ["x^3y^2 - 4y^6/x^3", "cos(x/y) - x^7y^4 + y^6"])
def test_hw3_q5c_mixed_partials_agree(text):
    f = P(text, (x, y))
    assert sp.simplify(sp.diff(f, x, y) - sp.diff(f, y, x)) == 0


# ------------------------------------------------------------ HW3 Q6


def test_hw3_q6a_taylor():
    # sin x cos(x+y) ≈ x;  e^{x+y} ≈ 1 + (x+y) + (x+y)²/2;  ln(1 − x + y²) ≈ −x + y² − x²/2
    tay = taylor(P("sin(x) cos(x + y) - e^(x+y) - ln(1 - x + y^2)", (x, y)), (x, y), (0, 0), 2)
    assert sp.expand(tay.polynomial - (-1 + x - y - x * y - sp.Rational(3, 2) * y**2)) == 0


def test_hw3_q6b_taylor():
    # f = 1, ∇f = 0, H = [[-1, -π/2], [-π/2, -π²/4]] at (π/2, 0)
    tay = taylor(P("sin(x e^y)", (x, y)), (x, y), (sp.pi / 2, 0), 2)
    h = x - sp.pi / 2
    expected = 1 - h**2 / 2 - sp.pi / 2 * h * y - sp.pi**2 / 8 * y**2
    assert sp.expand(tay.polynomial - expected) == 0
    assert tay.hessian_at == sp.Matrix([[-1, -sp.pi / 2], [-sp.pi / 2, -sp.pi**2 / 4]])
