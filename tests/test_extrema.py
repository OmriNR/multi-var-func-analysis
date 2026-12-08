import pytest
import sympy as sp

from multi_var_func_analysis.core.calculus import taylor
from multi_var_func_analysis.core.extrema import Definiteness, Kind, classify_form, critical_points, form_matrix, lagrange
from multi_var_func_analysis.core.implicit import implicit_analysis, inverse_analysis, solvable_for_each
from multi_var_func_analysis.core.parsing import parse_equation, parse_expression, parse_symbols

x, y, z, u, v = parse_symbols("x, y, z, u, v")
a, b = parse_symbols("a, b", positive=True)
ALL = (x, y, z, u, v)


def P(text, variables=ALL, params=()):
    return parse_equation(text, variables, params)


def kinds(an):
    return {cp.point: cp.kind for cp in an.points}


# ------------------------------------------------------------ quadratic forms (Sylvester)


@pytest.mark.parametrize(
    "phi, expected",
    [
        ("2x^2 + 2xy + 2y^2", Definiteness.POSITIVE),
        ("-x^2 + 2xy - 3y^2", Definiteness.NEGATIVE),  # D1 = -1 < 0, D2 = 2 > 0
        ("x^2 - y^2", Definiteness.INDEFINITE),
        ("(x + y)^2", Definiteness.POS_SEMI),
        ("x^2 + 4xy + y^2 + z^2", Definiteness.INDEFINITE),
    ],
)
def test_classify_form(phi, expected):
    vs = (x, y, z) if "z" in phi else (x, y)
    assert classify_form(form_matrix(P(phi), vs)).definiteness is expected


# ------------------------------------------------------------ HW4 Q1


def test_hw4_q1a():
    assert kinds(critical_points(P("(x-1)^2 - 2y^2"), (x, y))) == {(1, 0): Kind.SADDLE}


def test_hw4_q1b_degenerate_origin_is_a_saddle():
    # f_x = 4x³ − 4x + 4y, f_y = 4y³ + 4x − 4y  ⇒  y = −x, x(x² − 2) = 0.
    an = critical_points(P("x^4 + y^4 - 2x^2 + 4xy - 2y^2"), (x, y))
    r2 = sp.sqrt(2)
    assert kinds(an) == {(0, 0): Kind.SADDLE, (-r2, r2): Kind.MIN, (r2, -r2): Kind.MIN}
    origin = next(cp for cp in an.points if cp.point == (0, 0))
    assert origin.hessian.det() == 0  # Δ = 0: the Hessian test says nothing
    leads = {w.leading for w in origin.lines}
    assert 2 * sp.Symbol("t", real=True) ** 4 in leads  # along y = x: f = 2t⁴ > 0 ...
    assert -2 * sp.Symbol("t", real=True) ** 2 in leads  # ... along y = 0: f ≈ −2t² < 0


def test_hw4_q1c_with_parameters():
    an = critical_points(P("xy sqrt(1 - x^2/a^2 - y^2/b^2)", params=(a, b)), (x, y))
    s = sp.sqrt(3) / 3
    assert kinds(an) == {
        (0, 0): Kind.SADDLE,
        (a * s, b * s): Kind.MAX, (-a * s, -b * s): Kind.MAX,
        (a * s, -b * s): Kind.MIN, (-a * s, b * s): Kind.MIN,
    }


def test_notes_examples():
    an = critical_points(P("2x^4 + y^4 - x^2 - 2y^2"), (x, y))
    k = kinds(an)
    assert k[(0, 0)] is Kind.MAX and k[(sp.Rational(1, 2), 1)] is Kind.MIN and k[(0, 1)] is Kind.SADDLE
    k3 = kinds(critical_points(P("x^3 + y^2 + z^2 + 12xy + 2z"), (x, y, z)))
    assert k3 == {(0, 0, -1): Kind.SADDLE, (24, -144, -1): Kind.MIN}


def test_degenerate_cases():
    assert kinds(critical_points(P("x^4 + y^4"), (x, y))) == {(0, 0): Kind.LIKELY_MIN}
    # positive along every line, yet negative between the parabolas y = x² and y = 2x²
    assert kinds(critical_points(P("(y - x^2)(y - 2x^2)"), (x, y))) == {(0, 0): Kind.LIKELY_SADDLE}
    assert critical_points(P("(x + y)^2"), (x, y)).families == [{x: -y}]


# ------------------------------------------------------------ Lagrange


def test_notes_lagrange_two_constraints():
    an = lagrange(P("xy + yz"), [P("x^2 + y^2 = 2"), P("y + z = 2")], (x, y, z))
    c = next(c for c in an.candidates if c.point == (1, 1, 1))
    assert c.multipliers == (sp.Rational(-1, 2), -1)  # L = f + λ₁g₁ + λ₂g₂, as in the notes
    assert c.kind is Kind.MAX and c.value == 2
    B = c.tangent_basis  # T is spanned by a multiple of (1, −1, 1)
    assert B.shape == (3, 1) and B[0] == -B[1] == B[2]
    # Φ(s·(1,−1,1)) = −6s² in the notes; rescale for the basis vector's length.
    assert sp.simplify(c.restricted.matrix[0, 0] * 3 / (B.T * B)[0, 0]) == -6
    assert c.restricted.definiteness is Definiteness.NEGATIVE


def test_lagrange_circle():
    an = lagrange(P("x^2 + 2y^2"), [P("x^2 + y^2 = 1")], (x, y))
    found = {c.point: (c.value, c.kind) for c in an.candidates}
    assert found[(1, 0)] == (1, Kind.MIN) and found[(0, 1)] == (2, Kind.MAX)
    assert an.singular_points == []


def test_lagrange_reports_singular_points_of_the_constraint():
    an = lagrange(P("x"), [P("y^2 - x^3")], (x, y))  # cusp at the origin, where the minimum is
    assert (0, 0) in an.singular_points


# ------------------------------------------------------------ HW4 Q2–Q5, Q7: implicit and inverse


def test_hw4_q2a_everywhere():
    an = implicit_analysis([P("sin(x) + sinh(y) + 1")], (x, y), (y,), None)
    assert an.det_symbolic == sp.cosh(y) and an.det_nonzero_everywhere


def test_hw4_q2b():
    an = implicit_analysis([P("y^2 + xy + z^2 - e^z = 4")], (x, y, z), (z,), (0, sp.E, 2))
    assert an.applies and an.residuals == [0]
    assert sp.simplify(an.first[(z, x)] - sp.E / (sp.E**2 - 4)) == 0
    assert sp.simplify(an.first[(z, y)] - 2 * sp.E / (sp.E**2 - 4)) == 0


def test_hw4_q2c():
    an = implicit_analysis([P("xz + y ln(z) + x^2")], (x, y, z), (z,), (-2, 0, 2))
    assert an.first[(z, x)] == -1 and an.first[(z, y)] == sp.log(2) / 2


def test_hw4_q3_system_second_derivative():
    an = implicit_analysis([P("x + y + z = 2"), P("x^2 + y^2 = z^2/2")], (x, y, z), (x, y), (1, -1, 2))
    assert an.determinant == -4
    assert an.first[(x, z)] == 0 and an.first[(y, z)] == -1
    assert an.second[(x, z, z)] == sp.Rational(-1, 4)


def test_hw4_q4_system():
    pi6 = sp.pi / 6
    an = implicit_analysis([P("u + v = x + y"), P("y sin(u) = x sin(v)")], (x, y, u, v), (u, v), (pi6,) * 4)
    assert an.applies
    assert sp.simplify(an.first[(u, x)] - (sp.Rational(1, 2) + sp.sqrt(3) / sp.pi)) == 0


def test_hw4_q5a_locally_invertible_everywhere():
    inv = inverse_analysis([P("e^x cos(y)"), P("e^x sin(y)")], (x, y))
    assert inv.det == sp.exp(2 * x) and inv.det_nonzero_everywhere


def test_hw4_q5b_inverse_is_itself():
    inv = inverse_analysis([P("x/(x^2+y^2)"), P("y/(x^2+y^2)")], (x, y), (1, 1), (u, v))
    assert inv.explicit == [(u / (u**2 + v**2), v / (u**2 + v**2))]


def test_hw4_q5c_theta_derivatives():
    th, r = parse_symbols("theta, r")
    inv = inverse_analysis([r * sp.cos(th), r * sp.sin(th)], (th, r), (sp.pi / 4, 1), (x, y))
    assert len(inv.explicit) == 1  # the r < 0 branch is dropped by the round trip through p
    assert inv.inverse_jacobian_new[0, :] == sp.Matrix([[-y / (x**2 + y**2), x / (x**2 + y**2)]])


def test_hw4_q6_derivatives_from_taylor_coefficients():
    # 1/(1−xz) ≈ 1 + xz, e^u ≈ 1 + u + u²/2 with u = x + 2y + 3z:
    # coefficient of xz is 3 + 1 = 4 = f_xz; of y² is 2 = f_yy / 2.
    tay = taylor(parse_expression("e^(x+2y+3z)/(1 - xz)", (x, y, z)), (x, y, z), (0, 0, 0), 2)
    assert tay.derivatives[(1, 0, 1)] == 4 and tay.derivatives[(0, 2, 0)] == 4


def test_hw4_q7_which_variable():
    rows = solvable_for_each(P("x^2 + y^5 + cos(z) - 1 - sqrt(1 - z^4)"), (x, y, z), (-1, 0, 0))
    assert [ok for *_, ok in rows] == [True, False, False]
