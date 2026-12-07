import numpy as np
import pytest
import sympy as sp

from multi_var_func_analysis.core.parsing import ParseError, bars_to_abs, parse_expression, symbols
from multi_var_func_analysis.core.plotting import evaluate, evaluate_point

x, y = symbols("x y")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("xe^y - ye^x", x * sp.exp(y) - y * sp.exp(x)),
        ("x^2y/(x^4+y^2)", x**2 * y / (x**4 + y**2)),
        ("x²y", x**2 * y),
        ("|x| + 3|y|", sp.Abs(x) + 3 * sp.Abs(y)),
        ("max(|x|, |y|)", sp.Max(sp.Abs(x), sp.Abs(y))),
        ("ln(3x^2)", sp.log(3 * x**2)),
        ("arctan(x)", sp.atan(x)),
        ("2x y", 2 * x * y),
        ("sqrt(x^2)", sp.Abs(x)),  # real symbols
    ],
)
def test_parse(text, expected):
    assert sp.simplify(parse_expression(text, (x, y)) - expected) == 0


def test_bars():
    assert bars_to_abs("|x|+3|y|") == "Abs(x)+3Abs(y)"
    assert bars_to_abs("||x|-|y||") == "Abs(Abs(x)-Abs(y))"
    with pytest.raises(ParseError):
        bars_to_abs("|x")


@pytest.mark.parametrize("text", ["", "x +", "x + z", "x < 1"])
def test_parse_errors(text):
    with pytest.raises(ParseError):
        parse_expression(text, (x, y))


def test_evaluate_handles_constants_and_domain():
    X = np.array([[-1.0, 4.0]])
    assert evaluate(sp.Integer(3), (x, y), X, X).tolist() == [[3.0, 3.0]]
    out = evaluate(sp.sqrt(x), (x, y), X, X)
    assert np.isnan(out[0, 0]) and out[0, 1] == 2.0
    assert np.isnan(evaluate_point(1 / x, (x, y), (0.0, 0.0)))
