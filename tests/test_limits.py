import time

import pytest
import sympy as sp

from multi_var_func_analysis.core.limits import Verdict, X, Y, analyze_limit
from multi_var_func_analysis.core.parsing import parse_expression
from multi_var_func_analysis.core.worker import ComputationTimeout, TimeLimitedWorker


def analyze(text: str, a=0, b=0):
    return analyze_limit(parse_expression(text, (X, Y)), a, b)


def witness_values(an):
    return {
        (res.path.text, (res.plus if d == "+" else res.minus)) for res, d in an.witnesses
    }


# ------------------------------------------------------------ HW2


def test_hw2_q1a_arctan_tends_to_pi_over_2():
    an = analyze("arctan((x^2+1)/(x^2+(y-1)^2))", 0, 1)
    assert an.limit == sp.pi / 2
    assert an.verdict is Verdict.LIKELY  # not separable in polar form; numerics confirm


def test_hw2_q1b_lines_agree_but_parabola_differs():
    an = analyze("x^2y/(x^4+y^2)")
    assert an.verdict is Verdict.DOES_NOT_EXIST
    lines = next(r for r in an.families if r.path.parameter is not None and r.path.text == "y = m*x")
    assert lines.plus == 0  # every line gives 0 ...
    assert witness_values(an) == {("y = 0", 0), ("y = x^2", sp.Rational(1, 2))}  # ... the parabola gives 1/2


def test_hw2_q1c_iterated_limits_differ():
    an = analyze("(x-y)/(x+y)")
    assert (an.iterated_xy, an.iterated_yx) == (1, -1)
    assert an.verdict is Verdict.DOES_NOT_EXIST


def test_hw2_q2a_sin_over_argument():
    an = analyze("x sin(x^4+y^4)/(x^4+y^4)")
    assert an.limit == 0 and an.verdict is Verdict.LIKELY


def test_hw2_q2b_polar_proof():
    an = analyze("(x^3 - xy^2)/(x^2+y^2)")
    assert an.verdict is Verdict.PROVEN and an.limit == 0
    assert an.polar.bound == 1 and an.polar.rigorous


def test_hw2_q2c_axes_differ():
    an = analyze("y^2/(x^4+y^2)")
    assert an.verdict is Verdict.DOES_NOT_EXIST
    assert witness_values(an) == {("y = 0", 0), ("x = 0", 1)}


def test_hw2_q2d_diagonal_differs():
    an = analyze("x^2y^2/(x^2y^2 + (x-y)^2)")
    assert an.verdict is Verdict.DOES_NOT_EXIST
    assert ("y = x", 1) in witness_values(an)


# ------------------------------------------------------------ other behaviour


def test_continuous_by_substitution():
    an = analyze("x^2 + y^2", 1, 2)
    assert an.verdict is Verdict.CONTINUOUS and an.limit == 5


def test_numerics_find_a_curve_no_family_covers():
    # Lines and the parabola families all give 0; the maximum sits on x = y^2.
    an = analyze("x^4y^4/(x^2+y^4)^3")
    assert an.verdict is Verdict.DOES_NOT_EXIST
    assert ("x = y^2", sp.Rational(1, 8)) in witness_values(an)


def test_paths_outside_the_domain_are_ignored():
    an = analyze("x sin(1/y)")
    skipped = [r.path.text for r in an.families if not r.in_domain]
    assert skipped == ["y = 0"]
    assert an.limit == 0 and an.verdict is Verdict.LIKELY
    assert an.iterated_xy is sp.nan  # lim_{y→0} x sin(1/y) does not exist


def test_infinite_limit():
    an = analyze("1/(x^2+y^2)")
    assert an.limit == sp.oo and an.verdict is Verdict.LIKELY


def test_equal_iterated_limits_do_not_imply_existence():
    an = analyze("xy/(x^2+y^2)")
    assert an.iterated_xy == an.iterated_yx == 0
    assert an.verdict is Verdict.DOES_NOT_EXIST


# ------------------------------------------------------------ worker


def test_worker_runs_and_times_out():
    w = TimeLimitedWorker(processes=1)
    an = w.run(analyze_limit, parse_expression("y^2/(x^4+y^2)", (X, Y)), 0, 0, timeout=60)
    assert an.verdict is Verdict.DOES_NOT_EXIST
    start = time.monotonic()
    with pytest.raises(ComputationTimeout):
        w.run(time.sleep, 30, timeout=1)
    assert time.monotonic() - start < 10
    assert w.run(abs, -3, timeout=60) == 3  # a fresh pool after the timeout
