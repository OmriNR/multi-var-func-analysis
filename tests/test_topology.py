import math

import numpy as np
import pytest

from multi_var_func_analysis.core.norms import analyze_norm, guess_closed_form
from multi_var_func_analysis.core.topology import (
    SETS,
    BallKind,
    PointKind,
    classify_ball,
    classify_point,
    is_isolated,
)

BY_NAME = {s.name: s for s in SETS}


def test_all_sets_listed_separately():
    # Guards against the old missing-comma bug that glued two options together.
    assert len(SETS) == len(BY_NAME) == 7


@pytest.mark.parametrize("s", SETS, ids=lambda s: s.name)
def test_compact_iff_closed_and_bounded(s):
    assert s.is_compact == (s.is_closed and s.is_bounded)


def test_open_disk():
    s = BY_NAME["עיגול פתוח"]
    assert classify_point(s, 0, 0) is PointKind.INTERIOR
    assert classify_point(s, 2, 0) is PointKind.BOUNDARY and not s.contains(2, 0)
    assert classify_point(s, 3, 0) is PointKind.EXTERIOR
    assert classify_ball(s, 1, 0, 1.0) is BallKind.INSIDE  # dist to boundary is exactly 1
    assert classify_ball(s, 1, 0, 1.01) is BallKind.MIXED


def test_half_ring_is_neither_open_nor_closed():
    s = BY_NAME["טבעת חצי-פתוחה"]
    assert not s.is_open and not s.is_closed
    assert s.contains(1, 0) and classify_point(s, 1, 0) is PointKind.BOUNDARY
    assert not s.contains(2, 0)
    assert classify_point(s, 0, 0) is PointKind.EXTERIOR


def test_half_plane_has_only_the_axis_as_boundary():
    s = BY_NAME["חצי מישור (לא חסום)"]
    assert classify_point(s, 3.5, 3.5) is PointKind.INTERIOR
    assert classify_point(s, 0, 1) is PointKind.BOUNDARY


def test_punctured_disk_origin():
    s = BY_NAME["עיגול מנוקב"]
    assert classify_point(s, 0, 0) is PointKind.BOUNDARY and not s.contains(0, 0)
    assert classify_ball(s, 0.5, 0, 0.6) is BallKind.MIXED


def test_disk_segment_point():  # HW1 Q4a
    s = BY_NAME["עיגול ∪ קטע ∪ נקודה"]
    assert classify_point(s, 0.5, 0) is PointKind.INTERIOR
    assert classify_point(s, 1.5, 0) is PointKind.BOUNDARY and s.contains(1.5, 0)
    assert not s.contains(1, 0) and not s.contains(2, 0)
    assert is_isolated(s, 0, 2) and s.contains(0, 2)
    assert classify_ball(s, 1.5, 0.5, 0.4) is BallKind.OUTSIDE


def weighted(X, Y):  # HW1 Q1: N(x, y) = |x| + 3|y|
    return np.abs(X) + 3 * np.abs(Y)


def test_weighted_norm_constants():
    r = analyze_norm(weighted)
    assert r.looks_like_norm and not r.parallelogram
    assert r.c.value == pytest.approx(1.0, abs=1e-9)
    assert r.C.value == pytest.approx(math.sqrt(10), abs=1e-9)
    assert str(guess_closed_form(r.C.value)) == "sqrt(10)"
    ux, uy = r.C.point
    assert abs(uy / ux) == pytest.approx(3, rel=1e-6)  # attained along (1, 3)


def test_euclidean_satisfies_parallelogram():
    r = analyze_norm(lambda X, Y: np.hypot(X, Y))
    assert r.parallelogram and r.c.value == pytest.approx(1) and r.C.value == pytest.approx(1)


def test_not_a_norm():
    r = analyze_norm(lambda X, Y: np.sqrt(np.abs(X)) + np.sqrt(np.abs(Y)))
    assert not r.homogeneous and not r.looks_like_norm
