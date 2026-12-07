"""Example subsets of R^2 with their topological properties, and point classification.

Every set knows its exact membership test and the pieces of its boundary, so
classifying a point needs no polygon approximations of the set itself:
a point is a boundary point iff its distance to the boundary is 0, and an open ball
B(p, eps) lies entirely in A (or in A^c) iff it does not reach the boundary.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry

VIEW = 4.0  # half-width of the drawing window
_FAR = 100.0  # "infinite" lines are drawn this long
_EPS = 1e-9


@dataclass(frozen=True)
class BoundaryPiece:
    geometry: BaseGeometry  # LineString / LinearRing / Point, used for drawing (and distance if no circle)
    included: bool  # does this part of the boundary belong to A?
    circle: tuple[float, float, float] | None = None  # (cx, cy, r): exact distance instead of the polygon

    def distance(self, x: float, y: float) -> float:
        if self.circle is not None:
            cx, cy, r = self.circle
            return abs(math.hypot(x - cx, y - cy) - r)
        return self.geometry.distance(Point(x, y))


@dataclass(frozen=True)
class PlaneSet:
    name: str
    latex: str
    contains: Callable[[float, float], bool]
    region: BaseGeometry | None  # 2D part to shade (clipped to the view)
    boundary: tuple[BoundaryPiece, ...]
    is_open: bool
    is_closed: bool
    is_bounded: bool
    # Exact answers, as LaTeX, for "find int A, ∂A, closure, A', isolated points".
    interior: str
    boundary_latex: str
    closure: str
    derived: str
    isolated_points: tuple[tuple[float, float], ...] = ()
    notes: str = ""
    extra_points: tuple[tuple[float, float], ...] = field(default=())  # endpoints to mark open/closed

    @property
    def is_compact(self) -> bool:  # Heine–Borel
        return self.is_closed and self.is_bounded

    def boundary_distance(self, x: float, y: float) -> float:
        return min(piece.distance(x, y) for piece in self.boundary)


class PointKind(Enum):
    INTERIOR = "interior"
    BOUNDARY = "boundary"
    EXTERIOR = "exterior"


class BallKind(Enum):
    INSIDE = "inside"  # B(p, eps) ⊆ A
    OUTSIDE = "outside"  # B(p, eps) ⊆ A^c
    MIXED = "mixed"  # meets both A and A^c


def classify_point(s: PlaneSet, x: float, y: float) -> PointKind:
    if s.boundary_distance(x, y) <= _EPS:
        return PointKind.BOUNDARY
    return PointKind.INTERIOR if s.contains(x, y) else PointKind.EXTERIOR


def classify_ball(s: PlaneSet, x: float, y: float, eps: float) -> BallKind:
    """The open ball misses ∂A iff dist(p, ∂A) >= eps; then it is connected and lies on one side."""
    if s.boundary_distance(x, y) >= eps - _EPS:
        return BallKind.INSIDE if s.contains(x, y) else BallKind.OUTSIDE
    return BallKind.MIXED


def is_isolated(s: PlaneSet, x: float, y: float) -> bool:
    return any(abs(x - px) < _EPS and abs(y - py) < _EPS for px, py in s.isolated_points)


def _circle(r: float, included: bool) -> BoundaryPiece:
    return BoundaryPiece(Point(0, 0).buffer(r, quad_segs=128).exterior, included, circle=(0.0, 0.0, r))


def _disk(r: float) -> BaseGeometry:
    return Point(0, 0).buffer(r, quad_segs=128)


def _r2(x: float, y: float) -> float:
    return x * x + y * y


SETS: tuple[PlaneSet, ...] = (
    PlaneSet(
        name="עיגול פתוח",
        latex=r"A = \{(x,y) : x^2 + y^2 < 4\}",
        contains=lambda x, y: _r2(x, y) < 4,
        region=_disk(2),
        boundary=(_circle(2, included=False),),
        is_open=True, is_closed=False, is_bounded=True,
        interior=r"\operatorname{int} A = A",
        boundary_latex=r"\partial A = \{x^2+y^2 = 4\}",
        closure=r"\overline{A} = \{x^2+y^2 \le 4\}",
        derived=r"A' = \overline{A}",
        notes="אף נקודת שפה לא שייכת ל-A, לכן A פתוחה. היא לא סגורה (השפה לא מוכלת בה) ולכן לא קומפקטית.",
    ),
    PlaneSet(
        name="עיגול סגור",
        latex=r"A = \{(x,y) : x^2 + y^2 \le 4\}",
        contains=lambda x, y: _r2(x, y) <= 4,
        region=_disk(2),
        boundary=(_circle(2, included=True),),
        is_open=False, is_closed=True, is_bounded=True,
        interior=r"\operatorname{int} A = \{x^2+y^2 < 4\}",
        boundary_latex=r"\partial A = \{x^2+y^2 = 4\}",
        closure=r"\overline{A} = A",
        derived=r"A' = A",
        notes="A מכילה את כל שפתה ולכן סגורה. היא גם חסומה, ולכן קומפקטית (היינה–בורל).",
    ),
    PlaneSet(
        name="טבעת חצי-פתוחה",
        latex=r"A = \{(x,y) : 1 \le x^2 + y^2 < 4\}",
        contains=lambda x, y: 1 <= _r2(x, y) < 4,
        region=_disk(2).difference(_disk(1)),
        boundary=(_circle(2, included=False), _circle(1, included=True)),
        is_open=False, is_closed=False, is_bounded=True,
        interior=r"\operatorname{int} A = \{1 < x^2+y^2 < 4\}",
        boundary_latex=r"\partial A = \{x^2+y^2 = 1\} \cup \{x^2+y^2 = 4\}",
        closure=r"\overline{A} = \{1 \le x^2+y^2 \le 4\}",
        derived=r"A' = \overline{A}",
        notes=(
            "A לא פתוחה: נקודות על המעגל הפנימי שייכות ל-A ואינן פנימיות. "
            "A גם לא סגורה: נקודות על המעגל החיצוני הן נקודות שפה שלא שייכות ל-A. לכן אינה קומפקטית."
        ),
    ),
    PlaneSet(
        name="חצי מישור (לא חסום)",
        latex=r"A = \{(x,y) : x > 0\}",
        contains=lambda x, y: x > 0,
        region=box(0, -_FAR, _FAR, _FAR),
        boundary=(BoundaryPiece(LineString([(0, -_FAR), (0, _FAR)]), included=False),),
        is_open=True, is_closed=False, is_bounded=False,
        interior=r"\operatorname{int} A = A",
        boundary_latex=r"\partial A = \{x = 0\}",
        closure=r"\overline{A} = \{x \ge 0\}",
        derived=r"A' = \overline{A}",
        notes="A פתוחה ולא חסומה, ולכן לא קומפקטית (למשל הסדרה (n, 0) לא מכילה תת-סדרה מתכנסת).",
    ),
    PlaneSet(
        name="ריבוע סגור עם חור פתוח",
        latex=r"A = [-2,2]^2 \setminus \{x^2+y^2 < 0.64\}",
        contains=lambda x, y: max(abs(x), abs(y)) <= 2 and _r2(x, y) >= 0.64,
        region=box(-2, -2, 2, 2).difference(_disk(0.8)),
        boundary=(
            BoundaryPiece(box(-2, -2, 2, 2).exterior, included=True),
            _circle(0.8, included=True),
        ),
        is_open=False, is_closed=True, is_bounded=True,
        interior=r"\operatorname{int} A = (-2,2)^2 \setminus \{x^2+y^2 \le 0.64\}",
        boundary_latex=r"\partial A = \partial [-2,2]^2 \cup \{x^2+y^2 = 0.64\}",
        closure=r"\overline{A} = A",
        derived=r"A' = A",
        notes="הוצאנו חור פתוח, ולכן מעגל החור נשאר ב-A. A מכילה את כל שפתה, חסומה, ולכן קומפקטית.",
    ),
    PlaneSet(
        name="עיגול מנוקב",
        latex=r"A = \{(x,y) : 0 < x^2 + y^2 < 4\}",
        contains=lambda x, y: 0 < _r2(x, y) < 4,
        region=_disk(2),
        boundary=(_circle(2, included=False), BoundaryPiece(Point(0, 0), included=False)),
        is_open=True, is_closed=False, is_bounded=True,
        interior=r"\operatorname{int} A = A",
        boundary_latex=r"\partial A = \{x^2+y^2 = 4\} \cup \{(0,0)\}",
        closure=r"\overline{A} = \{x^2+y^2 \le 4\}",
        derived=r"A' = \overline{A}",
        notes=(
            "הראשית היא נקודת שפה שלא שייכת ל-A: כל כדור סביבה פוגע ב-A וגם ב-(0,0) שב-A^c. "
            "היא נקודת הצטברות של A (אך לא נקודה מבודדת, כי אינה ב-A)."
        ),
    ),
    PlaneSet(
        name="עיגול ∪ קטע ∪ נקודה",
        latex=r"A = \{x^2+y^2<1\} \cup \{(t,0) : 1<t<2\} \cup \{(0,2)\}",
        contains=lambda x, y: (
            _r2(x, y) < 1
            or (abs(y) < _EPS and 1 < x < 2)
            or (abs(x) < _EPS and abs(y - 2) < _EPS)
        ),
        region=_disk(1),
        boundary=(
            _circle(1, included=False),
            BoundaryPiece(LineString([(1, 0), (2, 0)]), included=True),
            BoundaryPiece(Point(0, 2), included=True),
        ),
        is_open=False, is_closed=False, is_bounded=True,
        interior=r"\operatorname{int} A = \{x^2+y^2<1\}",
        boundary_latex=r"\partial A = \{x^2+y^2=1\} \cup [1,2]\times\{0\} \cup \{(0,2)\}",
        closure=r"\overline{A} = \{x^2+y^2\le 1\} \cup [1,2]\times\{0\} \cup \{(0,2)\}",
        derived=r"A' = \{x^2+y^2\le 1\} \cup [1,2]\times\{0\}",
        isolated_points=((0.0, 2.0),),
        extra_points=((1.0, 0.0), (2.0, 0.0)),
        notes=(
            "הקטע שייך ל-A אבל אין לו נקודות פנימיות (לכל כדור יש נקודות מעליו ומתחתיו). "
            "(0,2) היא נקודה מבודדת: היא ב-A, ויש כדור סביבה שלא מכיל אף נקודה אחרת של A. "
            "A לא פתוחה (הקטע) ולא סגורה (המעגל), לכן לא קומפקטית."
        ),
    ),
)
