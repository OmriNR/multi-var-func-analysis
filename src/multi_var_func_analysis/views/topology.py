import numpy as np
import plotly.graph_objects as go
import sympy as sp
import streamlit as st
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry

from multi_var_func_analysis.core.norms import NormReport, analyze_norm, guess_closed_form
from multi_var_func_analysis.core.parsing import parse_expression, symbols
from multi_var_func_analysis.core.plotting import equal_axes_2d, evaluate, make_grid
from multi_var_func_analysis.core.topology import (
    SETS,
    VIEW,
    BallKind,
    PlaneSet,
    PointKind,
    classify_ball,
    classify_point,
    is_isolated,
)
from multi_var_func_analysis.core.ui import math_input, parse_or_stop

SET_FILL = "rgba(100, 149, 237, 0.30)"
BOUNDARY_COLOR = "#1f3b8c"

st.title("טופולוגיה ב-ℝ² ונורמות")
tab_sets, tab_norms = st.tabs(["פנים, חוץ ושפה", "נורמות וכדורי יחידה"])


# ---------------------------------------------------------------- sets

def geometry_path(geom: BaseGeometry) -> str:
    """SVG path of a (multi)polygon; holes are cut out by the even-odd fill rule."""
    polygons = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    parts = []
    for poly in polygons:
        for ring in (poly.exterior, *poly.interiors):
            xs, ys = ring.xy
            parts.append("M " + " L ".join(f"{a:.4f},{b:.4f}" for a, b in zip(xs, ys)) + " Z")
    return " ".join(parts)


def draw_set(s: PlaneSet) -> go.Figure:
    fig = go.Figure()
    if s.region is not None:
        clipped = s.region.intersection(box(-VIEW - 1, -VIEW - 1, VIEW + 1, VIEW + 1))
        fig.add_shape(
            type="path", path=geometry_path(clipped), fillcolor=SET_FILL, fillrule="evenodd",
            line_width=0, layer="below", showlegend=True, name="A",
        )
    legend_shown = set()
    for piece in s.boundary:
        label = "שפה ששייכת ל-A (קו מלא)" if piece.included else "שפה שלא שייכת ל-A (מקווקו / עיגול ריק)"
        show = label not in legend_shown
        legend_shown.add(label)
        g = piece.geometry
        if g.geom_type == "Point":
            fig.add_trace(go.Scatter(
                x=[g.x], y=[g.y], mode="markers", name=label, legendgroup=label, showlegend=show,
                marker=dict(size=11, color=BOUNDARY_COLOR if piece.included else "white",
                            line=dict(color=BOUNDARY_COLOR, width=2)),
            ))
        else:
            xs, ys = g.xy
            fig.add_trace(go.Scatter(
                x=list(xs), y=list(ys), mode="lines", name=label, legendgroup=label, showlegend=show,
                line=dict(color=BOUNDARY_COLOR, width=2.5, dash="solid" if piece.included else "dash"),
            ))
    for px, py in s.extra_points:
        inside = s.contains(px, py)
        fig.add_trace(go.Scatter(
            x=[px], y=[py], mode="markers", showlegend=False, hoverinfo="skip",
            marker=dict(size=10, color=BOUNDARY_COLOR if inside else "white", line=dict(color=BOUNDARY_COLOR, width=2)),
        ))
    return fig


POINT_TEXT = {
    PointKind.INTERIOR: r":green[**נקודה פנימית**] — $p \in \operatorname{int} A$",
    PointKind.EXTERIOR: r":blue[**נקודה חיצונית**] — $p \in \operatorname{ext} A$",
    PointKind.BOUNDARY: r":orange[**נקודת שפה**] — $p \in \partial A$",
}

with tab_sets:
    col_ctrl, col_plot = st.columns([1, 1.6])
    with col_ctrl:
        idx = st.selectbox("בחרו קבוצה A ⊂ ℝ²", range(len(SETS)), format_func=lambda i: SETS[i].name)
        s = SETS[idx]
        st.latex(s.latex)
        x0 = st.slider("x₀", -3.5, 3.5, 1.5, 0.05)
        y0 = st.slider("y₀", -3.5, 3.5, 0.0, 0.05)
        eps = st.slider("ε (רדיוס הכדור)", 0.05, 1.5, 0.4, 0.05)

        kind = classify_point(s, x0, y0)
        ball = classify_ball(s, x0, y0, eps)
        dist = s.boundary_distance(x0, y0)

        st.markdown(f"**הנקודה $p=({x0:g}, {y0:g})$:** " + POINT_TEXT[kind])
        if kind is PointKind.BOUNDARY:
            belongs = "שייכת ל-A" if s.contains(x0, y0) else "לא שייכת ל-A"
            st.markdown(f"הנקודה {belongs}.")
            if is_isolated(s, x0, y0):
                st.markdown("זו **נקודה מבודדת**: יש כדור סביבה שלא מכיל אף נקודה אחרת של A.")

        if ball is BallKind.INSIDE:
            st.success(r"הכדור $B_\varepsilon(p)$ מוכל כולו ב-$A$, ולכן $p$ נקודה פנימית.")
        elif ball is BallKind.OUTSIDE:
            st.info(r"הכדור $B_\varepsilon(p)$ מוכל כולו ב-$A^c$, ולכן $p$ נקודה חיצונית.")
        else:
            st.warning(r"הכדור $B_\varepsilon(p)$ פוגע גם ב-$A$ וגם ב-$A^c$.")
        if kind is PointKind.BOUNDARY:
            st.caption("עבור נקודת שפה זה קורה לכל ε > 0: נסו להקטין את ε.")
        else:
            st.caption(f"המרחק מ-p לשפה הוא d ≈ {dist:.3f}, ולכן כל ε ≤ d מתאים להוכחה.")

    with col_plot:
        fig = draw_set(s)
        ball_geom = Point(x0, y0).buffer(eps, quad_segs=64)
        bx, by = ball_geom.exterior.xy
        ball_color = {BallKind.INSIDE: "green", BallKind.OUTSIDE: "royalblue", BallKind.MIXED: "crimson"}[ball]
        fig.add_trace(go.Scatter(
            x=list(bx), y=list(by), fill="toself", opacity=0.6, mode="lines",
            line=dict(color=ball_color, width=2, dash="dot"), name=f"B_ε(p), ε = {eps:g}",
        ))
        fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers", marker=dict(size=9, color="black"), name="p"))
        st.plotly_chart(equal_axes_2d(fig, 3.5), width="stretch")

    st.divider()
    st.subheader("תכונות הקבוצה")
    c1, c2, c3, c4 = st.columns(4)
    yes_no = {True: "כן", False: "לא"}
    c1.metric("פתוחה?", yes_no[s.is_open])
    c2.metric("סגורה?", yes_no[s.is_closed])
    c3.metric("חסומה?", yes_no[s.is_bounded])
    c4.metric("קומפקטית?", yes_no[s.is_compact])
    st.markdown(s.notes)
    with st.expander("פנים, שפה, סגור ונקודות הצטברות"):
        for item in (s.interior, s.boundary_latex, s.closure, s.derived):
            st.latex(item)
        if s.isolated_points:
            pts = ", ".join(f"({a:g},{b:g})" for a, b in s.isolated_points)
            st.markdown(f"נקודות מבודדות: ${pts}$")
        else:
            st.markdown("אין נקודות מבודדות.")


# ---------------------------------------------------------------- norms

NORM_PRESETS = {
    "‖·‖₁": "|x| + |y|",
    "‖·‖₂ (אוקלידית)": "sqrt(x^2 + y^2)",
    "‖·‖∞": "max(|x|, |y|)",
    "N(x,y) = |x| + 3|y|": "|x| + 3|y|",
    "‖·‖ₚ, p = 4": "(x^4 + y^4)^(1/4)",
    "לא נורמה: √|x| + √|y|": "sqrt(|x|) + sqrt(|y|)",
}

nx, ny = symbols("x y")


@st.cache_data
def norm_report(text: str) -> NormReport:
    expr = parse_expression(text, (nx, ny))
    return analyze_norm(lambda X, Y: evaluate(expr, (nx, ny), X, Y))


def latex_number(v: float) -> str:
    exact = guess_closed_form(v)
    return rf"{sp.latex(exact)} \approx {v:.4f}" if exact is not None else rf"\approx {v:.4f}"


with tab_norms:
    col_ctrl, col_plot = st.columns([1, 1.6])
    with col_ctrl:
        preset = st.selectbox("דוגמה", list(NORM_PRESETS))
        text = math_input("N(x, y) =", NORM_PRESETS[preset], key=f"norm_{preset}")
        expr = parse_or_stop(text, (nx, ny))
        report = norm_report(text)

        st.markdown("**בדיקת אקסיומות (מספרית, על אלפי וקטורים אקראיים — לא הוכחה):**")
        checks = [
            (report.positive, r"חיוביות: $N(v) > 0$ לכל $v \ne 0$"),
            (report.homogeneous, r"הומוגניות: $N(\lambda v) = |\lambda| N(v)$"),
            (report.triangle, r"אי-שוויון המשולש: $N(u+v) \le N(u) + N(v)$"),
        ]
        for ok, label in checks:
            st.markdown(("✅ " if ok else "❌ ") + label)
        st.markdown(
            ("✅ " if report.parallelogram else "➖ ")
            + r"חוק המקבילית: $N(u+v)^2 + N(u-v)^2 = 2N(u)^2 + 2N(v)^2$"
        )
        st.caption("חוק המקבילית מתקיים בדיוק כשהנורמה מושרית ממכפלה פנימית.")

        if report.looks_like_norm:
            st.markdown(r"**הקבועים הטובים ביותר** ב-$c\|v\| \le N(v) \le C\|v\|$:")
            st.latex(r"c = \min_{\|u\|=1} N(u) = " + latex_number(report.c.value))
            st.latex(r"C = \max_{\|u\|=1} N(u) = " + latex_number(report.C.value))
            ux, uy = report.C.point
            st.caption(
                f"C מתקבל בכיוון ({ux:.3f}, {uy:.3f}), ו-c בכיוון "
                f"({report.c.point[0]:.3f}, {report.c.point[1]:.3f}). "
                "הצורה המדויקת היא ניחוש מהמספר — יש לאמת אותה בהוכחה."
            )
        else:
            st.warning("לפי הבדיקה N אינה נורמה, ולכן אין משמעות לקבועים c, C.")

    with col_plot:
        c_val = report.c.value if report.looks_like_norm else 1.0
        half = min(max(1.3 / c_val, 1.5), 8.0) if c_val > 1e-9 else 2.0
        xs, ys, X, Y = make_grid(half, 400)
        Z = evaluate(expr, (nx, ny), X, Y)
        fig = go.Figure()
        fig.add_trace(go.Heatmap(
            x=xs, y=ys, z=np.where(Z <= 1, 1.0, np.nan), showscale=False, hoverinfo="skip",
            colorscale=[[0, SET_FILL], [1, SET_FILL]], name="N ≤ 1",
        ))
        fig.add_trace(go.Contour(
            x=xs, y=ys, z=Z, showscale=False, contours=dict(start=1, end=1, size=1, coloring="none"),
            line=dict(color=BOUNDARY_COLOR, width=3), name="N(v) = 1", showlegend=True,
        ))
        t = np.linspace(0, 2 * np.pi, 400)
        if report.looks_like_norm:
            for r, label, dash in (
                (1 / report.C.value, "‖v‖ = 1/C (בפנים)", "dash"),
                (1 / report.c.value, "‖v‖ = 1/c (בחוץ)", "dot"),
            ):
                fig.add_trace(go.Scatter(x=r * np.cos(t), y=r * np.sin(t), mode="lines",
                                         line=dict(color="crimson", dash=dash), name=label))
            touch = []
            for ext in (report.C, report.c):
                for sign in (1, -1):
                    touch.append((sign * ext.point[0] / ext.value, sign * ext.point[1] / ext.value))
            fig.add_trace(go.Scatter(
                x=[p[0] for p in touch], y=[p[1] for p in touch], mode="markers",
                marker=dict(size=9, color="black"), name="נקודות השקה (שם מתקבל השוויון)",
            ))
        st.plotly_chart(equal_axes_2d(fig, half), width="stretch")
        st.caption("כדור היחידה {N ≤ 1} כלוא בין שני עיגולים אוקלידיים: B(0, 1/C) ⊆ {N ≤ 1} ⊆ B(0, 1/c).")
