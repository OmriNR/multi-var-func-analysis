import numpy as np
import plotly.graph_objects as go
import sympy as sp
import streamlit as st

from multi_var_func_analysis.core.parsing import parse_expression, symbols
from multi_var_func_analysis.core.plotting import add_arrow, equal_axes_2d, evaluate, evaluate_point, make_grid
from multi_var_func_analysis.core.ui import math_input, parse_or_stop

st.title("קיצון בתנאי — כופלי לגרנז'")
st.caption("מציאת נקודות חשודות לקיצון של f(x,y) על העקומה g(x,y) = 0.")

x, y = symbols("x y")
lam = sp.Symbol("lambda", real=True)


@st.cache_data
def solve_lagrange(f_text: str, g_text: str):
    f = parse_expression(f_text, (x, y))
    g = parse_expression(g_text, (x, y))
    L = f - lam * g
    equations = [sp.diff(L, x), sp.diff(L, y), g]
    points = []
    for sol in sp.solve(equations, (x, y, lam), dict=True):
        if not {x, y, lam} <= sol.keys():
            continue
        xv, yv, lv = sol[x], sol[y], sol[lam]
        if xv.is_real is False or yv.is_real is False:
            continue
        fv = sp.simplify(f.subs({x: xv, y: yv}))
        try:
            numeric = dict(x=float(xv), y=float(yv), lam=float(lv), f=float(fv))
        except TypeError:  # complex or not a number
            continue
        points.append(dict(x_sym=xv, y_sym=yv, lam_sym=lv, f_sym=fv, **numeric))
    points.sort(key=lambda p: p["f"])
    return f, g, equations, points


with st.sidebar:
    st.header("הבעיה")
    f_text = math_input("פונקציית המטרה f(x, y) =", "x^2 + 2y^2")
    g_text = math_input("האילוץ g(x, y) = 0, כאשר g =", "x^2 + y^2 - 1")
    st.header("תצוגה")
    half = st.slider("טווח צירים (±)", 1.5, 6.0, 2.0, 0.5)
    show_gradients = st.checkbox("הצג גרדיאנטים (∇f, ∇g)", value=True)

parse_or_stop(f_text, (x, y))
parse_or_stop(g_text, (x, y))
try:
    f, g, equations, points = solve_lagrange(f_text, g_text)
except (NotImplementedError, TypeError, ValueError) as exc:
    st.error(f"SymPy לא הצליח לפתור את מערכת לגרנז' באופן סימבולי ({exc}).")
    st.stop()

col_math, col_plot = st.columns([1, 1.8])

with col_math:
    st.subheader("מערכת לגרנז'")
    st.latex(r"L(x,y,\lambda) = f(x,y) - \lambda\, g(x,y)")
    st.latex(r"\nabla f = \lambda \nabla g, \qquad g(x,y) = 0")
    for i, eq in enumerate(equations, 1):
        st.latex(rf"({i}) \quad " + sp.latex(eq) + " = 0")

    st.divider()
    st.subheader("נקודות חשודות")
    if not points:
        st.warning("לא נמצאו פתרונות ממשיים מדויקים.")
    for i, p in enumerate(points, 1):
        tag = ""
        if len(points) > 1 and p["f"] == points[0]["f"]:
            tag = " — הערך הקטן ביותר"
        elif len(points) > 1 and p["f"] == points[-1]["f"]:
            tag = " — הערך הגדול ביותר"
        st.markdown(f"**נקודה {i}{tag}**")
        st.latex(
            rf"(x, y) = \left({sp.latex(p['x_sym'])},\ {sp.latex(p['y_sym'])}\right), \quad "
            rf"\lambda = {sp.latex(p['lam_sym'])}, \quad f = {sp.latex(p['f_sym'])} \approx {p['f']:.4f}"
        )
    st.caption(
        "שימו לב: אם קבוצת האילוץ קומפקטית (סגורה וחסומה), לפי ויירשטראס f מקבלת עליה מקסימום ומינימום, "
        "והם בין הנקודות החשודות (בהנחה ש-∇g ≠ 0 על האילוץ). אחרת יש להצדיק בנפרד."
    )

with col_plot:
    xs, ys, X, Y = make_grid(half, 200)
    fig = go.Figure()
    fig.add_trace(go.Contour(
        x=xs, y=ys, z=evaluate(f, (x, y), X, Y), colorscale="Viridis", ncontours=25, showscale=False,
        contours=dict(coloring="lines", showlabels=True), line=dict(width=1.5), name="קווי גובה של f",
    ))
    fig.add_trace(go.Contour(
        x=xs, y=ys, z=evaluate(g, (x, y), X, Y), showscale=False,
        contours=dict(start=0, end=0, size=1, coloring="none"), line=dict(color="crimson", width=4),
        name="האילוץ g = 0", showlegend=True,
    ))
    if points:
        fig.add_trace(go.Scatter(
            x=[p["x"] for p in points], y=[p["y"] for p in points], mode="markers",
            marker=dict(size=11, color="black", symbol="diamond"),
            text=[f"f = {p['f']:.3f}, λ = {p['lam']:.3f}" for p in points], hoverinfo="text+x+y",
            name="נקודות חשודות",
        ))
    if show_gradients:
        scale = half * 0.22
        grads = [(sp.diff(f, x), sp.diff(f, y), "royalblue", 1.0), (sp.diff(g, x), sp.diff(g, y), "crimson", 0.75)]
        for p in points:
            for dx_expr, dy_expr, color, factor in grads:
                vec = np.array([evaluate_point(e, (x, y), (p["x"], p["y"])) for e in (dx_expr, dy_expr)])
                norm = np.linalg.norm(vec)
                if np.isfinite(norm) and norm > 1e-9:
                    add_arrow(fig, (p["x"], p["y"]), tuple(vec / norm * scale * factor), color)
    fig.update_layout(title="קווי גובה, האילוץ והגרדיאנטים (כחול: ∇f, אדום: ∇g)")
    st.plotly_chart(equal_axes_2d(fig, half, height=650), width="stretch")
