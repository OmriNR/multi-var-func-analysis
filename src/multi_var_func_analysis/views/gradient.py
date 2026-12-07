import numpy as np
import plotly.graph_objects as go
import sympy as sp
import streamlit as st

from multi_var_func_analysis.core.parsing import parse_expression, symbols
from multi_var_func_analysis.core.plotting import evaluate, evaluate_point, make_grid, scene_3d
from multi_var_func_analysis.core.ui import math_input, parse_or_stop

st.title("גרדיאנט ומישור משיק")
st.caption("המשטח z = f(x,y), כיוון העלייה התלולה ביותר ∇f, והמישור המשיק בנקודה (x₀, y₀).")

x, y = symbols("x y")


@st.cache_data
def derivatives(text: str) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    f = parse_expression(text, (x, y))
    return f, sp.diff(f, x), sp.diff(f, y)


with st.sidebar:
    st.header("הפונקציה")
    text = math_input("f(x, y) =", "sin(x)cos(y) + 0.2(x^2 - y^2)")
    st.header("נקודה (x₀, y₀)")
    x0 = st.slider("x₀", -3.0, 3.0, 1.0, 0.1)
    y0 = st.slider("y₀", -3.0, 3.0, -0.5, 0.1)
    st.header("תצוגה")
    half = st.slider("טווח צירים (±)", 2.0, 6.0, 3.5, 0.5)
    show_plane = st.checkbox("הצג מישור משיק", value=True)
    show_contours = st.checkbox("הצג קווי גובה על הרצפה", value=True)

parse_or_stop(text, (x, y))
f, fx, fy = derivatives(text)

z0 = evaluate_point(f, (x, y), (x0, y0))
gx0 = evaluate_point(fx, (x, y), (x0, y0))
gy0 = evaluate_point(fy, (x, y), (x0, y0))
if not np.isfinite([z0, gx0, gy0]).all():
    st.error(f"f או הנגזרות החלקיות שלה לא מוגדרות בנקודה ({x0:g}, {y0:g}). בחרו נקודה אחרת.")
    st.stop()
grad_norm = float(np.hypot(gx0, gy0))

col_math, col_plot = st.columns([1, 2])

with col_math:
    st.subheader("חישוב")
    st.latex(r"f(x,y) = " + sp.latex(f))
    st.latex(r"\nabla f(x,y) = \begin{pmatrix} " + sp.latex(fx) + r" \\ " + sp.latex(fy) + r" \end{pmatrix}")
    st.divider()
    st.subheader(f"בנקודה ({x0:g}, {y0:g})")
    st.latex(rf"f({x0:g}, {y0:g}) = {z0:.4f}")
    st.latex(rf"\nabla f({x0:g}, {y0:g}) = \begin{{pmatrix}} {gx0:.4f} \\ {gy0:.4f} \end{{pmatrix}}, \quad \|\nabla f\| = {grad_norm:.4f}")
    st.markdown("**המישור המשיק:**")
    st.latex(r"z = f(x_0,y_0) + f_x(x_0,y_0)(x-x_0) + f_y(x_0,y_0)(y-y_0)")
    st.latex(rf"z = {z0:.3f} + ({gx0:.3f})(x - {x0:g}) + ({gy0:.3f})(y - {y0:g})")
    st.caption(
        "הגרדיאנט מצביע לכיוון העלייה המהירה ביותר, וגודלו הוא קצב העלייה בכיוון זה. "
        "מישור משיק כזה קיים כאשר f דיפרנציאבילית בנקודה (לא מספיק שהנגזרות החלקיות קיימות)."
    )

with col_plot:
    xs, ys, X, Y = make_grid(half, 80)
    Z = evaluate(f, (x, y), X, Y)
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=X, y=Y, z=Z, colorscale="Viridis", opacity=0.85, name="f(x,y)", showscale=False,
        contours_z=dict(show=show_contours, usecolormap=True, project_z=True),
    ))
    if show_plane:
        span = half * 0.35
        _, _, PX, PY = make_grid(span, 15, center=(x0, y0))
        PZ = z0 + gx0 * (PX - x0) + gy0 * (PY - y0)
        fig.add_trace(go.Surface(
            x=PX, y=PY, z=PZ, colorscale=[[0, "crimson"], [1, "crimson"]], showscale=False,
            opacity=0.55, name="מישור משיק",
        ))
    z_floor = float(np.nanmin(Z)) if np.isfinite(Z).any() else z0
    fig.add_trace(go.Scatter3d(
        x=[x0, x0], y=[y0, y0], z=[z_floor, z0], mode="lines+markers",
        marker=dict(size=5, color="black"), line=dict(color="black", width=3, dash="dash"),
        name="הנקודה והטלתה",
    ))
    if grad_norm > 1e-9:
        dx, dy = 0.8 * gx0 / grad_norm, 0.8 * gy0 / grad_norm
        fig.add_trace(go.Scatter3d(
            x=[x0, x0 + dx], y=[y0, y0 + dy], z=[z_floor, z_floor], mode="lines",
            line=dict(color="red", width=6), name="כיוון ∇f (על הרצפה)",
        ))
        fig.add_trace(go.Cone(
            x=[x0 + dx], y=[y0 + dy], z=[z_floor], u=[dx], v=[dy], w=[0],
            sizemode="absolute", sizeref=0.25, anchor="tip",
            colorscale=[[0, "red"], [1, "red"]], showscale=False, showlegend=False,
        ))
    st.plotly_chart(scene_3d(fig), width="stretch")
