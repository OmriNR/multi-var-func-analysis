import sys

import streamlit as st
from streamlit import runtime

# Allow `python surface_and_gradients.py` (or the IDE "Run" button) to work by relaunching via `streamlit run`.
if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", __file__, *sys.argv[1:]]
    sys.exit(stcli.main())

import sympy as sp
import numpy as np
import plotly.graph_objects as go
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor
)

st.set_page_config(page_title="Surfaces and gradients", layout="wide")
st.title("Surface analysis, gradient and tangent plane")

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor
)

@st.cache_data
def analyze_function(expr_str: str):
    x, y = sp.symbols("x y")
    f = parse_expr(expr_str, local_dict={"x": x, "y": y}, transformations=TRANSFORMATIONS)
    fx = sp.diff(f, x)
    fy = sp.diff(f, y)
    return f, fx, fy

with st.sidebar:
    st.header("Function settings")
    func_input = st.text_input("f(x,y) = ", value="sin(x) * cos(y) + 0.2*(x^2 - y^2)")

    st.header("Check point: (x₀, y₀)")
    x0 = st.slider("x₀", min_value=-3.0, max_value=3.0, value=1.0, step=0.1)
    y0 = st.slider("y₀", min_value=-3.0, max_value=3.0, value=-0.5, step=0.1)

    st.header("Axis")
    grid_range = st.slider("axis range (±)", 2.0, 6.0, 3.5, 0.5)
    show_plane = st.checkbox("Show tangent line", value=True)
    show_contours = st.checkbox("Show height by the floor", value=True)

try:
    x, y = sp.symbols("x y")
    f, fx, fy = analyze_function(func_input)

    subs_dict = {x: x0, y: y0}
    z0 = float(f.evalf(subs=subs_dict))
    gx0 = float(fx.evalf(subs=subs_dict))
    gy0 = float(fy.evalf(subs=subs_dict))
    grad_norm = np.hypot(gx0, gy0)

    tangent_plane_expr = z0 + gx0 * (x - x0) + gy0 * (y - y0)

    col_math, col_plot = st.columns([1, 2])

    with col_math:
        st.header("Analytic analysis")
        st.latex(r"f(x,y) = " + sp.latex(f))
        st.latex(r"\nabla f(x,y) = \begin{pmatrix} " + sp.latex(fx) + r" \\ " + sp.latex(fy) + r" \end{pmatrix}")

        st.divider()
        st.subheader(f"Values in point: ({x0}, {y0})")
        st.latex(rf"f({x0}, {y0}) = {z0:.3f}")
        st.latex(rf"\nabla f({x0}, {y0}) = \begin{{pmatrix}} {gx0:.3f} \\ {gy0:.3f} \end{{pmatrix}}")
        st.latex(rf"\|\nabla f\| = {grad_norm:.3f}")

        st.markdown("Formula of tangent line")
        st.latex(rf"z = {z0:.2f} + ({gx0:.2f})(x - {x0}) + ({gy0:.2f})(y - {y0})")

    with col_plot:
        f_num = sp.lambdify((x, y), f, "numpy")
        lin = np.linspace(-grid_range, grid_range, 80)
        X, Y = np.meshgrid(lin, lin)
        Z = f_num(X, Y)

        if np.ndim(Z) == 0:
            Z = np.full_like(X, Z)

        fig = go.Figure()

        fig.add_trace(go.Surface(
            x=X, y=Y, z=Z,
            colorscale="Viridis",
            opacity=0.85,
            name="f(x,y)",
            contours_z=dict(
                show=show_contours,
                usecolormap=True,
                project_z=True,
            ),
        ))

        if show_plane:
            p_span = grid_range * 0.35
            px = np.linspace(x0 - p_span, x0 + p_span, 15)
            py = np.linspace(y0 - p_span, y0 + p_span, 15)
            PX, PY = np.meshgrid(px, py)
            PZ = z0 + gx0 * (PX - x0) + gy0 * (PY - y0)

            fig.add_trace(go.Surface(
                x=PX, y=PY, z=PZ,
                colorscale=[[0, "crimson"], [1, "crimson"]],
                showscale=False,
                opacity=0.55,
                name="tangent line",
            ))

        z_floor = float(np.nanmin(Z))
        fig.add_trace(go.Scatter3d(
            x=[x0, x0], y=[y0, y0], z=[z_floor, z0],
            mode="lines+markers",
            marker=dict(size=6, color="black"),
            line=dict(color="black", width=3, dash="dash"),
            name="Point projection",
        ))

        if grad_norm > 1e-6:
            scale = 0.8  # נרמול ויזואלי כדי שהחץ לא יברח מהגרף
            dx = (gx0 / grad_norm) * scale
            dy = (gy0 / grad_norm) * scale

            fig.add_trace(go.Scatter3d(
                x=[x0, x0 + dx],
                y=[y0, y0 + dy],
                z=[z_floor, z_floor],
                mode="lines",
                line=dict(color="red", width=6),
                name="Gradient direction (∇f)",
            ))
            fig.add_trace(go.Cone(
                x=[x0 + dx], y=[y0 + dy], z=[z_floor],
                u=[dx], v=[dy], w=[0],
                sizemode="absolute", sizeref=0.25,
                anchor="tip",
                colorscale=[[0, "red"], [1, "red"]],
                showscale=False,
                name="Gradient arrow",
            ))

        fig.update_layout(
            height=650,
            margin=dict(l=0, r=0, b=0, t=30),
            scene=dict(
                xaxis_title="X",
                yaxis_title="Y",
                zaxis_title="Z",
                aspectmode="cube",
            ),
            legend=dict(orientation="h", y=1.02),
        )
        st.plotly_chart(fig, width="stretch")
except Exception as e:
    st.error(f"error analyzing or calculating function:{e}")