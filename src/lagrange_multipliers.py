import sys

import streamlit as st
from streamlit import runtime
from sympy.core import symbol

# Allow `python lagrange_multipliers.py` (or the IDE "Run" button) to work by relaunching via `streamlit run`.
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

st.set_page_config(page_title="Lagrange multipliers", layout="wide")
st.title("Optimization under constraints")

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor
)

@st.cache_data
def solve_lagrange(f_str, g_str: str):
    x, y, lam = sp.symbols("x y lambda", real=True)
    local_vars = {"x": x, "y": y}

    f = parse_expr(f_str, local_dict=local_vars, transformations=TRANSFORMATIONS)
    g = parse_expr(g_str, local_dict=local_vars, transformations=TRANSFORMATIONS)

    L = f - lam * g

    eq1 = sp.diff(L, x)
    eq2 = sp.diff(L, y)
    eq3 = g

    raw_solutions = sp.solve([eq1, eq2, eq3], (x, y, lam), dict=True)

    points = []
    for sol in raw_solutions:
        if x in sol and y in sol and lam in sol:
            xv, yv, lv = sol[x], sol[y], sol[lam]
            if xv.is_real and yv.is_real:
                fv = f.subs({x: xv, y: yv})
                points.append({
                    "x_sym": xv,
                    "y_sym": yv,
                    "lam_sym": lv,
                    "f_sym": fv,
                    "x": float(xv.evalf()),
                    "y": float(yv.evalf()),
                    "lam": float(lv.evalf()),
                    "f_val": float(fv.evalf()),
                })
    return f, g, [eq1, eq2, eq3], points

with st.sidebar:
    st.header("Problem definition")
    st.caption("Find extremums for function $f(x,y)$ under constraints $g(x,y)=0$")

    f_input = st.text_input("Current function f(x,y) =", value="x^2 + 2*y^2")
    g_input = st.text_input("Constraint g(x,y) = ", value="x^2 + y^2 - 1")

    st.divider()
    st.header("Graph settings")
    grid_range = st.slider("Axis range (±)", 1.5, 6.0, 2.0, 0.5)
    show_gradients = st.checkbox("Show gradient (∇f, ∇g)", value=True)

try:
    x, y = sp.symbols("x y")
    f, g, eqs, solutions = solve_lagrange(f_input, g_input)

    col_math, col_plot = st.columns([1, 1.8])

    with col_math:
        st.subheader("Lagrange equations system")
        st.latex(r"\nabla f = \lambda \nabla g \quad \text{and} \quad g(x,y) = 0")
        for i, eq in enumerate(eqs, 1):
            st.latex(f"({i}) \\quad " + sp.latex(eq) + " = 0")

        st.divider()
        st.subheader("Suspected dots founded")
        if not solutions:
            st.warning("SymPy didn't find close or real solutions")
        else:
            solutions_sorted = sorted(solutions, key=lambda item: item["f_val"])

            for idx, pt in enumerate(solutions_sorted, 1):
                tag = ""
                if len(solutions_sorted) > 1:
                    if idx == 1:
                        tag = "(minimum candidate)"
                    elif idx == len(solutions_sorted):
                        tag = "(maximum candidate)"

                st.markdown(f"**{idx}{tag} point:**")
                st.latex(
                    rf"(x, y) = \left({sp.latex(pt['x_sym'])},\, {sp.latex(pt['y_sym'])}\right), \quad "
                    rf"\lambda = {sp.latex(pt['lam_sym'])}, \quad "
                    rf"f = {sp.latex(pt['f_sym'])} \approx {pt['f_val']:.3f}"
                )

    with col_plot:
        lin = np.linspace(-grid_range, grid_range, 200)
        X, Y = np.meshgrid(lin, lin)

        f_num = sp.lambdify((x,y), f, "numpy")
        g_num = sp.lambdify((x,y), g, "numpy")

        Z_f = f_num(X,Y)
        Z_g = g_num(X,Y)

        if np.ndim(Z_f) == 0:
            Z_f = np.full_like(X, Z_f)

        if np.ndim(Z_g) == 0:
            Z_g = np.full_like(X, Z_g)

        fig = go.Figure()

        fig.add_trace(go.Contour(
            x=lin, y=lin, z=Z_f,
            colorscale="Viridis",
            ncontours=25,
            contours=dict(coloring="lines", showlabels=True),
            line=dict(width=1.5),
            name="Height lines f(x,y)",
            showscale=False,
        ))

        fig.add_trace(go.Contour(
            x=lin, y=lin, z=Z_g,
            contours=dict(start=0, end=0, size=1, coloring="none"),
            line=dict(color="crimson", width=4),
            name="Constraint g(x,y) = 0",
            showscale=False,
        ))

        if solutions:
            pxs = [pt["x"] for pt in solutions]
            pys = [pt["y"] for pt in solutions]
            labels = [f"f = {pt['f_val']:.2f}, λ = {pt['lam']:.2f}" for pt in solutions]

            fig.add_trace(go.Scatter(
                x=pxs, y=pys,
                mode="markers",
                marker=dict(size=11, color="black", symbol="diamond"),
                text=labels,
                hoverinfo="text+x+y",
                name="Suspected extremums"
            ))

            if show_gradients:
                fx_num = sp.lambdify((x,y), sp.diff(f,x), "numpy")
                fy_num = sp.lambdify((x, y), sp.diff(f, y), "numpy")
                gx_num = sp.lambdify((x, y), sp.diff(g, x), "numpy")
                gy_num = sp.lambdify((x, y), sp.diff(g, y), "numpy")

                arrow_scale = grid_range * 0.22
                for pt in solutions:
                    px, py = pt["x"], pt["y"]

                    df_vec = np.array([float(fx_num(px, py)), float(fy_num(px, py))])
                    dg_vec = np.array([float(gx_num(px, py)), float(gy_num(px, py))])

                    if np.linalg.norm(df_vec) > 1e-6:
                        df_u = (df_vec / np.linalg.norm(df_vec)) * arrow_scale
                        fig.add_annotation(
                            x=px + df_u[0], y=py + df_u[1], ax=px, ay=py,
                            xref="x", yref="y", axref="x", ayref="y",
                            showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=2.5,
                            arrowcolor="royalblue",
                        )

                    if np.linalg.norm(dg_vec) > 1e-6:
                        dg_u = (dg_vec / np.linalg.norm(dg_vec)) * (arrow_scale * 0.75)
                        fig.add_annotation(
                            x=px + dg_u[0], y=py + dg_u[1], ax=px, ay=py,
                            xref="x", yref="y", axref="x", ayref="y",
                            showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2.5,
                            arrowcolor="crimson",
                        )

        fig.update_layout(
            height = 650,
            xaxis = dict(title="x", range=[-grid_range, grid_range], scaleanchor="y", scaleratio=1),
            yaxis=dict(title="y", range=[-grid_range, grid_range]),
            margin=dict(l=20, r=20, t=40, b=20),
            title="Height lines map, Constraint graph and gradient vector (blue: ∇f, red: ∇g)"
        )

        st.plotly_chart(fig, use_container_width=True)
except Exception as e:
    st.error(f"Calculation error: {e}")