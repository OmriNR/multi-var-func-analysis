import numpy as np
import plotly.graph_objects as go
import sympy as sp
import streamlit as st

from multi_var_func_analysis.core.calculus import at, directional_derivative, is_defined, tangent_plane
from multi_var_func_analysis.core.parsing import parse_expression, symbols
from multi_var_func_analysis.core.plotting import evaluate, make_grid, scene_3d
from multi_var_func_analysis.core.ui import (
    latex_vector,
    ltx,
    math_input,
    parse_or_stop,
    parse_symbols_or_stop,
    parse_vector_or_stop,
)

st.title("גרדיאנט, נגזרת כיוונית ומישור משיק")
tab_2d, tab_nd = st.tabs(["ויזואליזציה ב-ℝ²", "חישוב מדויק ב-ℝⁿ"])

x, y = symbols("x y")


@st.cache_data
def derivatives(text: str) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    f = parse_expression(text, (x, y))
    return f, sp.diff(f, x), sp.diff(f, y)


def exact(v: float) -> sp.Expr:
    return sp.nsimplify(round(v, 4), rational=True)


# ---------------------------------------------------------------- 2D visual

def render_2d() -> None:
    """Visual tab; returns early (instead of st.stop) so the other tab still renders."""
    col_ctrl, col_plot = st.columns([1, 2])
    with col_ctrl:
        text = math_input("f(x, y) =", "sin(x)cos(y) + 0.2(x^2 - y^2)", key="g_f")
        c1, c2 = st.columns(2)
        with c2:
            x0 = st.slider("x₀", -3.0, 3.0, 1.0, 0.1)
        with c1:
            y0 = st.slider("y₀", -3.0, 3.0, -0.5, 0.1)
        alpha = st.slider("כיוון u: זווית α (מעלות)", 0, 359, 45, 1)
        with st.expander("תצוגה"):
            half = st.slider("טווח צירים (±)", 2.0, 6.0, 3.5, 0.5)
            show_plane = st.checkbox("מישור משיק", value=True)
            show_slice = st.checkbox("חתך בכיוון u", value=True)
            show_contours = st.checkbox("קווי גובה על הרצפה", value=True)

        parse_or_stop(text, (x, y))
        f, fx, fy = derivatives(text)
        P = (exact(x0), exact(y0))
        z0, gx0, gy0 = (at(e, (x, y), P) for e in (f, fx, fy))
        if not all(is_defined(v) and v.is_real for v in (z0, gx0, gy0)):
            st.error(f"f או הנגזרות החלקיות שלה לא מוגדרות בנקודה ({x0:g}, {y0:g}).")
            return
        angle = sp.pi * alpha / 180
        u = (sp.cos(angle), sp.sin(angle))
        D = sp.simplify(gx0 * u[0] + gy0 * u[1])
        grad_norm = sp.sqrt(gx0**2 + gy0**2)

        pt = rf"({sp.latex(P[0])},\ {sp.latex(P[1])})"
        st.latex(rf"\nabla f = \left({sp.latex(fx)},\ {sp.latex(fy)}\right)")
        st.latex(rf"\nabla f{pt} = \left({sp.latex(gx0)},\ {sp.latex(gy0)}\right) \approx ({float(gx0):.3f},\ {float(gy0):.3f})")
        st.latex(rf"u = (\cos {alpha}^\circ,\ \sin {alpha}^\circ) = \left({sp.latex(u[0])},\ {sp.latex(u[1])}\right)")
        st.latex(rf"D_u f{pt} = \nabla f \cdot u = {sp.latex(D)} \approx {float(D):.4f}")

        with st.expander("באילו כיוונים הנגזרת הכיוונית חיובית, שלילית או אפס?", expanded=False):
            if grad_norm == 0:
                st.markdown("$\\nabla f = 0$ בנקודה, ולכן $D_u f = \\nabla f\\cdot u = 0$ **בכל** כיוון (f דיפרנציאבילית).")
            else:
                st.markdown(
                    f"- **חיובית:** בכיוון $\\nabla f = ({sp.latex(gx0)}, {sp.latex(gy0)})$ "
                    f"(שם היא מקסימלית: $\\|\\nabla f\\| = {sp.latex(sp.simplify(grad_norm))}$), "
                    "ובכל כיוון שיוצר איתו זווית חדה.\n"
                    f"- **שלילית:** בכיוון $-\\nabla f = ({sp.latex(-gx0)}, {sp.latex(-gy0)})$.\n"
                    f"- **אפס:** בכיוון המאונך $({sp.latex(-gy0)}, {sp.latex(gx0)})$ — המשיק לקו הגובה."
                )
        st.markdown("**מישור משיק:**")
        st.latex(rf"z = {sp.latex(z0)} + {sp.latex(gx0)}(x - {sp.latex(P[0])}) + {sp.latex(gy0)}(y - {sp.latex(P[1])})")
        st.caption("מישור משיק קיים כש-f דיפרנציאבילית בנקודה — לא מספיק שהנגזרות החלקיות קיימות.")

    with col_plot:
        z0f, gxf, gyf, Df = float(z0), float(gx0), float(gy0), float(D)
        uf = (float(u[0]), float(u[1]))
        xs, ys, X, Y = make_grid(half, 80)
        Z = evaluate(f, (x, y), X, Y)
        fig = go.Figure(go.Surface(
            x=X, y=Y, z=Z, colorscale="Viridis", opacity=0.8, showscale=False, name="f",
            contours_z=dict(show=show_contours, usecolormap=True, project_z=True),
        ))
        z_floor = float(np.nanmin(Z)) if np.isfinite(Z).any() else z0f
        if show_plane:
            _, _, PX, PY = make_grid(half * 0.35, 15, center=(x0, y0))
            fig.add_trace(go.Surface(
                x=PX, y=PY, z=z0f + gxf * (PX - x0) + gyf * (PY - y0),
                colorscale=[[0, "crimson"], [1, "crimson"]], showscale=False, opacity=0.45, name="מישור משיק",
            ))
        if show_slice:
            s = np.linspace(-half, half, 200)
            sx, sy = x0 + s * uf[0], y0 + s * uf[1]
            inside = (np.abs(sx) <= half) & (np.abs(sy) <= half)
            fig.add_trace(go.Scatter3d(
                x=sx[inside], y=sy[inside], z=evaluate(f, (x, y), sx, sy)[inside], mode="lines",
                line=dict(color="orange", width=7), name="החתך z = f(P + s·u)",
            ))
            s2 = np.linspace(-0.8, 0.8, 2)
            fig.add_trace(go.Scatter3d(
                x=x0 + s2 * uf[0], y=y0 + s2 * uf[1], z=z0f + Df * s2, mode="lines",
                line=dict(color="black", width=5), name=f"משיק לחתך, שיפוע D_u f = {Df:.3f}",
            ))
        fig.add_trace(go.Scatter3d(
            x=[x0, x0], y=[y0, y0], z=[z_floor, z0f], mode="lines+markers",
            marker=dict(size=4, color="black"), line=dict(color="black", width=2, dash="dash"), showlegend=False,
        ))
        arrows = [((uf[0] * 0.8, uf[1] * 0.8), "orange", "u")]
        if float(grad_norm) > 1e-9:
            gn = float(grad_norm)
            arrows.append(((0.8 * gxf / gn, 0.8 * gyf / gn), "red", "כיוון ∇f"))
        for (dx, dy), color, label in arrows:
            fig.add_trace(go.Scatter3d(
                x=[x0, x0 + dx], y=[y0, y0 + dy], z=[z_floor, z_floor], mode="lines",
                line=dict(color=color, width=6), name=f"{label} (על הרצפה)",
            ))
            fig.add_trace(go.Cone(
                x=[x0 + dx], y=[y0 + dy], z=[z_floor], u=[dx], v=[dy], w=[0], sizemode="absolute",
                sizeref=0.25, anchor="tip", colorscale=[[0, color], [1, color]], showscale=False, showlegend=False,
            ))
        st.plotly_chart(scene_3d(fig), width="stretch")


with tab_2d:
    render_2d()

# ---------------------------------------------------------------- exact, n variables

with tab_nd:
    st.markdown("גרדיאנט, נגזרת כיוונית, ומישור משיק למשטח רמה $F(x,y,z) = F(P)$. משטח מהצורה $z = f(x,y)$ כותבים כ-$F = f(x,y) - z$.")
    c1, c2 = st.columns(2)
    with c2:
        vars_text = st.text_input("משתנים", "x, y, z", key="n_vars")
        F_text = math_input("F =", "x y^2 z^3", key="n_f")
    with c1:
        point_text = st.text_input("נקודה P", "1, 2, 3", key="n_p")
        dir_text = st.text_input("כיוון h (לא חייב להיות וקטור יחידה)", "2, 3, 6", key="n_h")

    variables = parse_symbols_or_stop(vars_text)
    F = parse_or_stop(F_text, variables)
    point = parse_vector_or_stop(point_text, length=len(variables))
    direction = parse_vector_or_stop(dir_text, length=len(variables))
    names = ", ".join(v.name for v in variables)
    pt = latex_vector(point)

    st.markdown("#### נגזרת כיוונית")
    try:
        dd = directional_derivative(F, variables, point, direction)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.latex(r"\nabla F = " + latex_vector(dd.gradient))
    st.latex(rf"\nabla F{pt} = " + latex_vector(dd.gradient_at))
    if not all(is_defined(g) for g in dd.gradient_at):
        st.error("הגרדיאנט לא מוגדר בנקודה.")
        st.stop()
    st.latex(
        rf"\|h\| = {sp.latex(dd.norm)}, \qquad u = \frac{{h}}{{\|h\|}} = " + latex_vector(dd.unit)
    )
    st.latex(rf"D_u F{pt} = \nabla F{pt} \cdot u = {sp.latex(dd.value)} \approx {float(dd.value):.6g}")
    grad_norm = sp.simplify(sp.sqrt(sum(g**2 for g in dd.gradient_at)))
    st.caption(
        f"קצב השינוי המקסימלי הוא ‖∇F(P)‖ = {grad_norm} ≈ {float(grad_norm):.6g}, בכיוון הגרדיאנט. "
        "שימו לב: לפי ההגדרה מנרמלים את h לפני שמכפילים בגרדיאנט."
    )

    st.markdown("#### מישור משיק למשטח הרמה")
    try:
        tp = tangent_plane(F, variables, point)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()
    st.latex(rf"F({names}) = {sp.latex(tp.level)}")
    st.latex(r"\nabla F(P) \cdot (X - P) = 0: \qquad " + sp.latex(tp.lhs) + " = 0")
    st.latex(sp.latex(tp.expanded))
    st.markdown("**ישר נורמל:** $X(s) = P + s\\,\\nabla F(P)$:")
    st.latex(r"X(s) = " + latex_vector([p + sp.Symbol("s") * n for p, n in zip(point, tp.normal)]))
    st.markdown("**נקודות החיתוך עם הצירים:**")
    for v, icpt in zip(variables, tp.intercepts):
        if icpt is None:
            st.markdown(f"- ציר ${v.name}$: המישור מקביל לציר (אין חיתוך יחיד).")
        else:
            st.markdown(f"- ציר ${v.name}$: ${v.name} = {sp.latex(icpt)}$")
    if all(i is not None for i in tp.intercepts):
        total = sp.simplify(sum(sp.Abs(i) for i in tp.intercepts))
        st.caption(f"סכום המרחקים של נקודות החיתוך מהראשית: {total} ≈ {float(total):.6g}")
