import numpy as np
import plotly.graph_objects as go
import sympy as sp
import streamlit as st

from multi_var_func_analysis.core.extrema import Definiteness, Kind, LagrangeAnalysis, lagrange
from multi_var_func_analysis.core.parsing import ParseError, parse_equation, parse_expression, parse_symbols
from multi_var_func_analysis.core.plotting import add_arrow, equal_axes_2d, evaluate, evaluate_point, make_grid
from multi_var_func_analysis.core.ui import (
    latex_vector,
    math_input,
    parse_lines_or_stop,
    parse_or_stop,
    parse_symbols_or_stop,
    shared_worker,
)
from multi_var_func_analysis.core.worker import ComputationTimeout

TIMEOUT_SECONDS = 40

EXAMPLES = {
    "x² + 2y² על המעגל x² + y² = 1": ("x, y", "x^2 + 2y^2", "x^2 + y^2 = 1"),
    "xy + yz, שני אילוצים (מהסיכום)": ("x, y, z", "xy + yz", "x^2 + y^2 = 2\ny + z = 2"),
    "x + y + z על הספירה": ("x, y, z", "x + y + z", "x^2 + y^2 + z^2 = 1"),
    "xyz על המישור x + y + z = 3": ("x, y, z", "xyz", "x + y + z = 3"),
    "x + y על xy = 1 (קבוצה לא חסומה)": ("x, y", "x + y", "xy = 1"),
}

KIND_TEXT = {
    Kind.MIN: ":green[**מינימום מקומי תחת האילוץ**]",
    Kind.MAX: ":red[**מקסימום מקומי תחת האילוץ**]",
    Kind.SADDLE: ":orange[**אין קיצון תחת האילוץ**]",
    Kind.UNKNOWN: ":gray[**המבחן לא מכריע**]",
}

st.title("קיצון בתנאי — כופלי לגרנז'")
st.caption("מקסימום/מינימום של f תחת אילוצים g₁ = 0, …, gₘ = 0, עם תנאי מסדר שני על המרחב המשיק.")


@st.cache_data(show_spinner=False)
def solve(vars_text: str, f_text: str, g_text: str) -> LagrangeAnalysis:
    variables = parse_symbols(vars_text)
    f = parse_expression(f_text, variables)
    gs = [parse_equation(line, variables) for line in g_text.splitlines() if line.strip()]
    return shared_worker().run(lagrange, f, gs, variables, timeout=TIMEOUT_SECONDS)


with st.sidebar:
    st.header("הבעיה")
    example = st.selectbox("דוגמה", list(EXAMPLES))
    ex_v, ex_f, ex_g = EXAMPLES[example]
    vars_text = st.text_input("משתנים", ex_v, key=f"l_v_{example}")
    f_text = math_input("f =", ex_f, key=f"l_f_{example}")
    g_text = st.text_area("אילוצים (אחד בכל שורה, למשל x^2 + y^2 = 1)", ex_g, key=f"l_g_{example}")

variables = parse_symbols_or_stop(vars_text)
f = parse_or_stop(f_text, variables)
gs = parse_lines_or_stop(g_text, variables, what="אילוץ")
n, m = len(variables), len(gs)
if m >= n:
    st.error("צריך פחות אילוצים ממשתנים.")
    st.stop()
try:
    with st.spinner("פותר את מערכת לגרנז'..."):
        an = solve(vars_text, f_text, g_text)
except ComputationTimeout:
    st.error(f"הפתרון לקח יותר מ-{TIMEOUT_SECONDS} שניות והופסק.")
    st.stop()
except ParseError as exc:
    st.error(str(exc))
    st.stop()

col_math, col_plot = st.columns([1.3, 1]) if n == 2 and m == 1 else (st.container(), None)

with col_math:
    st.markdown("#### שלב 1 — המערכת")
    lam_terms = " + ".join(rf"{sp.latex(lam)}\,g_{{{i + 1}}}" for i, lam in enumerate(an.multipliers))
    st.latex(rf"L = f + {lam_terms} = {sp.latex(an.lagrangian)}")
    for eq in an.equations:
        st.latex(sp.latex(eq) + " = 0")
    if not an.complete:
        st.warning("SymPy לא הצליח לפתור את המערכת.")

    st.markdown("#### שלב 2 — הנקודות החשודות וסיווגן")
    st.caption(
        "לכל נקודה: Φ(h) = Σ L_{x_i x_j} h_i h_j מצומצמת למרחב המשיק T = {h : g'(x₀)h = 0}. "
        "חיובית על T — מינימום; שלילית — מקסימום; מעורבת — אין קיצון."
    )
    if not an.candidates:
        st.info("לא נמצאו פתרונות ממשיים.")
    for c in an.candidates:
        with st.container(border=True):
            mult = ", ".join(rf"{sp.latex(lam)} = {sp.latex(v)}" for lam, v in zip(an.multipliers, c.multipliers))
            st.markdown(
                f"**${latex_vector(c.point)}$**, ${mult}$, $f = {sp.latex(c.value)} \\approx {float(c.value):.4g}$ — "
                + KIND_TEXT.get(c.kind, "")
            )
            if not c.regular:
                st.markdown("כאן $\\operatorname{rank} g' < m$ — תנאי המשפט לא מתקיים; יש לבדוק את הנקודה בנפרד.")
                continue
            if c.tangent_basis is None:
                st.markdown("המרחב המשיק הוא $\\{0\\}$.")
                continue
            B = c.tangent_basis
            k = B.cols
            s_syms = sp.symbols(f"s1:{k + 1}") if k > 1 else (sp.Symbol("s"),)
            h_vec = B * sp.Matrix(s_syms)
            st.latex(r"T = \{\, h = " + sp.latex(h_vec.T) + r"\,\}")
            Q = c.restricted.matrix
            phi_on_T = sp.expand((sp.Matrix(s_syms).T * Q * sp.Matrix(s_syms))[0])
            st.latex(r"\Phi(h)\big|_{T} = " + sp.latex(phi_on_T))
            if c.restricted.definiteness is Definiteness.INDEFINITE:
                st.markdown("התבנית מעורבת על T.")
            elif c.restricted.definiteness in (Definiteness.POS_SEMI, Definiteness.NEG_SEMI, Definiteness.ZERO):
                st.markdown("התבנית מנוונת על T — המבחן לא מכריע.")

    if an.singular_points:
        pts = ", ".join(f"${latex_vector(p)}$" for p in an.singular_points)
        st.markdown(f"**נקודות סינגולריות של האילוץ** ($\\nabla g = 0$): {pts} — המשפט לא חל בהן, ויש לבדוק אותן בנפרד.")

    if an.candidates:
        st.markdown("#### שלב 3 — קיצון מוחלט")
        values = [c.value for c in an.candidates if not c.value.free_symbols]
        if values:
            hi, lo = max(values, key=float), min(values, key=float)
            st.markdown(
                "**אם קבוצת האילוץ קומפקטית** (סגורה וחסומה), לפי ויירשטראס f מקבלת עליה מקסימום ומינימום, "
                f"והם בין הנקודות החשודות (והנקודות הסינגולריות): המקסימום ${sp.latex(hi)}$ והמינימום ${sp.latex(lo)}$. "
                "אם הקבוצה לא חסומה — צריך נימוק נוסף."
            )

if col_plot is not None:
    with col_plot:
        pts = np.array([[float(c) for c in cand.point] for cand in an.candidates]) if an.candidates else np.zeros((1, 2))
        half = float(max(2.0, np.abs(pts).max() * 1.5))
        xs, ys, X, Y = make_grid(half, 220)
        fig = go.Figure()
        fig.add_trace(go.Contour(
            x=xs, y=ys, z=evaluate(f, variables, X, Y), colorscale="Viridis", ncontours=25, showscale=False,
            contours=dict(coloring="lines", showlabels=True), line=dict(width=1.3), name="קווי גובה של f",
        ))
        fig.add_trace(go.Contour(
            x=xs, y=ys, z=evaluate(gs[0], variables, X, Y), showscale=False,
            contours=dict(start=0, end=0, size=1, coloring="none"), line=dict(color="crimson", width=4),
            name="g = 0", showlegend=True,
        ))
        grads = [
            ([sp.diff(f, v) for v in variables], "royalblue"),
            ([sp.diff(gs[0], v) for v in variables], "crimson"),
        ]
        for cand in an.candidates:
            p = tuple(float(c) for c in cand.point)
            for comps, color in grads:
                vec = np.array([evaluate_point(e, variables, p) for e in comps])
                norm = np.linalg.norm(vec)
                if np.isfinite(norm) and norm > 1e-9:
                    add_arrow(fig, p, tuple(vec / norm * half * 0.2), color)
        if an.candidates:
            fig.add_trace(go.Scatter(
                x=pts[:, 0], y=pts[:, 1], mode="markers", marker=dict(size=11, color="black", symbol="diamond"),
                name="נקודות חשודות", text=[f"f = {float(c.value):.3f}" for c in an.candidates],
            ))
        fig.update_layout(title="קווי הגובה משיקים לאילוץ בנקודות החשודות (כחול ∇f, אדום ∇g)")
        st.plotly_chart(equal_axes_2d(fig, half, height=600), width="stretch")
        st.caption("בנקודת קיצון ∇f ו-∇g מקבילים: ∇f = −λ∇g.")
