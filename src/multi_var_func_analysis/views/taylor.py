import numpy as np
import plotly.graph_objects as go
import sympy as sp
import streamlit as st

from multi_var_func_analysis.core.calculus import at, higher_partial, taylor
from multi_var_func_analysis.core.plotting import evaluate, make_grid, scene_3d
from multi_var_func_analysis.core.ui import (
    latex_vector,
    math_input,
    parse_or_stop,
    parse_symbols_or_stop,
    parse_vector_or_stop,
)

st.title("נגזרות מסדר גבוה ופולינום טיילור")
tab_high, tab_schwarz, tab_taylor = st.tabs(["נגזרת מסדר גבוה", "משפט שוורץ", "פולינום טיילור"])


def parse_order(text: str, variables) -> list[sp.Symbol]:
    """``xyyxx`` or ``x y y x x`` -> [x, y, y, x, x]."""
    by_name = {v.name: v for v in variables}
    tokens = text.replace(",", " ").split()
    if len(tokens) == 1 and all(ch in by_name for ch in tokens[0]):
        tokens = list(tokens[0])
    unknown = [tok for tok in tokens if tok not in by_name]
    if unknown or not tokens:
        st.error(f"סדר גזירה לא תקין: {', '.join(unknown) or 'ריק'}. השתמשו בשמות המשתנים, למשל xyyxx.")
        st.stop()
    return [by_name[tok] for tok in tokens]


def leibniz(order: list[sp.Symbol]) -> str:
    """∂^n f / ∂x ∂y² ∂x²: the rightmost variable is differentiated first."""
    groups: list[list] = []
    for v in reversed(order):
        if groups and groups[-1][0] == v:
            groups[-1][1] += 1
        else:
            groups.append([v, 1])
    denom = " ".join(rf"\partial {sp.latex(v)}" + (f"^{{{m}}}" if m > 1 else "") for v, m in groups)
    n = len(order)
    return rf"\frac{{\partial^{{{n}}} f}}{{{denom}}}" if n > 1 else rf"\frac{{\partial f}}{{{denom}}}"


def subscript(order: list[sp.Symbol]) -> str:
    return "f_{" + "".join(v.name for v in order) + "}"


# ---------------------------------------------------------------- higher partial

with tab_high:
    c1, c2 = st.columns(2)
    with c2:
        vars_text = st.text_input("משתנים", "x, y", key="h_vars")
        f_text = math_input("f =", "x^2 e^(-6y) + cos(x^6 - 7x^3 + 2x + e)", key="h_f")
    with c1:
        order_text = st.text_input(
            "סדר הגזירה (משמאל לימין)", "xxyyx", key="h_order",
            help="f_xxyyx: גוזרים קודם לפי x, שוב לפי x, אחר כך פעמיים לפי y ולבסוף לפי x.",
        )
        point_text = st.text_input("הצבה בנקודה (אופציונלי)", "", key="h_point")
    variables = parse_symbols_or_stop(vars_text)
    f = parse_or_stop(f_text, variables)
    order = parse_order(order_text, variables)
    hp = higher_partial(f, order)

    st.latex(rf"{subscript(order)} = {leibniz(order)} = {sp.latex(hp.result)}")
    if hp.smart_order != hp.order:
        st.markdown(
            "**טיפ (משפט שוורץ):** כשהנגזרות רציפות, סדר הגזירה לא משנה. "
            f"כדאי לגזור בסדר ${subscript(hp.smart_order)}$ — כך הביטויים בדרך הכי קצרים:"
        )
        steps = hp.smart_steps
    else:
        st.markdown("**השלבים:**")
        steps = hp.steps
    done: list[sp.Symbol] = []
    for v, expr in steps:
        done.append(v)
        st.latex(rf"{subscript(done)} = {sp.latex(expr)}")
    if point_text.strip():
        point = parse_vector_or_stop(point_text, length=len(variables))
        st.latex(rf"{subscript(order)}{latex_vector(point)} = {sp.latex(at(hp.result, variables, point))}")

# ---------------------------------------------------------------- Schwarz

with tab_schwarz:
    st.markdown(
        "**משפט שוורץ:** אם $f_{xy}$ ו-$f_{yx}$ קיימות ורציפות בסביבת נקודה, הן שוות בה. "
        "כאן מחשבים את שתיהן במפורש."
    )
    c1, c2 = st.columns(2)
    with c2:
        s_vars_text = st.text_input("משתנים", "x, y", key="s_vars")
        s_f_text = math_input("f =", "x^3y^2 - 4y^6/x^3", key="s_f")
    s_vars = parse_symbols_or_stop(s_vars_text)
    s_f = parse_or_stop(s_f_text, s_vars)
    with c1:
        pair = st.multiselect(
            "זוג משתנים", [v.name for v in s_vars], default=[v.name for v in s_vars[:2]], max_selections=2, key="s_pair"
        )
    if len(pair) != 2:
        st.info("בחרו שני משתנים.")
    else:
        u, v = (next(s for s in s_vars if s.name == n) for n in pair)
        fu, fv = sp.simplify(sp.diff(s_f, u)), sp.simplify(sp.diff(s_f, v))
        fuv, fvu = sp.simplify(sp.diff(fu, v)), sp.simplify(sp.diff(fv, u))
        st.latex(rf"f_{{{sp.latex(u)}}} = {sp.latex(fu)}, \qquad f_{{{sp.latex(v)}}} = {sp.latex(fv)}")
        st.latex(rf"f_{{{sp.latex(u)}{sp.latex(v)}}} = (f_{{{sp.latex(u)}}})_{{{sp.latex(v)}}} = {sp.latex(fuv)}")
        st.latex(rf"f_{{{sp.latex(v)}{sp.latex(u)}}} = (f_{{{sp.latex(v)}}})_{{{sp.latex(u)}}} = {sp.latex(fvu)}")
        if sp.simplify(fuv - fvu) == 0:
            st.success(f"f_{u.name}{v.name} = f_{v.name}{u.name} ✅ (בכל נקודה שבה הן מוגדרות)")
        else:
            st.warning("SymPy לא הצליח להראות שהנגזרות המעורבות שוות. בדקו את רציפותן.")

# ---------------------------------------------------------------- Taylor

TAYLOR_EXAMPLES = {
    "sin x·cos(x+y) − e^(x+y) − ln(1−x+y²) ב-(0,0)": ("x, y", "sin(x) cos(x + y) - e^(x+y) - ln(1 - x + y^2)", "0, 0"),
    "sin(x·e^y) ב-(π/2, 0)": ("x, y", "sin(x e^y)", "pi/2, 0"),
    "e^(x+2y+3z) / (1 − xz) ב-(0,0,0)": ("x, y, z", "e^(x+2y+3z)/(1 - xz)", "0, 0, 0"),
}


def multi_index_name(alpha, variables) -> str:
    """(1, 0, 1) -> f_{xz}"""
    letters = "".join(v.name * m for v, m in zip(variables, alpha))
    return "f" if not letters else f"f_{{{letters}}}"


with tab_taylor:
    st.markdown(
        r"$P_n(x) = \sum_{|\alpha| \le n} \frac{\partial^\alpha f(a)}{\alpha!}\,(x-a)^\alpha$ — "
        r"בשני משתנים: $\sum_{k=0}^{n} \frac{1}{k!} \sum_{i=0}^{k} \binom{k}{i} "
        r"\frac{\partial^k f}{\partial x^i \partial y^{k-i}}(a,b)\,(x-a)^i (y-b)^{k-i}$"
    )
    c1, c2 = st.columns(2)
    with c2:
        t_example = st.selectbox("דוגמה", list(TAYLOR_EXAMPLES), key="t_example")
        ex_v, ex_f, ex_p = TAYLOR_EXAMPLES[t_example]
        t_vars_text = st.text_input("משתנים", ex_v, key=f"t_v_{t_example}")
        t_f_text = math_input("f =", ex_f, key=f"t_f_{t_example}")
        t_point_text = st.text_input("נקודת הפיתוח", ex_p, key=f"t_p_{t_example}")
    with c1:
        n = st.slider("סדר n", 1, 5, 2, key="t_n")
        half = st.slider("חלון לגרף (±)", 0.1, 3.0, 1.0, 0.1, key="t_half")
    tvars = parse_symbols_or_stop(t_vars_text)
    t_f = parse_or_stop(t_f_text, tvars)
    point = parse_vector_or_stop(t_point_text, length=len(tvars))
    tay = taylor(t_f, tvars, point, n)

    pt = latex_vector(point)
    names = ", ".join(v.name for v in tvars)
    st.latex(rf"f{pt} = {sp.latex(tay.degree_terms[0])}, \qquad \nabla f{pt} = " + latex_vector(tay.gradient_at))
    if n >= 2:
        st.latex(rf"H_f{pt} = " + sp.latex(tay.hessian_at, mat_delim="("))
    for k, term in enumerate(tay.degree_terms):
        if term != 0:
            st.latex(rf"\text{{order }} {k}: \quad {sp.latex(term)}")
    st.latex(rf"P_{n}({names}) = {sp.latex(tay.polynomial)}")
    if n == 2:
        st.caption("בסדר 2: P₂ = f(a) + ∇f(a)·h + ½ hᵀ H_f(a) h, כאשר h = x − a.")

    with st.expander("קריאת נגזרות מתוך המקדמים"):
        st.markdown(
            "המקדם של $(x-a)^\\alpha$ בפולינום הוא $\\frac{\\partial^\\alpha f(a)}{\\alpha!}$, ולכן "
            "$\\partial^\\alpha f(a) = \\text{coefficient} \\cdot \\alpha!$. "
            "למשל המקדם של $xz$ שווה ל-$f_{xz}(0)$, והמקדם של $y^2$ שווה ל-$\\frac{1}{2} f_{yy}(0)$."
        )
        rows = [
            rf"{multi_index_name(alpha, tvars)}{pt} = {sp.latex(value)}"
            for alpha, value in tay.derivatives.items()
            if sum(alpha) >= 1
        ]
        for i in range(0, len(rows), 3):
            st.latex(r", \qquad ".join(rows[i:i + 3]))

    if len(tvars) == 2:
        af, bf = (float(c) for c in point)
        xs, ys, GX, GY = make_grid(half, 60, center=(af, bf))
        Zf = evaluate(t_f, tvars, GX, GY)
        Zp = evaluate(tay.polynomial, tvars, GX, GY)
        col_s, col_e = st.columns(2)
        with col_s:
            st.markdown("**f (צבעוני) מול P_n (אדום)**")
            fig = go.Figure([
                go.Surface(x=GX, y=GY, z=Zf, colorscale="Viridis", opacity=0.85, showscale=False, name="f"),
                go.Surface(x=GX, y=GY, z=Zp, colorscale=[[0, "crimson"], [1, "crimson"]], opacity=0.45,
                           showscale=False, name=f"P_{n}"),
            ])
            st.plotly_chart(scene_3d(fig, height=480), width="stretch")
        with col_e:
            st.markdown("**השגיאה |f − Pₙ| כפונקציה של המרחק מהנקודה**")
            dist = np.logspace(np.log10(half), -3, 60)
            theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            R, TH = np.meshgrid(dist, theta)
            PX, PY = af + R * np.cos(TH), bf + R * np.sin(TH)
            err = np.nanmax(np.abs(evaluate(t_f, tvars, PX, PY) - evaluate(tay.polynomial, tvars, PX, PY)), axis=0)
            fig = go.Figure(go.Scatter(x=dist, y=err, mode="lines+markers", name="max |f − Pₙ|"))
            positive = err[(err > 1e-14) & np.isfinite(err)]
            if positive.size:
                ref = positive[0] * (dist / dist[0]) ** (n + 1)
                fig.add_trace(go.Scatter(x=dist, y=ref, mode="lines", line=dict(dash="dash"), name=f"r^{n + 1} (להשוואה)"))
            fig.update_layout(
                height=480, xaxis=dict(title="r", type="log"), yaxis=dict(title="שגיאה", type="log"),
                margin=dict(l=20, r=20, t=20, b=20), legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig, width="stretch")
            st.caption(f"השארית היא o(‖h‖ⁿ): בסקאלה לוגריתמית השגיאה מקבילה בערך לקו r^{n + 1}.")
    else:
        st.caption("הגרפים מוצגים רק עבור שני משתנים.")
