import numpy as np
import plotly.graph_objects as go
import sympy as sp
import streamlit as st

from multi_var_func_analysis.core.extrema import (
    CriticalAnalysis,
    CriticalPoint,
    Definiteness,
    Kind,
    QuadraticForm,
    classify_form,
    critical_points,
    form_matrix,
)
from multi_var_func_analysis.core.parsing import ParseError, parse_expression, parse_symbols
from multi_var_func_analysis.core.plotting import evaluate, make_grid
from multi_var_func_analysis.core.ui import (
    latex_vector,
    math_input,
    parse_or_stop,
    parse_symbols_or_stop,
    shared_worker,
)
from multi_var_func_analysis.core.worker import ComputationTimeout

TIMEOUT_SECONDS = 40

KIND_TEXT = {
    Kind.MIN: ":green[**מינימום מקומי**]",
    Kind.MAX: ":red[**מקסימום מקומי**]",
    Kind.SADDLE: ":orange[**אוכף — אין קיצון**]",
    Kind.LIKELY_MIN: ":green[**כנראה מינימום מקומי**] (דרושה הוכחה)",
    Kind.LIKELY_MAX: ":red[**כנראה מקסימום מקומי**] (דרושה הוכחה)",
    Kind.LIKELY_SADDLE: ":orange[**כנראה אוכף**] (דרושה הוכחה)",
    Kind.UNKNOWN: ":gray[**לא הוכרע**]",
}
KIND_COLOR = {
    Kind.MIN: "green", Kind.LIKELY_MIN: "green", Kind.MAX: "red", Kind.LIKELY_MAX: "red",
    Kind.SADDLE: "orange", Kind.LIKELY_SADDLE: "orange", Kind.UNKNOWN: "gray",
}
DEF_TEXT = {
    Definiteness.POSITIVE: "חיובית (מוגדרת חיובית)",
    Definiteness.NEGATIVE: "שלילית (מוגדרת שלילית)",
    Definiteness.INDEFINITE: "מעורבת (מקבלת ערכים חיוביים ושליליים)",
    Definiteness.POS_SEMI: "אי-שלילית ומנוונת (חצי-מוגדרת חיובית)",
    Definiteness.NEG_SEMI: "אי-חיובית ומנוונת (חצי-מוגדרת שלילית)",
    Definiteness.ZERO: "תבנית האפס",
    Definiteness.UNKNOWN: "לא ידוע (תלוי בפרמטרים)",
}

EXAMPLES = {
    "(x−1)² − 2y²": ("x, y", "(x-1)^2 - 2y^2", ""),
    "x⁴ + y⁴ − 2x² + 4xy − 2y²": ("x, y", "x^4 + y^4 - 2x^2 + 4xy - 2y^2", ""),
    "xy·√(1 − x²/a² − y²/b²)": ("x, y", "xy sqrt(1 - x^2/a^2 - y^2/b^2)", "a, b"),
    "2x⁴ + y⁴ − x² − 2y²": ("x, y", "2x^4 + y^4 - x^2 - 2y^2", ""),
    "x³ + y² + z² + 12xy + 2z": ("x, y, z", "x^3 + y^2 + z^2 + 12xy + 2z", ""),
    "(y − x²)(y − 2x²) (מבחן מנוון)": ("x, y", "(y - x^2)(y - 2x^2)", ""),
    "x⁴ + y⁴ (הסיאן אפס)": ("x, y", "x^4 + y^4", ""),
}

st.title("נקודות קריטיות ותבניות ריבועיות")
tab_crit, tab_form = st.tabs(["נקודות קריטיות", "תבניות ריבועיות"])


def form_explanation(form: QuadraticForm, n: int) -> None:
    minors = ", ".join(f"D_{k + 1} = {sp.latex(d)}" for k, d in enumerate(form.minors))
    st.latex(minors)
    if form.by_sylvester:
        if form.definiteness is Definiteness.POSITIVE:
            st.markdown("כל המינורים הראשיים חיוביים, ולכן לפי **סילבסטר** התבנית חיובית.")
        elif form.definiteness is Definiteness.NEGATIVE:
            st.markdown("סימני המינורים מתחלפים ($D_1 < 0$, $D_2 > 0$, ...), ולכן לפי **סילבסטר** התבנית שלילית.")
        else:
            st.markdown("המטריצה הפיכה ($D_n \\ne 0$) אבל לא חיובית ולא שלילית — התבנית **מעורבת**.")
    else:
        if form.eigenvalues is not None:
            st.latex(r"\text{eigenvalues: } " + ", ".join(sp.latex(e) for e in form.eigenvalues))
        st.markdown(f"המטריצה סינגולרית או שהסימנים לא הוכרעו; לפי הערכים העצמיים התבנית **{DEF_TEXT[form.definiteness]}**.")


def point_block(cp: CriticalPoint, variables, n: int) -> None:
    st.markdown(f"**הנקודה ${latex_vector(cp.point)}$**, $f = {sp.latex(cp.value)}$ — " + KIND_TEXT[cp.kind])
    H = cp.hessian
    st.latex(r"H_f = " + sp.latex(H, mat_delim="("))
    if n == 2:
        delta = sp.simplify(H[0, 0] * H[1, 1] - H[0, 1] ** 2)
        st.latex(rf"\Delta = f_{{xx}} f_{{yy}} - f_{{xy}}^2 = {sp.latex(delta)}, \qquad f_{{xx}} = {sp.latex(H[0, 0])}")
        if cp.form.definiteness is Definiteness.POSITIVE:
            st.markdown("$\\Delta > 0$ ו-$f_{xx} > 0$, ולכן **מינימום מקומי**.")
        elif cp.form.definiteness is Definiteness.NEGATIVE:
            st.markdown("$\\Delta > 0$ ו-$f_{xx} < 0$, ולכן **מקסימום מקומי**.")
        elif cp.form.definiteness is Definiteness.INDEFINITE and delta != 0:
            st.markdown("$\\Delta < 0$, ולכן **אין קיצון** (אוכף).")
    else:
        form_explanation(cp.form, n)
    if cp.form.definiteness in (Definiteness.POS_SEMI, Definiteness.NEG_SEMI, Definiteness.ZERO):
        st.markdown(
            "**המבחן לא מכריע** ($\\det H = 0$). בודקים את הסימן של $f(p + t\\,d) - f(p)$ לאורך ישרים דרך הנקודה:"
        )
        for w in cp.lines:
            st.latex(rf"d = {latex_vector(w.direction)}: \quad f(p + t\,d) - f(p) = {sp.latex(w.leading)} + \dots")
        if cp.kind is Kind.SADDLE:
            st.markdown(
                "יש ישר שלאורכו $f - f(p)$ מחליפה סימן (חזקה אי-זוגית), או שני ישרים עם סימנים מנוגדים — "
                "בכל סביבה יש נקודות שבהן $f > f(p)$ ונקודות שבהן $f < f(p)$, ולכן **אין קיצון**. ∎"
            )
        elif cp.kind is Kind.LIKELY_SADDLE:
            q = ", ".join(f"{c:.4f}" for c in cp.numeric_example)
            st.markdown(
                "לאורך כל הישרים הסימן זהה, **אבל** חיפוש מספרי מצא נקודה קרובה עם הסימן ההפוך: "
                f"$({q})$. לכן כנראה אין קיצון — הישרים לא מספיקים; נסו עקומה (למשל פרבולה) דרך הנקודה."
            )
        elif cp.kind in (Kind.LIKELY_MIN, Kind.LIKELY_MAX):
            st.markdown(
                "לאורך כל הישרים שנבדקו הסימן זהה, וגם בדיקה מספרית בסביבה לא מצאה סימן הפוך. "
                "**זה לא הוכחה** — יש להראות ישירות ש-$f(x) - f(p)$ שומרת סימן בסביבה."
            )


@st.cache_data(show_spinner=False)
def solve(vars_text: str, f_text: str, params_text: str) -> CriticalAnalysis:
    variables = parse_symbols(vars_text)
    params = parse_symbols(params_text, positive=True) if params_text.strip() else ()
    f = parse_expression(f_text, variables, params)
    return shared_worker().run(critical_points, f, variables, timeout=TIMEOUT_SECONDS)


with tab_crit:
    col_in, col_out = st.columns([1, 2])
    with col_in:
        example = st.selectbox("דוגמה", list(EXAMPLES))
        ex_v, ex_f, ex_p = EXAMPLES[example]
        vars_text = st.text_input("משתנים", ex_v, key=f"e_v_{example}")
        f_text = math_input("f =", ex_f, key=f"e_f_{example}")
        params_text = st.text_input("פרמטרים חיוביים (אופציונלי)", ex_p, key=f"e_p_{example}")
    variables = parse_symbols_or_stop(vars_text)
    params = parse_symbols_or_stop(params_text, positive=True)
    f = parse_or_stop(f_text, variables, params)
    n = len(variables)
    try:
        with st.spinner("פותר את ∇f = 0..."):
            an = solve(vars_text, f_text, params_text)
    except ComputationTimeout:
        st.error(f"הפתרון לקח יותר מ-{TIMEOUT_SECONDS} שניות והופסק.")
        st.stop()
    except ParseError as exc:
        st.error(str(exc))
        st.stop()

    with col_out:
        st.markdown("#### שלב 1 — נקודות קריטיות: $\\nabla f = 0$")
        for v, g in zip(variables, an.gradient):
            st.latex(rf"f_{{{sp.latex(v)}}} = {sp.latex(g)} = 0")
        if not an.complete:
            st.warning("SymPy לא הצליח לפתור את המערכת.")
        elif not an.points and not an.families:
            st.info("לא נמצאו נקודות קריטיות ממשיות בתחום.")
        for fam in an.families:
            eqs = ", ".join(f"{sp.latex(k)} = {sp.latex(v)}" for k, v in fam.items())
            st.markdown(
                f"קבוצה שלמה של נקודות קריטיות: ${eqs}$. "
                "במקרה כזה ה-Hessian סינגולרי לאורכה, ויש לבדוק ישירות (למשל אם $f \\ge f(p)$)."
            )
        if an.points:
            st.markdown("#### שלב 2 — סיווג בעזרת מטריצת ההסיאן")
            if n == 2:
                st.caption("לפי המשפט: Δ > 0 ו-f_xx > 0 — מינימום; Δ > 0 ו-f_xx < 0 — מקסימום; Δ < 0 — אין קיצון; Δ = 0 — לא מכריע.")
            else:
                st.caption("לפי סילבסטר: כל המינורים חיוביים — מינימום; סימנים מתחלפים מ-D₁ < 0 — מקסימום; הפיכה ואחרת — אוכף.")
            for cp in an.points:
                with st.container(border=True):
                    point_block(cp, variables, n)

    if n == 2 and not params and an.points:
        pts = np.array([[float(c) for c in cp.point] for cp in an.points])
        half = float(max(1.5, np.abs(pts).max() * 1.6))
        xs, ys, X, Y = make_grid(half, 200)
        Z = evaluate(f, variables, X, Y)
        fig = go.Figure(go.Contour(
            x=xs, y=ys, z=Z, colorscale="Viridis", ncontours=30, showscale=False,
            contours=dict(coloring="heatmap", showlines=True), opacity=0.8, name="f",
        ))
        for kind in {cp.kind for cp in an.points}:
            sel = [cp for cp in an.points if cp.kind is kind]
            fig.add_trace(go.Scatter(
                x=[float(cp.point[0]) for cp in sel], y=[float(cp.point[1]) for cp in sel], mode="markers",
                marker=dict(size=13, color=KIND_COLOR[kind], line=dict(color="white", width=2)),
                name=kind.value, text=[f"f = {float(cp.value):.4g}" for cp in sel],
            ))
        fig.update_layout(
            height=560, xaxis=dict(scaleanchor="y", scaleratio=1, title=variables[0].name),
            yaxis=dict(title=variables[1].name), margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", y=-0.12),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("סביב מינימום/מקסימום קווי הגובה הם אליפסות סגורות; באוכף הם נחתכים (צורת X).")

with tab_form:
    st.markdown("הקלידו תבנית ריבועית $\\Phi(h)$ — פולינום הומוגני ממעלה 2.")
    c1, c2 = st.columns(2)
    with c2:
        h_text = st.text_input("משתנים", "h1, h2, h3", key="q_vars")
    with c1:
        phi_text = math_input("Φ =", "2h1^2 + 2h1 h2 + 2h2^2 + 2h2 h3 + 2h3^2", key="q_phi")
    hs = parse_symbols_or_stop(h_text)
    phi = parse_or_stop(phi_text, hs)
    poly = sp.Poly(phi, *hs) if phi.is_polynomial(*hs) else None
    if poly is None or not poly.is_homogeneous or poly.total_degree() != 2:
        st.error("Φ חייבת להיות פולינום הומוגני ממעלה 2 (כל איבר מהצורה c·hᵢhⱼ).")
        st.stop()
    A = form_matrix(phi, hs)
    form = classify_form(A)
    st.latex(r"\Phi(h) = h^T A h, \qquad A = " + sp.latex(A, mat_delim="("))
    form_explanation(form, len(hs))
    st.markdown(f"**מסקנה:** התבנית {DEF_TEXT[form.definiteness]}.")
    try:
        eig = [complex(e).real for e in sp.Matrix(A).evalf().eigenvals(multiple=True)]
        st.caption("ערכים עצמיים (מקורב): " + ", ".join(f"{e:.4g}" for e in sorted(eig)))
    except Exception:
        pass
