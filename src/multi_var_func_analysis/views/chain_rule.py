import sympy as sp
import streamlit as st

from multi_var_func_analysis.core.calculus import at, chain_rule, composition_jacobian, jacobian
from multi_var_func_analysis.core.parsing import ParseError, parse_expression
from multi_var_func_analysis.core.ui import (
    SYNTAX_HELP,
    latex_vector,
    math_input,
    parse_or_stop,
    parse_symbols_or_stop,
    parse_vector_or_stop,
)

st.title("כלל השרשרת ומטריצת יעקובי")
tab_chain, tab_comp, tab_jac = st.tabs(["כלל השרשרת", "יעקוביאן של הרכבה", "מטריצת יעקובי ויעקוביאן"])


def components_or_stop(text: str, variables) -> list[sp.Expr]:
    """One component per line."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        st.error("לא הוקלדו רכיבים")
        st.stop()
    out = []
    for i, line in enumerate(lines, 1):
        try:
            out.append(parse_expression(line, variables))
        except ParseError as exc:
            st.error(f"רכיב {i}: {exc}")
            st.caption(SYNTAX_HELP)
            st.stop()
    return out


def matrix_ltx(m: sp.Matrix) -> str:
    return sp.latex(m, mat_delim="(")


# ---------------------------------------------------------------- chain rule

with tab_chain:
    st.markdown(
        "$w = f(x_1, \\dots, x_n)$ כאשר כל $x_i$ תלוי בפרמטרים. "
        "לפי כלל השרשרת $\\frac{\\partial w}{\\partial t} = \\sum_i \\frac{\\partial f}{\\partial x_i} \\cdot \\frac{\\partial x_i}{\\partial t}$."
    )
    c1, c2 = st.columns(2)
    with c2:
        outer_text = st.text_input("משתני f", "x, y, z", key="c_outer")
        f_text = math_input("w = f =", "ln(3x^2 - 2y + 4z^3)", key="c_f")
        params_text = st.text_input("פרמטרים", "t", key="c_params")
    outer = parse_symbols_or_stop(outer_text)
    params = parse_symbols_or_stop(params_text)
    if set(outer) & set(params):
        st.error("שמות הפרמטרים חייבים להיות שונים משמות משתני f.")
        st.stop()
    defaults = {"x": "t", "y": "t^(2/3)", "z": "1/sqrt(t)"}
    with c1:
        inner_texts = [
            math_input(f"{v.name} =", defaults.get(v.name, "t"), key=f"c_in_{v.name}") for v in outer
        ]
        t0_text = st.text_input("ערך הפרמטר להצבה (אופציונלי)", "1", key="c_t0")
    f = parse_or_stop(f_text, outer)
    inner = [parse_or_stop(tx, params) for tx in inner_texts]

    for res in chain_rule(f, outer, inner, params):
        t = res.parameter
        st.markdown(f"#### הנגזרת לפי ${t.name}$")
        terms = " + ".join(
            rf"\frac{{\partial f}}{{\partial {sp.latex(v)}}} \frac{{d {sp.latex(v)}}}{{d {sp.latex(t)}}}" for v, _, _ in res.terms
        )
        st.latex(rf"\frac{{\partial w}}{{\partial {sp.latex(t)}}} = " + terms)
        for v, df, dx in res.terms:
            st.latex(
                rf"\frac{{\partial f}}{{\partial {sp.latex(v)}}} = {sp.latex(df)}, \qquad "
                rf"\frac{{\partial {sp.latex(v)}}}{{\partial {sp.latex(t)}}} = {sp.latex(dx)}"
            )
        st.latex(rf"\frac{{\partial w}}{{\partial {sp.latex(t)}}} = {sp.latex(res.by_chain_rule)}")
        if res.agree:
            st.success("בדיקה: הצבה ישירה וגזירה נותנות את אותה תוצאה. ✅")
        else:
            st.warning(f"הצבה ישירה נותנת {res.direct}. SymPy לא הצליח להראות שהביטויים שווים.")
        if t0_text.strip() and len(params) == 1:
            t0 = parse_or_stop(t0_text, ())
            val = at(res.by_chain_rule, params, [t0])
            st.latex(rf"\left.\frac{{dw}}{{d{sp.latex(t)}}}\right|_{{{sp.latex(t)} = {sp.latex(t0)}}} = {sp.latex(val)}")

# ---------------------------------------------------------------- composition

with tab_comp:
    st.markdown("$J_{g\\circ f}(p) = J_g\\big(f(p)\\big) \\cdot J_f(p)$. כתבו את f ואת g באותם שמות משתנים, רכיב בכל שורה.")
    c1, c2 = st.columns(2)
    with c2:
        vars_text = st.text_input("משתנים", "x, y, z", key="j_vars")
        point_text = st.text_input("הנקודה p", "1, pi/4, 2", key="j_point")
        order = st.radio("ההרכבה", ["g∘f", "f∘g"], horizontal=True, key="j_order")
    with c1:
        f_rows = st.text_area("f (רכיב בכל שורה)", "x^2 sin(y)\nx/z\nz cos(y)", key="j_f")
        g_rows = st.text_area("g (רכיב בכל שורה)", "x^4 z^2\nx^2 ln(2y)\nxyz", key="j_g")
    variables = parse_symbols_or_stop(vars_text)
    point = parse_vector_or_stop(point_text, length=len(variables))
    f_comp, g_comp = components_or_stop(f_rows, variables), components_or_stop(g_rows, variables)
    inner, outer, inner_name, outer_name = (
        (f_comp, g_comp, "f", "g") if order == "g∘f" else (g_comp, f_comp, "g", "f")
    )
    try:
        cj = composition_jacobian(outer, inner, variables, point)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    p = latex_vector(point)
    st.latex(rf"{inner_name}(p) = " + latex_vector(cj.f_at))
    st.latex(rf"J_{{{inner_name}}} = " + matrix_ltx(jacobian(inner, variables)))
    st.latex(rf"J_{{{inner_name}}}{p} = " + matrix_ltx(cj.jf_at))
    st.latex(rf"J_{{{outer_name}}} = " + matrix_ltx(jacobian(outer, variables)))
    st.latex(rf"J_{{{outer_name}}}\big({inner_name}(p)\big) = " + matrix_ltx(cj.jg_at))
    st.latex(
        rf"J_{{{outer_name}\circ {inner_name}}}{p} = J_{{{outer_name}}}\big({inner_name}(p)\big) \cdot "
        rf"J_{{{inner_name}}}{p} = " + matrix_ltx(cj.product)
    )
    if cj.determinant is not None:
        st.latex(rf"\det J_{{{outer_name}\circ {inner_name}}}{p} = {sp.latex(cj.determinant)}")
    if (cj.product - cj.direct).applyfunc(sp.simplify) == sp.zeros(*cj.product.shape):
        st.success("בדיקה: גזירה ישירה של ההרכבה נותנת את אותה מטריצה. ✅")
    else:
        st.warning("גזירה ישירה של ההרכבה נתנה מטריצה אחרת:")
        st.latex(matrix_ltx(cj.direct))
    if any(v.has(sp.nan, sp.zoo) for v in cj.product):
        st.warning("חלק מהנגזרות לא מוגדרות בנקודה — בדקו שהנקודה (ו-f(p)) בתחום ההגדרה.")

# ---------------------------------------------------------------- single Jacobian

with tab_jac:
    c1, c2 = st.columns(2)
    with c2:
        vars_text = st.text_input("משתנים", "r, theta", key="s_vars")
        point_text = st.text_input("נקודה (אופציונלי)", "", key="s_point")
    with c1:
        rows = st.text_area("F (רכיב בכל שורה)", "r cos(theta)\nr sin(theta)", key="s_f")
    variables = parse_symbols_or_stop(vars_text)
    comps = components_or_stop(rows, variables)
    J = jacobian(comps, variables)
    st.latex(r"J_F = " + matrix_ltx(J))
    if J.is_square:
        det = sp.simplify(J.det())
        st.latex(rf"\det J_F = {sp.latex(det)}")
        st.caption("כאשר det J_F ≠ 0 בנקודה, לפי משפט הפונקציה ההפוכה F הפיכה מקומית בסביבתה.")
    if point_text.strip():
        point = parse_vector_or_stop(point_text, length=len(variables))
        Jp = at(J, variables, point)
        st.latex(r"J_F" + latex_vector(point) + " = " + matrix_ltx(Jp))
        if Jp.is_square:
            st.latex(r"\det J_F" + latex_vector(point) + f" = {sp.latex(sp.simplify(Jp.det()))}")
