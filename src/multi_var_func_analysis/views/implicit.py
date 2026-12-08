import sympy as sp
import streamlit as st

from multi_var_func_analysis.core.implicit import (
    ImplicitAnalysis,
    InverseAnalysis,
    implicit_analysis,
    inverse_analysis,
    solvable_for_each,
)
from multi_var_func_analysis.core.parsing import ParseError, parse_equation, parse_symbols, parse_vector
from multi_var_func_analysis.core.ui import (
    latex_vector,
    parse_lines_or_stop,
    parse_symbols_or_stop,
    parse_vector_or_stop,
    shared_worker,
)
from multi_var_func_analysis.core.worker import ComputationTimeout

TIMEOUT_SECONDS = 40

IMPLICIT_EXAMPLES = {
    "y² + xy + z² − e^z = 4 ב-(0, e, 2)": ("x, y, z", "y^2 + xy + z^2 - e^z - 4 = 0", "z", "0, e, 2"),
    "xz + y·ln z + x² = 0 ב-(−2, 0, 2)": ("x, y, z", "xz + y ln(z) + x^2 = 0", "z", "-2, 0, 2"),
    "sin x + sinh y + 1 = 0 (בכל נקודה)": ("x, y", "sin(x) + sinh(y) + 1 = 0", "y", ""),
    "מערכת: x+y+z = 2, x²+y² = z²/2": ("x, y, z", "x + y + z = 2\nx^2 + y^2 = z^2/2", "x, y", "1, -1, 2"),
    "מערכת: u+v = x+y, y·sin u = x·sin v": ("x, y, u, v", "u + v = x + y\ny sin(u) = x sin(v)", "u, v", "pi/6, pi/6, pi/6, pi/6"),
    "x² + y⁵ + cos z − 1 − √(1−z⁴) = 0 ב-(−1, 0, 0)": ("x, y, z", "x^2 + y^5 + cos(z) - 1 - sqrt(1 - z^4) = 0", "x", "-1, 0, 0"),
}
INVERSE_EXAMPLES = {
    "קואורדינטות קוטביות (θ, r)": ("theta, r", "r cos(theta)\nr sin(theta)", "pi/4, 1", "x, y"),
    "(eˣ cos y, eˣ sin y)": ("x, y", "e^x cos(y)\ne^x sin(y)", "0, 0", "u, v"),
    "(x/(x²+y²), y/(x²+y²))": ("x, y", "x/(x^2+y^2)\ny/(x^2+y^2)", "1, 1", "u, v"),
}

st.title("פונקציה סתומה ופונקציה הפוכה")
tab_imp, tab_inv = st.tabs(["פונקציה סתומה", "פונקציה הפוכה"])


def dname(y, xs) -> str:
    """∂y/∂x as LaTeX."""
    if len(xs) == 1:
        return rf"\frac{{\partial {sp.latex(y)}}}{{\partial {sp.latex(xs[0])}}}"
    if xs[0] == xs[1]:
        return rf"\frac{{\partial^2 {sp.latex(y)}}}{{\partial {sp.latex(xs[0])}^2}}"
    return rf"\frac{{\partial^2 {sp.latex(y)}}}{{\partial {sp.latex(xs[0])}\,\partial {sp.latex(xs[1])}}}"


@st.cache_data(show_spinner=False)
def solve_implicit(vars_text, eq_text, dep_text, point_text, second) -> ImplicitAnalysis:
    variables = parse_symbols(vars_text)
    eqs = [parse_equation(line, variables) for line in eq_text.splitlines() if line.strip()]
    dep = parse_symbols(dep_text)
    point = parse_vector(point_text, length=len(variables)) if point_text.strip() else None
    return shared_worker().run(implicit_analysis, eqs, variables, dep, point, second, timeout=TIMEOUT_SECONDS)


@st.cache_data(show_spinner=False)
def solve_inverse(vars_text, comp_text, point_text, new_text) -> InverseAnalysis:
    variables = parse_symbols(vars_text)
    comps = [parse_equation(line, variables) for line in comp_text.splitlines() if line.strip()]
    point = parse_vector(point_text, length=len(variables)) if point_text.strip() else None
    new = parse_symbols(new_text) if new_text.strip() else ()
    return shared_worker().run(inverse_analysis, comps, variables, point, new, timeout=TIMEOUT_SECONDS)


def run(fn, *args):
    try:
        with st.spinner("מחשב..."):
            return fn(*args)
    except ComputationTimeout:
        st.error(f"החישוב לקח יותר מ-{TIMEOUT_SECONDS} שניות והופסק.")
    except (ParseError, ValueError) as exc:
        st.error(str(exc))
    return None


# ---------------------------------------------------------------- implicit

with tab_imp:
    st.markdown(
        "**משפט הפונקציה הסתומה:** אם $F(P) = 0$, F גזירה ברציפות, ו-$\\det \\frac{\\partial F}{\\partial y}(P) \\ne 0$, "
        "אז בסביבת P המשתנים y הם פונקציות גזירות של שאר המשתנים."
    )
    col_in, col_out = st.columns([1, 2])
    with col_in:
        example = st.selectbox("דוגמה", list(IMPLICIT_EXAMPLES))
        ex_v, ex_e, ex_d, ex_p = IMPLICIT_EXAMPLES[example]
        vars_text = st.text_input("משתנים", ex_v, key=f"i_v_{example}")
        eq_text = st.text_area("משוואות (אחת בכל שורה)", ex_e, key=f"i_e_{example}")
        dep_text = st.text_input("משתנים תלויים (לפתור עבורם)", ex_d, key=f"i_d_{example}")
        point_text = st.text_input("נקודה P (ריק: ניתוח כללי)", ex_p, key=f"i_p_{example}")
        second = st.checkbox("גם נגזרות מסדר שני", value=True, key=f"i_s_{example}")
    variables = parse_symbols_or_stop(vars_text)
    eqs = parse_lines_or_stop(eq_text, variables, what="משוואה")
    dep = parse_symbols_or_stop(dep_text)
    if not set(dep) <= set(variables):
        st.error("המשתנים התלויים חייבים להיות מתוך רשימת המשתנים.")
        st.stop()
    point = parse_vector_or_stop(point_text, length=len(variables)) if point_text.strip() else None

    with col_out:
        an = run(solve_implicit, vars_text, eq_text, dep_text, point_text, second)
        if an is not None:
            k = len(dep)
            fy = rf"\frac{{\partial F}}{{\partial ({', '.join(sp.latex(d) for d in dep)})}}" if k > 1 else rf"F_{{{sp.latex(dep[0])}}}"
            if point is None:
                st.markdown("#### ניתוח כללי")
                st.latex(rf"{fy} = " + sp.latex(an.jacobian_dep, mat_delim="(") + (
                    rf", \qquad \det = {sp.latex(an.det_symbolic)}" if k > 1 else ""))
                if an.det_nonzero_everywhere:
                    st.success(
                        "הדטרמיננטה שונה מאפס **בכל** נקודה, ולכן בסביבת כל נקודה על המשטח "
                        f"המשוואות מגדירות את {', '.join(d.name for d in dep)} כפונקציה גזירה. ✅"
                    )
                else:
                    st.info("לא ניתן להראות שהדטרמיננטה שונה מאפס בכל מקום. הזינו נקודה ספציפית.")
            else:
                st.markdown("#### שלב 1 — הנקודה על המשטח")
                for eq, r in zip(eqs, an.residuals):
                    st.latex(rf"F(P) = {sp.latex(eq)}\Big|_P = {sp.latex(r)}" + (r"\ \checkmark" if r == 0 else ""))
                if any(r != 0 for r in an.residuals):
                    st.error("הנקודה לא מקיימת את המשוואות, ולכן המשפט לא רלוונטי בה.")
                else:
                    st.markdown("#### שלב 2 — התנאי של המשפט")
                    st.latex(rf"{fy}(P) = " + sp.latex(an.jacobian_dep_at, mat_delim="(")
                             + (rf", \qquad \det = {sp.latex(an.determinant)}" if k > 1 else ""))
                    if an.applies:
                        st.success(
                            f"{'הדטרמיננטה' if k > 1 else 'הנגזרת'} שונה מאפס ⇒ בסביבת P "
                            f"{', '.join(d.name for d in dep)} = פונקציה גזירה של "
                            f"{', '.join(x.name for x in an.independent)}. ✅"
                        )
                    else:
                        st.warning("התנאי לא מתקיים — **המשפט לא חל** (זה לא אומר שאין פונקציה כזו, רק שהמשפט לא מבטיח).")
                    if len(eqs) == 1:
                        with st.expander("לאיזה משתנה אפשר לפתור? (לפי המשפט)", expanded=not an.applies):
                            for v, _, val, ok in solvable_for_each(eqs[0], variables, point):
                                st.markdown(f"{'✅' if ok else '❌'} $F_{{{sp.latex(v)}}}(P) = {sp.latex(val)}$ — "
                                            + (f"אפשר לבטא את {sp.latex(v)} כפונקציה של השאר" if ok else "המשפט לא חל"))
                    if an.applies:
                        st.markdown("#### שלב 3 — נגזרות (גזירה סתומה)")
                        if k == 1 and len(eqs) == 1:
                            y = dep[0]
                            for x in an.independent:
                                st.latex(rf"{dname(y, [x])} = -\frac{{F_{{{sp.latex(x)}}}}}{{F_{{{sp.latex(y)}}}}}")
                        else:
                            st.markdown("גוזרים את המשוואות לפי כל משתנה בלתי תלוי ופותרים מערכת לינארית בנגזרות:")
                        for (y, x), val in an.first.items():
                            general = an.general_first.get((y, x))
                            extra = rf" = {sp.latex(general)}" if general is not None and len(sp.latex(general)) < 120 else ""
                            st.latex(rf"{dname(y, [x])}{extra}\Big|_P = {sp.latex(val)}")
                        if an.second:
                            st.markdown("**מסדר שני** (גוזרים פעם נוספת ומציבים את הנגזרות הראשונות):")
                            for (y, x1, x2), val in an.second.items():
                                st.latex(rf"{dname(y, [x1, x2])}\Big|_P = {sp.latex(val)}")

# ---------------------------------------------------------------- inverse

with tab_inv:
    st.markdown(
        "**משפט הפונקציה ההפוכה:** אם $\\det J_F(p) \\ne 0$ אז F הפיכה מקומית בסביבת p, "
        "וההפוכה גזירה עם $J_{F^{-1}}(F(p)) = J_F(p)^{-1}$."
    )
    col_in, col_out = st.columns([1, 2])
    with col_in:
        example = st.selectbox("דוגמה", list(INVERSE_EXAMPLES), key="inv_example")
        ex_v, ex_c, ex_p, ex_n = INVERSE_EXAMPLES[example]
        vars_text = st.text_input("משתנים", ex_v, key=f"v_v_{example}")
        comp_text = st.text_area("F (רכיב בכל שורה)", ex_c, key=f"v_c_{example}")
        point_text = st.text_input("נקודה p (אופציונלי)", ex_p, key=f"v_p_{example}")
        new_text = st.text_input("שמות למשתני התמונה (לחישוב ההפוכה במפורש)", ex_n, key=f"v_n_{example}")
    variables = parse_symbols_or_stop(vars_text)
    comps = parse_lines_or_stop(comp_text, variables, what="רכיב")
    if new_text.strip():
        new = parse_symbols_or_stop(new_text)
        if set(new) & set(variables):
            st.error("שמות משתני התמונה חייבים להיות שונים משמות המשתנים.")
            st.stop()
    if point_text.strip():
        parse_vector_or_stop(point_text, length=len(variables))

    with col_out:
        inv = run(solve_inverse, vars_text, comp_text, point_text, new_text)
        if inv is not None:
            names = ", ".join(sp.latex(v) for v in variables)
            st.latex(rf"J_F({names}) = " + sp.latex(inv.jacobian, mat_delim="(")
                     + rf", \qquad \det J_F = {sp.latex(inv.det)}")
            if inv.det_nonzero_everywhere:
                st.success("det J_F ≠ 0 בכל נקודה ⇒ F הפיכה **מקומית** בסביבת כל נקודה.")
                st.caption(
                    "זה לא מבטיח הפיכות גלובלית! למשל (eˣ cos y, eˣ sin y) מחזורית ב-y "
                    "(f(x, y) = f(x, y + 2π)), ולכן אינה חח\"ע."
                )
            if inv.inverse_jacobian is not None:
                st.latex(r"J_F^{-1} = " + sp.latex(inv.inverse_jacobian, mat_delim="("))
            if inv.point is not None:
                st.markdown(f"**בנקודה** $p = {latex_vector(inv.point)}$, $F(p) = {latex_vector(inv.image)}$:")
                st.latex(rf"\det J_F(p) = {sp.latex(inv.det_at)}")
                if inv.inverse_jacobian_at is not None:
                    st.latex(r"J_{F^{-1}}\big(F(p)\big) = J_F(p)^{-1} = " + sp.latex(inv.inverse_jacobian_at, mat_delim="("))
                else:
                    st.warning("det J_F(p) = 0 — המשפט לא חל בנקודה.")
            if inv.new_variables:
                st.markdown("#### ההפוכה במפורש")
                new_names = ", ".join(sp.latex(w) for w in inv.new_variables)
                if not inv.explicit:
                    st.info("SymPy לא מצא נוסחה מפורשת להפוכה (זה לא נדרש כדי לחשב את הנגזרות שלה).")
                else:
                    for sol in inv.explicit:
                        st.latex(rf"F^{{-1}}({new_names}) = " + latex_vector(sol))
                    if len(inv.explicit) > 1:
                        st.caption("יש כמה ענפים; הזינו נקודה p כדי לבחור את הענף של ההפוכה המקומית סביבה.")
                if inv.inverse_jacobian_new is not None:
                    st.markdown("הנגזרות של ההפוכה, במשתני התמונה (כל שורה — גרדיאנט של רכיב של $F^{-1}$):")
                    st.latex(rf"J_{{F^{{-1}}}}({new_names}) = " + sp.latex(inv.inverse_jacobian_new, mat_delim="("))
                    for i, v in enumerate(variables):
                        row = ", ".join(
                            rf"{sp.latex(v)}_{{{sp.latex(w)}}} = {sp.latex(inv.inverse_jacobian_new[i, j])}"
                            for j, w in enumerate(inv.new_variables)
                        )
                        st.latex(row)
