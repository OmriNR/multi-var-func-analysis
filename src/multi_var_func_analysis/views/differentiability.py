import sympy as sp
import streamlit as st

from multi_var_func_analysis.core.differentiability import (
    P,
    Q,
    DiffAnalysis,
    DiffVerdict,
    OneSided,
    Stage,
    analyze_differentiability,
)
from multi_var_func_analysis.core.limits import LimitAnalysis, Verdict, X, Y
from multi_var_func_analysis.core.parsing import ParseError, parse_expression
from multi_var_func_analysis.core.ui import ltx, math_input, parse_or_stop, shared_worker
from multi_var_func_analysis.core.worker import ComputationTimeout

TIMEOUT_SECONDS = 40
MAX_LATEX = 220

EXAMPLES = {
    "(x³+y⁴)/(x²+y⁴)": ("(x^3+y^4)/(x^2+y^4)", "0", "0", "0"),
    "(x³−y²)/√(x²+y²)": ("(x^3-y^2)/sqrt(x^2+y^2)", "0", "0", "0"),
    "x·sin(y²/x), ו-0 כאשר x=0": ("x sin(y^2/x)", "0", "0", "0"),
    "xy/√(x²+y²)": ("xy/sqrt(x^2+y^2)", "0", "0", "0"),
    "(x²+y²)·sin(1/√(x²+y²))": ("(x^2+y^2) sin(1/sqrt(x^2+y^2))", "0", "0", "0"),
    "x³y/(x²+y²)": ("x^3y/(x^2+y^2)", "0", "0", "0"),
    "√|xy|": ("sqrt(|xy|)", "0", "0", ""),
    "|x| + |y|": ("|x| + |y|", "0", "0", ""),
    "x²·e^y + 3xy (פונקציה חלקה)": ("x^2 e^y + 3xy", "1", "0", ""),
}

st.title("דיפרנציאביליות בנקודה")
st.caption("בדיקה לפי ההגדרה, בסדר שבו כותבים פתרון: רציפות, נגזרות חלקיות, נגזרות כיווניות, ושארית.")

with st.sidebar:
    st.header("הפונקציה")
    example = st.selectbox("דוגמה", list(EXAMPLES))
    ex_f, ex_a, ex_b, ex_v = EXAMPLES[example]
    f_text = math_input("f(x, y) = (הנוסחה מחוץ לנקודה)", ex_f, key=f"d_f_{example}")
    c1, c2 = st.columns(2)
    with c2:
        a_text = st.text_input("a", ex_a, key=f"d_a_{example}")
    with c1:
        b_text = st.text_input("b", ex_b, key=f"d_b_{example}")
    v_text = st.text_input(
        "f(a, b) = (ריק: לפי הנוסחה)", ex_v, key=f"d_v_{example}",
        help="הערך בנקודה, וגם בכל מקום שבו הנוסחה לא מוגדרת (למשל על הישר x = 0 בדוגמה x·sin(y²/x)).",
    )

f = parse_or_stop(f_text, (X, Y))
a, b = parse_or_stop(a_text, ()), parse_or_stop(b_text, ())
value = parse_or_stop(v_text, ()) if v_text.strip() else None


@st.cache_data(show_spinner=False)
def solve(f_text: str, a_text: str, b_text: str, v_text: str) -> DiffAnalysis:
    f = parse_expression(f_text, (X, Y))
    a, b = parse_expression(a_text, ()), parse_expression(b_text, ())
    v = parse_expression(v_text, ()) if v_text.strip() else None
    return shared_worker().run(analyze_differentiability, f, a, b, v, timeout=TIMEOUT_SECONDS)


pt = rf"({ltx(a)},\, {ltx(b)})"
if value is not None:
    st.latex(
        rf"f(x,y) = \begin{{cases}} {sp.latex(f)} & (x,y) \ne {pt} \\ {ltx(value)} & (x,y) = {pt} \end{{cases}}"
    )
else:
    st.latex(rf"f(x,y) = {sp.latex(f)}, \qquad \text{{בנקודה}}\ {pt}")

try:
    with st.spinner("מחשב..."):
        an = solve(f_text, a_text, b_text, v_text)
except ComputationTimeout:
    st.error(f"החישוב לקח יותר מ-{TIMEOUT_SECONDS} שניות והופסק.")
    st.stop()
except (ParseError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

BANNERS = {
    DiffVerdict.DIFFERENTIABLE: (st.success, "f דיפרנציאבילית בנקודה."),
    DiffVerdict.NOT_DIFFERENTIABLE: (st.error, "f לא דיפרנציאבילית בנקודה."),
    DiffVerdict.LIKELY: (st.info, "f כנראה דיפרנציאבילית: השארית שואפת ל-0 מספרית, אבל נדרשת הוכחה (ראו שלב 4)."),
    DiffVerdict.UNKNOWN: (st.warning, "לא הצלחתי להכריע. ראו את השלבים למטה."),
}
show, message = BANNERS[an.verdict]
show(message)


def limit_summary(lim: LimitAnalysis, name: str, target: sp.Expr) -> None:
    """Short account of a limit analysis (the full one is on the limits page)."""
    if lim.verdict is Verdict.DOES_NOT_EXIST:
        if len(lim.witnesses) == 1:
            res, _ = lim.witnesses[0]
            st.markdown(f"לאורך ${res.path.label}$ ל-{name} אין גבול.")
        else:
            (r1, d1), (r2, d2) = lim.witnesses
            v1 = r1.plus if d1 == "+" else r1.minus
            v2 = r2.plus if d2 == "+" else r2.minus
            st.markdown(
                f"לאורך ${r1.path.label}$ הגבול של {name} הוא ${ltx(v1)}$, "
                f"ולאורך ${r2.path.label}$ הוא ${ltx(v2)}$ — הגבול לא קיים."
            )
        return
    if lim.limit is None:
        st.markdown(f"לא הצלחתי לחשב את הגבול של {name}.")
        return
    if lim.verdict is Verdict.CONTINUOUS:
        st.markdown(f"בהצבה ישירה, הגבול של {name} הוא ${ltx(lim.limit)}$.")
    elif lim.verdict is Verdict.PROVEN and lim.polar is not None:
        p = lim.polar
        st.markdown(f"בקואורדינטות קוטביות ($x = {ltx(lim.a)} + r\\cos\\theta,\\ y = {ltx(lim.b)} + r\\sin\\theta$):")
        st.latex(
            rf"\left|{name} - {ltx(lim.limit)}\right| = \left|{sp.latex(p.radial)}\right| \cdot "
            rf"\left|{sp.latex(p.angular)}\right| \le {sp.latex(p.bound)} \left|{sp.latex(p.radial)}\right| "
            rf"\xrightarrow[r\to0^+]{{}} 0"
        )
    else:
        st.markdown(
            f"כל המסלולים נותנים ${ltx(lim.limit)}$, והמקסימום של המרחק ממנו על מעגלים קטנים שואף ל-0 מספרית. "
            "להוכחה נסו חסם כמו $|\\sin t| \\le |t|$, $|x| \\le \\sqrt{x^2+y^2}$ או $2|xy| \\le x^2+y^2$."
            if lim.verdict is Verdict.LIKELY
            else f"המסלולים נותנים ${ltx(lim.limit)}$, אבל לא הצלחתי להוכיח שהגבול קיים."
        )
    if not same(lim.limit, target):
        st.markdown(f"הגבול ${ltx(lim.limit)}$ שונה מ-${ltx(target)}$.")


def same(p, q) -> bool:
    try:
        return sp.simplify(p - q) == 0
    except Exception:
        return False


def partial_block(name: str, var: str, s: OneSided) -> None:
    shift = rf"({ltx(a)} + h,\ {ltx(b)})" if var == "x" else rf"({ltx(a)},\ {ltx(b)} + h)"
    body = sp.latex(s.quotient)
    st.latex(
        rf"{name}{pt} = \lim_{{h\to0}} \frac{{f{shift} - f{pt}}}{{h}} = \lim_{{h\to0}} "
        + (body if len(body) < MAX_LATEX else r"(\dots)")
    )
    if s.value is not None:
        st.latex(rf"{name}{pt} = {ltx(s.value)}")
    elif s.plus is not None and s.minus is not None:
        st.latex(rf"\lim_{{h\to0^+}} = {ltx(s.plus)}, \qquad \lim_{{h\to0^-}} = {ltx(s.minus)}")
        st.markdown(f"הגבולות החד-צדדיים שונים או לא קיימים, ולכן ${name}{pt}$ **לא קיימת**.")
    else:
        st.markdown("SymPy לא הצליח לחשב את הגבול.")


st.subheader("פתרון צעד אחר צעד")

if an.stage is Stage.SMOOTH:
    st.markdown("#### הנגזרות החלקיות רציפות (f ∈ C¹)")
    st.latex(rf"f_x = {sp.latex(an.fx)}, \qquad f_y = {sp.latex(an.fy)}")
    st.latex(rf"\nabla f{pt} = \left({ltx(an.gradient[0])},\ {ltx(an.gradient[1])}\right)")
    st.markdown(
        "הנגזרות החלקיות הן הרכבה של פונקציות אלמנטריות המוגדרות בסביבת הנקודה, ולכן קיימות ורציפות שם. "
        "לפי המשפט, פונקציה שהנגזרות החלקיות שלה קיימות ורציפות בסביבת נקודה — **דיפרנציאבילית** בה. ∎"
    )
    st.latex(
        rf"df{pt}(h,k) = {ltx(an.gradient[0])}\,h + {ltx(an.gradient[1])}\,k"
    )
    st.stop()

# 1. continuity
st.markdown("#### שלב 1 — רציפות")
st.markdown("דיפרנציאביליות גוררת רציפות, ולכן קודם בודקים ש-$f(x,y) \\to f(a,b)$.")
limit_summary(an.continuity, "f", an.value)
if an.stage is Stage.CONTINUITY:
    st.markdown("f **לא רציפה** בנקודה, ולכן **לא דיפרנציאבילית** בה. ∎")
    st.stop()
st.markdown("f רציפה בנקודה" + (" (בכפוף להוכחת הגבול)." if an.continuity.verdict is Verdict.LIKELY else "."))

# 2. partial derivatives
st.markdown("#### שלב 2 — נגזרות חלקיות לפי ההגדרה")
partial_block("f_x", "x", an.partial_x)
partial_block("f_y", "y", an.partial_y)
if an.stage is Stage.PARTIALS:
    st.markdown(
        "אם f דיפרנציאבילית, הנגזרות החלקיות קיימות. אחת מהן לא קיימת, ולכן f **לא דיפרנציאבילית**. ∎"
        if an.verdict is DiffVerdict.NOT_DIFFERENTIABLE else "לא הצלחתי לחשב את הנגזרות החלקיות."
    )
    st.stop()
fx0, fy0 = an.gradient

# 3. directional derivatives
st.markdown("#### שלב 3 — נגזרות כיווניות")
st.markdown(
    "אם f דיפרנציאבילית, אז לכל וקטור יחידה $u = (p, q)$ מתקיים "
    f"$D_u f{pt} = \\nabla f \\cdot u = {ltx(fx0)}\\,p + {ltx(fy0)}\\,q$."
)
if an.general_direction is not None:
    st.latex(
        rf"D_u f{pt} = \lim_{{t\to0^+}} \frac{{f({ltx(a)} + tp,\ {ltx(b)} + tq) - f{pt}}}{{t}} = "
        + sp.latex(an.general_direction)
    )
for d in an.directions:
    mark = {True: "✅", False: "❌", None: "❔"}[d.matches]
    p, q = d.unit
    st.markdown(
        f"{mark} $u = ({sp.latex(p)}, {sp.latex(q)})$: "
        f"$D_u f = {ltx(d.actual)}$, ולעומת זאת $\\nabla f \\cdot u = {ltx(d.predicted)}$"
    )
if an.stage is Stage.DIRECTIONAL:
    st.markdown(
        "יש כיוון שבו הנגזרת הכיוונית שונה מ-$\\nabla f \\cdot u$ (או לא קיימת), ולכן f **לא דיפרנציאבילית**. ∎"
    )
    if an.general_direction is not None and an.general_direction.has(P, Q):
        st.caption("שימו לב: הנוסחה הכללית של D_u f אינה לינארית ב-(p, q), ולכן אינה מהצורה ∇f·u.")
    st.stop()
st.markdown("כל הנגזרות הכיווניות שנבדקו מתאימות. זה תנאי **הכרחי** בלבד, ולכן עוברים להגדרה.")

# 4. the definition
st.markdown("#### שלב 4 — ההגדרה: השארית שואפת ל-0")
st.latex(
    rf"\varepsilon(h,k) = \frac{{f({ltx(a)}+h,\ {ltx(b)}+k) - f{pt} - {ltx(fx0)}\,h - {ltx(fy0)}\,k}}{{\sqrt{{h^2+k^2}}}}"
    r"\xrightarrow{?} 0"
)
rem_ltx = sp.latex(sp.simplify(an.remainder_expr))
if len(rem_ltx) < MAX_LATEX:
    st.latex(r"\varepsilon = " + rem_ltx)
limit_summary(an.remainder, r"\varepsilon", sp.S.Zero)
conclusion = {
    DiffVerdict.DIFFERENTIABLE: "השארית שואפת ל-0, ולכן f **דיפרנציאבילית** בנקודה. ∎",
    DiffVerdict.NOT_DIFFERENTIABLE: "השארית לא שואפת ל-0, ולכן f **לא דיפרנציאבילית** בנקודה. ∎",
    DiffVerdict.LIKELY: "השארית כנראה שואפת ל-0: f כנראה דיפרנציאבילית. יש להשלים הוכחה של הגבול.",
    DiffVerdict.UNKNOWN: "לא הצלחתי להכריע אם השארית שואפת ל-0.",
}
st.markdown(conclusion[an.verdict])
if an.verdict in (DiffVerdict.DIFFERENTIABLE, DiffVerdict.LIKELY):
    st.latex(rf"df{pt}(h,k) = {ltx(fx0)}\,h + {ltx(fy0)}\,k")
st.caption("ε מוצגת במשתנים x = a + h, y = b + k. הגבול שלה מחושב באותה שיטה כמו בעמוד הגבולות.")
