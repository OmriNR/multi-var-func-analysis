import numpy as np
import plotly.graph_objects as go
import sympy as sp
import streamlit as st

from multi_var_func_analysis.core.limits import (
    TH,
    LimitAnalysis,
    PathResult,
    R,
    T,
    Verdict,
    X,
    Y,
    analyze_limit,
    same_value,
)
from multi_var_func_analysis.core.parsing import ParseError, parse_expression
from multi_var_func_analysis.core.plotting import evaluate, make_grid, scene_3d
from multi_var_func_analysis.core.ui import math_input, parse_or_stop
from multi_var_func_analysis.core.worker import ComputationTimeout, TimeLimitedWorker

TIMEOUT_SECONDS = 20
MAX_LATEX = 220  # longer formulas are not shown inline

EXAMPLES = {
    "x²y / (x⁴+y²)": ("x^2y/(x^4+y^2)", "0", "0"),
    "(x³ − xy²) / (x²+y²)": ("(x^3 - xy^2)/(x^2+y^2)", "0", "0"),
    "x·sin(x⁴+y⁴) / (x⁴+y⁴)": ("x sin(x^4+y^4)/(x^4+y^4)", "0", "0"),
    "y² / (x⁴+y²)": ("y^2/(x^4+y^2)", "0", "0"),
    "x²y² / (x²y² + (x−y)²)": ("x^2y^2/(x^2y^2 + (x-y)^2)", "0", "0"),
    "(x−y) / (x+y)": ("(x-y)/(x+y)", "0", "0"),
    "arctan((x²+1) / (x²+(y−1)²)) ב-(0,1)": ("arctan((x^2+1)/(x^2+(y-1)^2))", "0", "1"),
    "xy / (x²+y²)": ("xy/(x^2+y^2)", "0", "0"),
    "x·sin(1/y)": ("x sin(1/y)", "0", "0"),
    "x² + y² ב-(1,2) (רציפה)": ("x^2 + y^2", "1", "2"),
}

st.title("גבולות ורציפות")
st.caption("חישוב גבול של f(x,y) בנקודה: הצבה, מסלולים, קואורדינטות קוטביות וגבולות חוזרים.")


@st.cache_resource
def worker() -> TimeLimitedWorker:
    return TimeLimitedWorker()


@st.cache_data(show_spinner=False)
def solve(f_text: str, a_text: str, b_text: str) -> LimitAnalysis:
    f = parse_expression(f_text, (X, Y))
    a, b = parse_expression(a_text, ()), parse_expression(b_text, ())
    return worker().run(analyze_limit, f, a, b, timeout=TIMEOUT_SECONDS)


def ltx(e: sp.Expr | None) -> str:
    if e is None:
        return r"\text{?}"
    if e is sp.nan:
        return r"\nexists"
    return sp.latex(e)


def arrow(direction: str) -> str:
    return r"t \to 0^{+}" if direction == "+" else r"t \to 0^{-}"


def value_of(res: PathResult, direction: str) -> sp.Expr | None:
    return res.plus if direction == "+" else res.minus


# ---------------------------------------------------------------- inputs

with st.sidebar:
    st.header("הבעיה")
    example = st.selectbox("דוגמה", list(EXAMPLES))
    ex_f, ex_a, ex_b = EXAMPLES[example]
    f_text = math_input("f(x, y) =", ex_f, key=f"lim_f_{example}")
    c1, c2 = st.columns(2)
    with c2:
        a_text = st.text_input("a", ex_a, key=f"lim_a_{example}")
    with c1:
        b_text = st.text_input("b", ex_b, key=f"lim_b_{example}")
    st.header("רציפות")
    value_text = st.text_input(
        "f(a, b) מוגדרת כ- (אופציונלי)", "", key=f"lim_v_{example}",
        help="אם הפונקציה מוגדרת בנקודה בנפרד (למשל f(0,0) = 0), כתבו את הערך כדי לבדוק רציפות.",
    )
    st.header("גרפים")
    delta = st.slider("חלון סביב הנקודה (±)", 0.1, 3.0, 1.0, 0.1)

f = parse_or_stop(f_text, (X, Y))
a = parse_or_stop(a_text, ())
b = parse_or_stop(b_text, ())
defined_value = parse_or_stop(value_text, ()) if value_text.strip() else None

st.latex(rf"\lim_{{(x,y) \to ({ltx(a)},\, {ltx(b)})}} \; {sp.latex(f)}")

try:
    with st.spinner("מחשב..."):
        an = solve(f_text, a_text, b_text)
except ComputationTimeout:
    st.error(f"החישוב הסימבולי לקח יותר מ-{TIMEOUT_SECONDS} שניות והופסק. נסו לפשט את הביטוי.")
    st.stop()
except ParseError as exc:
    st.error(str(exc))
    st.stop()

# ---------------------------------------------------------------- verdict

L = an.limit
if an.verdict is Verdict.CONTINUOUS:
    st.success("הגבול נמצא בהצבה ישירה: f רציפה בנקודה.")
elif an.verdict is Verdict.PROVEN:
    st.success("הגבול קיים — הוכחה בקואורדינטות קוטביות.")
elif an.verdict is Verdict.DOES_NOT_EXIST:
    st.error("הגבול לא קיים — יש מסלולים עם גבולות שונים.")
elif an.verdict is Verdict.LIKELY:
    st.info("כל המסלולים מסכימים והבדיקה המספרית מראה התכנסות — הגבול כנראה קיים, אבל נדרשת הוכחה.")
else:
    st.warning("לא הצלחתי להכריע. ראו את הניתוח למטה.")
if L is not None and an.verdict is not Verdict.DOES_NOT_EXIST:
    st.latex(rf"\lim_{{(x,y) \to ({ltx(a)},\, {ltx(b)})}} f(x,y) = {ltx(L)}"
             + (r"\quad (\text{?})" if an.verdict in (Verdict.LIKELY, Verdict.INCONCLUSIVE) else ""))

if defined_value is not None:
    if an.verdict is Verdict.DOES_NOT_EXIST:
        st.markdown(f"**רציפות:** הגבול לא קיים, ולכן f **לא רציפה** ב-$({ltx(a)}, {ltx(b)})$.")
    elif L is not None and same_value(L, defined_value):
        sure = "" if an.verdict in (Verdict.CONTINUOUS, Verdict.PROVEN) else " (בכפוף להוכחת הגבול)"
        st.markdown(f"**רציפות:** הגבול שווה לערך $f(a,b) = {ltx(defined_value)}$, ולכן f **רציפה** בנקודה{sure}.")
    elif L is not None:
        st.markdown(
            f"**רציפות:** הגבול ${ltx(L)}$ שונה מהערך $f(a,b) = {ltx(defined_value)}$, ולכן f **לא רציפה** בנקודה."
        )

tab_steps, tab_plots, tab_iterated = st.tabs(["פתרון צעד אחר צעד", "גרפים", "גבולות חוזרים"])

# ---------------------------------------------------------------- steps

with tab_steps:
    st.markdown("#### שלב 1 — הצבה")
    if an.verdict is Verdict.CONTINUOUS:
        st.latex(rf"f({ltx(a)}, {ltx(b)}) = {ltx(an.value_at_point)}")
        st.markdown(
            "הפונקציה היא הרכבה של פונקציות אלמנטריות שמוגדרת בנקודה, ולכן רציפה שם "
            "והגבול שווה לערך הפונקציה. אין צורך בבדיקה נוספת."
        )
    else:
        st.markdown("הצבה ישירה נותנת ביטוי לא מוגדר (למשל $\\frac{0}{0}$), ולכן צריך לבדוק את הגבול.")

        st.markdown("#### שלב 2 — מסלולים")
        st.markdown(
            f"מציבים $x = {ltx(a)} + u(t)$, $y = {ltx(b)} + v(t)$ ומחשבים גבול של פונקציה במשתנה אחד. "
            "אם יש שני מסלולים עם גבולות שונים (או מסלול בלי גבול), הגבול הכפול **לא קיים**."
        )
        for res in an.families:
            if not res.in_domain:
                st.markdown(f"${res.path.label}$: f לא מוגדרת לאורך המסלול — מדלגים עליו.")
                continue
            body = sp.latex(res.restricted)
            shown = rf"f = {body} \;\xrightarrow[t\to 0^+]{{}}\; {ltx(res.plus)}" if len(body) < MAX_LATEX else (
                rf"\lim_{{t\to0^+}} f = {ltx(res.plus)}")
            if res.path.two_sided and res.minus is not None and not same_value(res.plus or sp.nan, res.minus):
                shown += rf", \quad \lim_{{t\to0^-}} f = {ltx(res.minus)}"
            st.latex(rf"{res.path.label}: \quad " + shown)
            if res.depends_on_parameter:
                st.caption(f"הגבול תלוי בפרמטר ${sp.latex(res.path.parameter)}$ — כל ערך נותן מסלול אחר.")

        if an.suggested is not None:
            st.markdown(
                "הישרים והעקומות הרגילים נתנו את אותו ערך, אבל המקסימום של $|f-L|$ על מעגלים קטנים "
                f"מתקבל ליד העקומה ${an.suggested.path.label}$. לאורכה:"
            )
            st.latex(rf"{an.suggested.path.label}: \quad \lim_{{t\to0^+}} f = {ltx(an.suggested.plus)}")

        if an.verdict is Verdict.DOES_NOT_EXIST:
            st.markdown("#### מסקנה")
            if len(an.witnesses) == 1:
                res, d = an.witnesses[0]
                st.markdown(
                    f"לאורך ${res.path.label}$ הגבול כאשר ${arrow(d)}$ לא קיים, ולכן הגבול הכפול **לא קיים**."
                )
            else:
                (r1, d1), (r2, d2) = an.witnesses
                st.markdown(
                    f"לאורך ${r1.path.label}$ ({'$' + arrow(d1) + '$'}) הגבול הוא ${ltx(value_of(r1, d1))}$, "
                    f"ולאורך ${r2.path.label}$ ({'$' + arrow(d2) + '$'}) הגבול הוא ${ltx(value_of(r2, d2))}$. "
                    "אם הגבול היה קיים, הוא היה שווה לגבול לאורך כל מסלול (אפיון היינה). "
                    "הערכים שונים, ולכן הגבול **לא קיים**."
                )
        elif L is not None:
            st.markdown(
                f"כל המסלולים נותנים ${ltx(L)}$. **זה עדיין לא מוכיח** שהגבול קיים — "
                "יש פונקציות שמסכימות על כל הישרים ובכל זאת אין להן גבול. צריך הוכחה."
            )

            st.markdown("#### שלב 3 — קואורדינטות קוטביות")
            if an.polar is not None:
                st.latex(rf"x = {ltx(a)} + r\cos\theta, \quad y = {ltx(b)} + r\sin\theta")
                p = an.polar
                expr_ltx = sp.latex(p.expr)
                if len(expr_ltx) < MAX_LATEX:
                    st.latex(rf"f - {ltx(L)} = {expr_ltx}")
                if p.bound is not None:
                    st.latex(
                        rf"\left|f - {ltx(L)}\right| = \left|{sp.latex(p.radial)}\right| \cdot "
                        rf"\left|{sp.latex(p.angular)}\right| \le {sp.latex(p.bound)} \cdot "
                        rf"\left|{sp.latex(p.radial)}\right| \xrightarrow[r\to0^+]{{}} 0"
                    )
                    if p.rigorous:
                        st.markdown(
                            "החסם **לא תלוי ב-θ** (משתמשים ב-$|\\sin|, |\\cos| \\le 1$), ולכן לפי כלל הסנדוויץ' "
                            f"הגבול קיים ושווה ${ltx(L)}$. ∎"
                        )
                    else:
                        st.markdown(
                            f"החסם {sp.latex(p.bound)} נמצא מספרית — יש להצדיק אותו בהוכחה."
                        )
                else:
                    st.markdown(
                        "לא הצלחתי לכתוב את $f-L$ כמכפלה $g(r)\\,h(\\theta)$. "
                        "שימו לב: **לא מספיק** שלכל θ קבוע הביטוי שואף ל-0 — צריך חסם שלא תלוי ב-θ."
                    )
            elif L.is_infinite:
                st.markdown("הגבול לאורך המסלולים אינסופי; בודקים מספרית שהפונקציה גדלה בכל הכיוונים.")

            if an.profile is not None and an.verdict is not Verdict.PROVEN:
                st.markdown("#### שלב 4 — בדיקה מספרית על מעגלים קטנים")
                what = r"\max_\theta \frac{1}{|f|}" if L.is_infinite else rf"\max_\theta |f - {ltx(L)}|"
                rows = " \\\\ ".join(
                    rf"{r:.0e} & {s:.2e}" for r, s in zip(an.profile.radii[::3], an.profile.sup[::3])
                )
                st.latex(rf"\begin{{array}}{{c|c}} r & {what} \\ \hline {rows} \end{{array}}")
                if an.profile.tends_to_zero:
                    st.markdown(
                        "הערך המקסימלי על המעגל שואף ל-0, כלומר ההתכנסות אחידה בכל הכיוונים — "
                        "הגבול כנראה קיים. להוכחה נסו חסמים כמו "
                        "$|\\sin t| \\le |t|$, $\\;|x| \\le \\sqrt{x^2+y^2}$, $\\;2|xy| \\le x^2+y^2$."
                    )
                else:
                    st.markdown(
                        "המקסימום **לא** שואף ל-0: יש נקודות קרובות כרצוננו לנקודה שבהן f רחוקה מ-L. "
                        "כנראה שהגבול לא קיים — חפשו מסלול שעובר דרך הנקודות האלה (בלשונית הגרפים)."
                    )

# ---------------------------------------------------------------- plots

def path_points(res: PathResult, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = float(a) + evaluate(res.path.u, (T,), ts)
    ys = float(b) + evaluate(res.path.v, (T,), ts)
    return xs, ys, evaluate(f, (X, Y), xs, ys)


with tab_plots:
    shown: dict[str, PathResult] = {}
    for res, _ in an.witnesses:
        shown.setdefault(res.path.label, res)
    if an.suggested is not None:
        shown.setdefault(an.suggested.path.label, an.suggested)
    for res in an.families:
        if res.path.parameter is None and res.in_domain:
            shown.setdefault(res.path.label, res)
    paths = list(shown.values())[:6]
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

    col_surf, col_line = st.columns(2)
    with col_surf:
        st.markdown("**המשטח סביב הנקודה, עם המסלולים**")
        xs, ys, GX, GY = make_grid(delta, 120, center=(float(a), float(b)))
        Z = evaluate(f, (X, Y), GX, GY)
        if np.isfinite(Z).any():
            lo, hi = np.nanpercentile(Z, [2, 98])
            pad = 0.1 * (hi - lo or 1.0)
            Z[(Z < lo - pad) | (Z > hi + pad)] = np.nan
        fig = go.Figure(go.Surface(x=GX, y=GY, z=Z, colorscale="Viridis", opacity=0.75, showscale=False))
        ts = np.concatenate([-np.logspace(np.log10(delta), -4, 300), np.logspace(-4, np.log10(delta), 300)])
        for res, color in zip(paths, colors):
            px, py, pz = path_points(res, ts if res.path.two_sided else ts[ts > 0])
            keep = (np.abs(px - float(a)) <= delta) & (np.abs(py - float(b)) <= delta)
            fig.add_trace(go.Scatter3d(
                x=px[keep], y=py[keep], z=pz[keep], mode="lines", line=dict(color=color, width=6),
                name=res.path.text,
            ))
        st.plotly_chart(scene_3d(fig, height=520), width="stretch")

    with col_line:
        st.markdown("**ערך f לאורך כל מסלול כאשר t → 0**")
        ts = np.logspace(np.log10(delta), -5, 400)
        fig = go.Figure()
        for res, color in zip(paths, colors):
            for sign, dash in ((1, "solid"), (-1, "dot")):
                if sign < 0 and not res.path.two_sided:
                    continue
                _, _, pz = path_points(res, sign * ts)
                fig.add_trace(go.Scatter(
                    x=ts, y=pz, mode="lines", line=dict(color=color, dash=dash),
                    name=res.path.text + ("" if sign > 0 else " (t<0)"),
                ))
        fig.update_layout(
            height=520, xaxis=dict(title="|t|", type="log", autorange="reversed"),
            yaxis_title="f", margin=dict(l=20, r=20, t=20, b=20), legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig, width="stretch")

    if an.profile is not None:
        st.markdown("**המרחק המקסימלי של f מהגבול על מעגל ברדיוס r**")
        fig = go.Figure(go.Scatter(x=an.profile.radii, y=an.profile.sup, mode="lines+markers"))
        fig.update_layout(
            height=360, xaxis=dict(title="r", type="log", autorange="reversed"),
            yaxis=dict(title="max |f − L|" if not L.is_infinite else "max 1/|f|", type="log"),
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("אם הקו יורד ל-0 — ההתכנסות אחידה בכל הכיוונים. אם הוא נשאר שטוח — הגבול לא קיים.")

# ---------------------------------------------------------------- iterated limits

with tab_iterated:
    st.latex(
        rf"\lim_{{x\to {ltx(a)}}} \lim_{{y\to {ltx(b)}}} f(x,y) = {ltx(an.iterated_xy)}, \qquad "
        rf"\lim_{{y\to {ltx(b)}}} \lim_{{x\to {ltx(a)}}} f(x,y) = {ltx(an.iterated_yx)}"
    )
    i1, i2 = an.iterated_xy, an.iterated_yx
    if i1 is None or i2 is None:
        st.markdown("SymPy לא הצליח לחשב את אחד הגבולות החוזרים.")
    elif i1 is sp.nan or i2 is sp.nan:
        st.markdown(
            "אחד הגבולות החוזרים לא קיים. **אין מכך מסקנה** על הגבול הכפול: "
            "למשל ל-$x\\sin(1/y)$ הגבול הכפול בראשית הוא 0, אבל $\\lim_{y\\to0} x \\sin(1/y)$ לא קיים."
        )
    elif not same_value(i1, i2):
        st.markdown(
            "שני הגבולות החוזרים קיימים ושונים, ולכן הגבול הכפול **לא קיים**: "
            "אילו היה קיים, כל גבול חוזר שקיים היה שווה לו."
        )
    else:
        st.markdown(
            "הגבולות החוזרים שווים — אבל **אין מכך מסקנה** שהגבול הכפול קיים. "
            "למשל ל-$\\frac{xy}{x^2+y^2}$ שני הגבולות החוזרים בראשית הם 0, והגבול הכפול לא קיים."
        )
    st.caption(
        "המשפט: אם הגבול הכפול קיים ושווה L, ולכל x ליד a קיים הגבול הפנימי, אז גם הגבול החוזר קיים ושווה L."
    )
