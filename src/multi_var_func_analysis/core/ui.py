"""Streamlit helpers shared by all pages: RTL layout and math input."""

from collections.abc import Sequence

import streamlit as st
import sympy as sp

from multi_var_func_analysis.core.parsing import (
    ParseError,
    parse_equation,
    parse_expression,
    parse_symbols,
    parse_vector,
)
from multi_var_func_analysis.core.worker import TimeLimitedWorker

_RTL_CSS = """
<style>
[data-testid="stMain"], [data-testid="stSidebar"] { direction: rtl; }
[data-testid="stMarkdownContainer"] { text-align: right; }
.katex { direction: ltr; unicode-bidi: isolate; }
.katex-display { direction: ltr; text-align: center; }
[data-testid="stPlotlyChart"],
[data-testid="stCode"],
[data-baseweb="slider"] { direction: ltr; }
[data-testid="stTextInput"] input {
  direction: ltr; text-align: left;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
</style>
"""

SYNTAX_HELP = (
    "חזקה: x^2 או x²  ·  כפל: 2x y או 2*x*y  ·  ערך מוחלט: |x|  ·  "
    "פונקציות: sin, cos, tan, e^x, ln, sqrt, arctan, max, min  ·  קבועים: pi, e"
)


def apply_rtl() -> None:
    st.html(_RTL_CSS)


def math_input(label: str, value: str, key: str | None = None) -> str:
    return st.text_input(label, value=value, key=key, help=SYNTAX_HELP)


def parse_or_stop(text: str, variables: Sequence[sp.Symbol], parameters: Sequence[sp.Symbol] = ()) -> sp.Expr:
    """Parse, or show the error in Hebrew and stop rendering the page."""
    try:
        return parse_expression(text, variables, parameters)
    except ParseError as exc:
        st.error(str(exc))
        st.caption(SYNTAX_HELP)
        st.stop()


def parse_lines_or_stop(
    text: str, variables: Sequence[sp.Symbol], parameters: Sequence[sp.Symbol] = (), what: str = "שורה"
) -> list[sp.Expr]:
    """One expression or equation (``lhs = rhs``) per non-empty line."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        st.error("לא הוקלד אף ביטוי")
        st.stop()
    out = []
    for i, line in enumerate(lines, 1):
        try:
            out.append(parse_equation(line, variables, parameters))
        except ParseError as exc:
            st.error(f"{what} {i}: {exc}")
            st.caption(SYNTAX_HELP)
            st.stop()
    return out


def parse_symbols_or_stop(text: str, positive: bool = False) -> tuple[sp.Symbol, ...]:
    if positive and not text.strip():
        return ()
    try:
        return parse_symbols(text, positive)
    except ParseError as exc:
        st.error(str(exc))
        st.stop()


def parse_vector_or_stop(text: str, variables: Sequence[sp.Symbol] = (), length: int | None = None) -> list[sp.Expr]:
    try:
        return parse_vector(text, variables, length)
    except ParseError as exc:
        st.error(str(exc))
        st.caption(SYNTAX_HELP)
        st.stop()


def ltx(e) -> str:
    """LaTeX for a value that may be missing (?) or not exist (∄)."""
    if e is None:
        return r"\text{?}"
    if e is sp.nan:
        return r"\nexists"
    return sp.latex(e)


def latex_vector(items: Sequence[sp.Expr]) -> str:
    return r"\left(" + r",\ ".join(sp.latex(i) for i in items) + r"\right)"


@st.cache_resource
def shared_worker() -> TimeLimitedWorker:
    """One process pool for the whole app, for SymPy work that might hang."""
    return TimeLimitedWorker()
