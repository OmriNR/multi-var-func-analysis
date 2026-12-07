"""Turn what a student types (``x^2y + |x| + e^x``) into a SymPy expression."""

from collections.abc import Sequence

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

# Names a student may use besides the variables.
KNOWN_NAMES: dict[str, object] = {
    "e": sp.E,
    "pi": sp.pi,
    "ln": sp.log,
    "log": sp.log,
    "abs": sp.Abs,
    "max": sp.Max,
    "min": sp.Min,
    "sqrt": sp.sqrt,
    "arctan": sp.atan,
    "arcsin": sp.asin,
    "arccos": sp.acos,
    "tg": sp.tan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
}

_UNICODE = {
    "²": "^2",
    "³": "^3",
    "·": "*",
    "×": "*",
    "−": "-",
    "π": "pi",
    "√": "sqrt",
}

_OPERATORS = set("+-*/^,=<>")


class ParseError(ValueError):
    """The text could not be understood as a math expression. The message is in Hebrew."""


def symbols(names: str = "x y") -> tuple[sp.Symbol, ...]:
    """Real symbols, so that e.g. ``sqrt(x^2)`` simplifies to ``|x|``."""
    result = sp.symbols(names, real=True)
    return result if isinstance(result, tuple) else (result,)


def bars_to_abs(text: str) -> str:
    """Rewrite ``|x| + 3|y|`` as ``Abs(x) + 3Abs(y)``.

    A bar opens an absolute value when it comes at the start, after an operator or
    an opening bracket, or when no bar is open; otherwise it closes the innermost one.
    """
    out: list[str] = []
    depth = 0
    prev = "start"  # start | op | open | operand
    for ch in text:
        if ch == "|":
            if prev in ("start", "op", "open") or depth == 0:
                out.append("Abs(")
                depth += 1
                prev = "open"
            else:
                out.append(")")
                depth -= 1
                prev = "operand"
            continue
        out.append(ch)
        if ch.isspace():
            continue
        if ch in "([":
            prev = "open"
        elif ch in _OPERATORS:
            prev = "op"
        else:
            prev = "operand"
    if depth != 0:
        raise ParseError("סימני ערך מוחלט | לא מאוזנים")
    return "".join(out)


def normalize(text: str) -> str:
    for src, dst in _UNICODE.items():
        text = text.replace(src, dst)
    return bars_to_abs(text.strip())


def parse_expression(
    text: str,
    variables: Sequence[sp.Symbol],
    parameters: Sequence[sp.Symbol] = (),
) -> sp.Expr:
    """Parse ``text`` allowing only ``variables`` (and ``parameters``) as free symbols."""
    if not text or not text.strip():
        raise ParseError("הביטוי ריק")
    allowed = [*variables, *parameters]
    local_dict = {**KNOWN_NAMES, **{s.name: s for s in allowed}}
    try:
        expr = parse_expr(normalize(text), local_dict=local_dict, transformations=TRANSFORMATIONS)
    except ParseError:
        raise
    except Exception as exc:  # SyntaxError, TokenError, TypeError from SymPy...
        raise ParseError(f"לא הצלחתי לפרש את הביטוי «{text}»") from exc
    if not isinstance(expr, sp.Expr):
        raise ParseError(f"«{text}» אינו ביטוי מתמטי (אולי נכתב = או < בטעות?)")
    unknown = expr.free_symbols - set(allowed)
    if unknown:
        names = ", ".join(sorted(s.name for s in unknown))
        allowed_names = ", ".join(s.name for s in allowed)
        raise ParseError(f"משתנים לא מוכרים: {names}. מותר להשתמש רק ב: {allowed_names}")
    return expr
