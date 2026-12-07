"""Entry point of the multi-page Streamlit app.

Run with ``uv run multi-var-func-analysis`` or ``uv run streamlit run src/multi_var_func_analysis/app.py``.
"""

import sys

import streamlit as st
from streamlit import runtime

# Allow `python app.py` (or the IDE "Run" button) by relaunching through `streamlit run`.
if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", __file__, *sys.argv[1:]]
    sys.exit(stcli.main())

from multi_var_func_analysis.core.ui import apply_rtl

st.set_page_config(page_title="אינפי 3 — מעבדה אינטראקטיבית", page_icon="∇", layout="wide")
apply_rtl()

PAGES = {
    "": [st.Page("views/home.py", title="בית", icon=":material/home:", default=True)],
    "המרחב ℝⁿ": [
        st.Page("views/topology.py", title="טופולוגיה ונורמות", icon=":material/blur_circular:"),
    ],
    "גבולות ורציפות": [
        st.Page("views/limits.py", title="גבולות ורציפות", icon=":material/all_inclusive:"),
    ],
    "גזירות": [
        st.Page("views/differentiability.py", title="דיפרנציאביליות בנקודה", icon=":material/rule:"),
        st.Page("views/gradient.py", title="גרדיאנט ונגזרת כיוונית", icon=":material/north_east:"),
        st.Page("views/chain_rule.py", title="כלל השרשרת ויעקוביאן", icon=":material/link:"),
        st.Page("views/taylor.py", title="נגזרות גבוהות וטיילור", icon=":material/functions:"),
    ],
    "קיצון ופונקציות סתומות": [
        st.Page("views/extrema.py", title="נקודות קריטיות ותבניות ריבועיות", icon=":material/landscape:"),
        st.Page("views/lagrange.py", title="כופלי לגרנז'", icon=":material/target:"),
        st.Page("views/implicit.py", title="פונקציה סתומה והפוכה", icon=":material/swap_horiz:"),
    ],
}

st.navigation(PAGES).run()
