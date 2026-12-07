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
        st.Page("views/gradient.py", title="גרדיאנט ומישור משיק", icon=":material/north_east:"),
    ],
    "קיצון": [
        st.Page("views/lagrange.py", title="כופלי לגרנז'", icon=":material/target:"),
    ],
}

st.navigation(PAGES).run()
