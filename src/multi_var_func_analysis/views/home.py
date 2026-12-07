import streamlit as st

from multi_var_func_analysis.core.ui import SYNTAX_HELP

st.title("אינפי 3 — מעבדה אינטראקטיבית")
st.markdown(
    "כלים אינטראקטיביים לחשבון אינפיניטסימלי 3 (פונקציות בכמה משתנים). "
    "בכל נושא יש ויזואליזציה שאפשר לשחק איתה, ובהמשך גם פותר שמראה את הפתרון צעד אחר צעד."
)

st.subheader("נושאים")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.page_link("views/topology.py", label="טופולוגיה ונורמות", icon=":material/blur_circular:")
    st.caption("פנים, חוץ ושפה של קבוצה, כדורים, קומפקטיות, וכדורי יחידה של נורמות.")
with c2:
    st.page_link("views/limits.py", label="גבולות ורציפות", icon=":material/all_inclusive:")
    st.caption("הצבה, מסלולים, קואורדינטות קוטביות וגבולות חוזרים — צעד אחר צעד.")
with c3:
    st.page_link("views/gradient.py", label="גרדיאנט ומישור משיק", icon=":material/north_east:")
    st.caption("משטח של f(x,y), כיוון הגרדיאנט והמישור המשיק בנקודה.")
with c4:
    st.page_link("views/lagrange.py", label="כופלי לגרנז'", icon=":material/target:")
    st.caption("קיצון בתנאי: מערכת לגרנז', נקודות חשודות וקווי גובה.")

st.subheader("איך מקלידים פונקציות")
st.markdown("\n".join(f"- {item}" for item in SYNTAX_HELP.split("  ·  ")))
st.markdown("דוגמאות:")
st.code("x^2y/(x^4+y^2)\nxe^y - ye^x\n|x| + 3|y|\nsqrt(x^2+y^2)\nln(3x^2 - 2y)", language=None)
