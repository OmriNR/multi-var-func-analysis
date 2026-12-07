import streamlit as st

from multi_var_func_analysis.core.ui import SYNTAX_HELP

st.title("אינפי 3 — מעבדה אינטראקטיבית")
st.markdown(
    "כלים אינטראקטיביים לחשבון אינפיניטסימלי 3 (פונקציות בכמה משתנים). "
    "בכל נושא יש ויזואליזציה שאפשר לשחק איתה, ובהמשך גם פותר שמראה את הפתרון צעד אחר צעד."
)

st.subheader("נושאים")
TOPICS = [
    ("views/topology.py", "טופולוגיה ונורמות", ":material/blur_circular:",
     "פנים, חוץ ושפה של קבוצה, כדורים, קומפקטיות, וכדורי יחידה של נורמות."),
    ("views/limits.py", "גבולות ורציפות", ":material/all_inclusive:",
     "הצבה, מסלולים, קואורדינטות קוטביות וגבולות חוזרים — צעד אחר צעד."),
    ("views/differentiability.py", "דיפרנציאביליות בנקודה", ":material/rule:",
     "רציפות, נגזרות חלקיות, נגזרות כיווניות ושארית — לפי ההגדרה."),
    ("views/gradient.py", "גרדיאנט ונגזרת כיוונית", ":material/north_east:",
     "גרדיאנט, נגזרת כיוונית, מישור משיק ונקודות חיתוך עם הצירים."),
    ("views/chain_rule.py", "כלל השרשרת ויעקוביאן", ":material/link:",
     "כלל השרשרת עם בדיקה בהצבה ישירה, ויעקוביאן של הרכבה."),
    ("views/taylor.py", "נגזרות גבוהות וטיילור", ":material/functions:",
     "נגזרות מסדר גבוה, משפט שוורץ ופולינום טיילור עם גרף שגיאה."),
    ("views/extrema.py", "נקודות קריטיות ותבניות ריבועיות", ":material/landscape:",
     "פתרון ∇f = 0, סיווג לפי ההסיאן וסילבסטר, ובדיקה כשהמבחן לא מכריע."),
    ("views/lagrange.py", "כופלי לגרנז'", ":material/target:",
     "קיצון בתנאי עם כמה אילוצים, ותנאי מסדר שני על המרחב המשיק."),
    ("views/implicit.py", "פונקציה סתומה והפוכה", ":material/swap_horiz:",
     "תנאי המשפטים, גזירה סתומה (גם מסדר שני) ויעקוביאן של ההפוכה."),
]
for row in range(0, len(TOPICS), 3):
    for col, (page, label, icon, caption) in zip(st.columns(3), TOPICS[row:row + 3]):
        with col:
            st.page_link(page, label=label, icon=icon)
            st.caption(caption)

st.subheader("איך מקלידים פונקציות")
st.markdown("\n".join(f"- {item}" for item in SYNTAX_HELP.split("  ·  ")))
st.markdown("דוגמאות:")
st.code("x^2y/(x^4+y^2)\nxe^y - ye^x\n|x| + 3|y|\nsqrt(x^2+y^2)\nln(3x^2 - 2y)", language=None)
