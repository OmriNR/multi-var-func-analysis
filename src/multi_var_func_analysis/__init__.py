import sys
from pathlib import Path


def main() -> None:
    """Console entry point: ``uv run multi-var-func-analysis`` starts the Streamlit app."""
    from streamlit.web import cli as stcli

    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), *sys.argv[1:]]
    sys.exit(stcli.main())
