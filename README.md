# אינפי 3 — מעבדה אינטראקטיבית

Interactive Streamlit app for multivariable calculus (BIU 88-230): visualizers and step-by-step tools per topic. UI is in Hebrew (RTL).

## Run

```bash
uv sync
uv run multi-var-func-analysis          # or: uv run streamlit run src/multi_var_func_analysis/app.py
```

## Test

```bash
uv run pytest
```

## Layout

```
src/multi_var_func_analysis/
  app.py        # navigation + RTL styling
  core/         # parsing, numeric evaluation/plot helpers, topology sets, norm analysis (UI-free, tested)
  views/        # one Streamlit page per topic
tests/
```

Input syntax: `x^2y`, `2x y`, `|x| + 3|y|`, `e^x`, `ln`, `sqrt`, `arctan`, `max`, `min`, `pi`.
