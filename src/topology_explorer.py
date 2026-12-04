import streamlit as st
import sys
from streamlit import runtime
import numpy as np
import plotly.graph_objects as go
from shapely.geometry import Point, box

if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", __file__, *sys.argv[1:]]
    sys.exit(stcli.main())

st.set_page_config(page_title="Topology in R²", layout="wide")
st.title("Topology explorer: Int, Ext, boundry, compactability")

with st.sidebar:
    st.header("1. Choose set A ⊂ ℝ²")
    set_choice = st.selectbox(
        "Set Type:",
        [
            "Open circle: x² + y² < 4",
            "Close circle: x² + y² ≤ 4"
            "Half-open ring: 1 ≤ x² + y² < 4",
            "Half line (not bounded): x > 0",
            "Closed square with open hole"
        ]
    )

    st.header("2. B_ε(x₀, y₀)")
    x0 = st.slider("x₀", -3.5, 3.5, 1.5, 0.1)
    y0 = st.slider("y₀", -3.5, 3.5, 0.0, 0.1)
    eps = st.slider("ε", 0.05, 1.5, 0.4, 0.05)

p = Point(x0,y0)
ball = p.buffer(eps, resolution=64)

if set_choice == "Open circle: x² + y² < 4":
    geom = Point(0,0).buffer(2.0, resolution=128)
    is_open, is_closed, is_bounded = True, False, True
    boundry_styles = [("outer", "dash")]
    desc = "No boundry point is inside the set. A is not compact"

elif set_choice == "Close circle: x² + y² ≤ 4":
    geom = Point(0,0).buffer(2.0, resolution=128)
    is_open, is_closed, is_bounded = False, True, True
    boundry_styles = [("outer", "solid")]
    desc = "Set is closed and bounded, so it's compact"

elif set_choice == "Half-open ring: 1 ≤ x² + y² < 4":
    outer = Point(0,0).buffer(2.0, resolution=128)
    inner = Point(0, 0).buffer(1.0, resolution=128)
    geom = outer.difference(inner)
    is_open, is_closed, is_bounded = True, False, True
    boundary_styles = [("outer", "dash"), ("inner", "solid")]
    desc = "Set is not closed and not open, it is bounded, A is not compact"

elif set_choice == "Half line (not bounded): x > 0":
    geom = box(0, -10, 10, 10)
    is_open, is_closed, is_bounded = True, False, False
    boundry_styles = [("line_x0", "dash")]
    desc = "A is open and not bounded, not compact"

else:
    sq = box(-2, -2, 2, 2)
    hole = Point(0, 0).buffer(0.8, resolution=128)
    geom = sq.difference(hole)
    is_open, is_closed, is_bounded = False, True, True
    boundry_styles = [("sq", "solid"), ("hole", "solid")]
    desc = "Closed and bounded, compact"

dist_to_boundry = geom.boundary.distance(p)
tol = 1e-6

if dist_to_boundry <= tol:
    point_status = "Boundry (∂A)"
    status_color = "orange"
elif geom.contains(p):
    point_status = "Int A",
    status_color = "limegreen"
else:
    point_status = "ext A"
    status_color = "dodgeblue"

ball_inside_A = geom.contains(ball) and not ball.intersects(geom.boundary)
ball_outside_A = not geom.intersects(ball)

if ball_inside_A:
    ball_msg = "The ball is fully inside A, therefore it's a internal point ✅"
    ball_color = "green"
elif ball_outside_A:
    ball_msg = "The ball is fully inside A^c, therefore it's a external point ✅"
    ball_color = "blue"
else:
    ball_msg = "The ball is both cutting A and A^c, therefore it's a boundry point ⚠️"
    ball_color = "crimson"

col_info, col_plot = st.columns([1, 1.7])

with col_info:
    st.subheader("Point and environment info")
    st.markdown(f"**Point position $({x0}, {y0})$:** : {status_color}[**{point_status}**]")
    st.info(ball_msg)

    st.divider()
    st.subheader("A properties")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open?", "Yes" if is_open else "No")
    c2.metric("Close?", "Yes" if is_closed else "No")
    c3.metric("Bounded?", "Yes" if is_bounded else "No")
    c4.metric("Compact?", "Yes" if (is_closed and is_bounded) else "No")

    st.markdown(desc)
    st.caption("Graph legend: Solid line = boundry belongs to the group | Dashed line = boundry does not belong to the group")

with col_plot:
    fig = go.Figure()

    ext_x, ext_y = geom.exterior.xy
    fig.add_trace(go.Scatter(
        x=list(ext_x), y=list(ext_y),
        fill="toself",
        fillcolor="rgba(100, 149, 237, 0.25)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Int A",
        hoverinfo="skip",
    ))

    for interior in geom.interiors:
        ix, iy = interior.xy
        fig.add_trace(go.Scatter(
            x=list(ix), y=list(iy),
            fill="toself",
            fillcolor="white",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
            hoverinfo="skip",
        ))

    for b_type, dash_style in boundry_styles:
        if b_type in ("outer", "sq"):
            bx, by = geom.exterior.xy
            fig.add_trace(go.Scatter(
                x=list(bx), y=list(by), mode="lines",
                line=dict(color="navy", width=2.5, dash=dash_style),
                name="External boundry",
            ))
        elif b_type in ("inner", "hole") and len(geom.interiors) > 0:
            bx, by = geom.interiors[0].xy
            fig.add_trace(go.Scatter(
                x=list(bx), y=list(by), mode="lines",
                line=dict(color="navy", width=2.5, dash=dash_style),
                name="Internal boundry",
            ))
        elif b_type == "line_x0":
            fig.add_trace(go.Scatter(
                x=[0, 0], y=[-4, 4], mode="lines",
                line=dict(color="navy", width=2.5, dash="dash"),
                name="Boundry (x = 0)",
            ))

    ball_x, ball_y = ball.exterior.xy
    fig.add_trace(go.Scatter(
        x=list(ball_x), y=list(ball_y),
        fill="toself",
        fillcolor="rgba(220, 20, 60, 0.15)" if ball_color == "crimson" else "rgba(50, 205, 50, 0.2)",
        line=dict(color=ball_color, width=2, dash="dot"),
        name=f"B_ε (ε={eps})",
    ))

    fig.add_trace(go.Scatter(
        x=[x0], y=[y0], mode="markers",
        marker=dict(size=10, color="black"),
        name=f"Point ({x0}, {y0})",
    ))

    fig.update_layout(
        height=600,
        xaxis=dict(range=[-3.5, 3.5], scaleanchor="y", scaleratio=1, zeroline=True),
        yaxis=dict(range=[-3.5, 3.5], zeroline=True),
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)