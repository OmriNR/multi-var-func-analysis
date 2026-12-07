"""Numeric evaluation of SymPy expressions and small Plotly helpers."""

import warnings
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
import sympy as sp


def make_grid(half_range: float, n: int, center: tuple[float, float] = (0.0, 0.0)):
    """Square grid ``[c - r, c + r]^2``; returns (xs, ys, X, Y)."""
    xs = np.linspace(center[0] - half_range, center[0] + half_range, n)
    ys = np.linspace(center[1] - half_range, center[1] + half_range, n)
    X, Y = np.meshgrid(xs, ys)
    return xs, ys, X, Y


def evaluate(expr: sp.Expr, variables: Sequence[sp.Symbol], *arrays) -> np.ndarray:
    """Evaluate ``expr`` on numpy arrays. Points outside the domain become NaN.

    Always returns a float array shaped like the broadcast inputs, even for constants.
    """
    func = sp.lambdify(variables, expr, modules="numpy")
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = np.asarray(func(*arrays))
    if np.iscomplexobj(out):
        out = np.where(np.abs(out.imag) < 1e-12, out.real, np.nan)
    shape = np.broadcast(*arrays).shape if arrays else ()
    out = np.broadcast_to(out, shape).astype(float)
    out[~np.isfinite(out)] = np.nan
    return out


def evaluate_point(expr: sp.Expr, variables: Sequence[sp.Symbol], point: Sequence[float]) -> float:
    """Value at a single point, NaN if undefined there."""
    return float(evaluate(expr, variables, *(np.float64(v) for v in point)))


def add_arrow(fig: go.Figure, start: tuple[float, float], vector: tuple[float, float], color: str) -> None:
    """2D arrow from ``start`` to ``start + vector`` (in data coordinates)."""
    fig.add_annotation(
        x=start[0] + vector[0], y=start[1] + vector[1], ax=start[0], ay=start[1],
        xref="x", yref="y", axref="x", ayref="y",
        showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=2.5, arrowcolor=color,
    )


def equal_axes_2d(fig: go.Figure, half_range: float, height: int = 620) -> go.Figure:
    fig.update_layout(
        height=height,
        xaxis=dict(title="x", range=[-half_range, half_range], scaleanchor="y", scaleratio=1, zeroline=True),
        yaxis=dict(title="y", range=[-half_range, half_range], zeroline=True),
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", y=-0.12),
    )
    return fig


def scene_3d(fig: go.Figure, height: int = 650) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, b=0, t=30),
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="cube"),
        legend=dict(orientation="h", y=1.02),
    )
    return fig
