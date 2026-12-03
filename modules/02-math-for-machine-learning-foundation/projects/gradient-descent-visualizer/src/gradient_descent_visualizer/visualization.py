"""Matplotlib plots for loss histories and two-parameter optimization paths."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from numbers import Real
from pathlib import Path

from ._validation import scalar, vector


def plot_loss_curves(
    histories: dict[str, Sequence[Real]],
    *,
    output: str | Path | None = None,
    show: bool = False,
):
    """Plot one or more per-epoch losses and optionally save the figure."""
    import matplotlib.pyplot as plt

    if not histories:
        raise ValueError("histories must contain at least one series")
    figure, axis = plt.subplots(figsize=(7, 5))
    for label, values in histories.items():
        losses = vector(values, name=f"{label} losses")
        axis.plot(range(1, len(losses) + 1), losses, label=label)
    axis.set(xlabel="Epoch", ylabel="Loss", title="Training loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    if output is not None:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150)
    if show:
        plt.show()
    return figure, axis


def plot_optimization_path(
    function: Callable[[list[float]], float], path: Sequence[Sequence[Real]], *,
    x_bounds: tuple[float, float] = (-2.0, 2.0), y_bounds: tuple[float, float] = (-1.0, 3.0),
    resolution: int = 100, output: str | Path | None = None, show: bool = False,
):
    """Draw a 2D loss contour and overlay recorded parameter pairs."""
    import matplotlib.pyplot as plt

    points = [vector(point, name="path point") for point in path]
    if not points or any(len(point) != 2 for point in points):
        raise ValueError("path must contain at least one two-dimensional point")
    resolution_value = scalar(resolution, name="resolution", positive=True)
    if not resolution_value.is_integer():
        raise ValueError("resolution must be an integer")
    count = int(resolution_value)
    if count < 2:
        raise ValueError("resolution must be at least 2")
    x0, x1 = scalar(x_bounds[0], name="x lower bound"), scalar(x_bounds[1], name="x upper bound")
    y0, y1 = scalar(y_bounds[0], name="y lower bound"), scalar(y_bounds[1], name="y upper bound")
    if x0 >= x1 or y0 >= y1:
        raise ValueError("plot bounds must be increasing")
    xs = [x0 + (x1 - x0) * i / (count - 1) for i in range(count)]
    ys = [y0 + (y1 - y0) * i / (count - 1) for i in range(count)]
    values = [[scalar(function([x, y]), name="function value") for x in xs] for y in ys]
    figure, axis = plt.subplots(figsize=(7, 5))
    contours = axis.contour(xs, ys, values, levels=30)
    figure.colorbar(contours, ax=axis, label="Loss")
    axis.plot(
        [p[0] for p in points],
        [p[1] for p in points],
        "o-",
        markersize=2,
        linewidth=1,
        label="optimization path",
    )
    axis.scatter([points[0][0]], [points[0][1]], marker="s", label="start")
    axis.scatter([points[-1][0]], [points[-1][1]], marker="*", s=90, label="finish")
    axis.set(xlabel="Parameter 1", ylabel="Parameter 2", title="Optimization path on loss surface")
    axis.legend()
    figure.tight_layout()
    if output is not None:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150)
    if show:
        plt.show()
    return figure, axis
