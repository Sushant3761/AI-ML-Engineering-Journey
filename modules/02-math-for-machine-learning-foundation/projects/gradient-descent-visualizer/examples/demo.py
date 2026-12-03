"""Train small models and save a Rosenbrock optimization visualization."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from gradient_descent_visualizer import (
    Adam,
    BatchGradientDescent,
    LinearRegression,
    LogisticRegression,
    Momentum,
    Optimizer,
    rosenbrock,
    rosenbrock_gradient,
)
from gradient_descent_visualizer.visualization import plot_loss_curves, plot_optimization_path


def optimize(
    function: Callable[[list[float]], float],
    gradient: Callable[[list[float]], list[float]],
    start: Sequence[float],
    optimizer: Optimizer,
    steps: int,
) -> list[list[float]]:
    point = list(start)
    path = [point.copy()]
    for _ in range(steps):
        point = optimizer.update(point, gradient(point))
        path.append(point.copy())
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    linear_x = [[float(i)] for i in range(10)]
    linear_y = [2.0 * i + 1 for i in range(10)]
    linear = LinearRegression().fit(linear_x, linear_y, epochs=1000, learning_rate=0.01)
    print(
        "linear regression weights/bias/final MSE:",
        linear.weights_, linear.bias_, linear.loss_history_[-1],
    )
    logistic_x, logistic_y = [[-2], [-1], [-0.5], [0.5], [1], [2]], [0, 0, 0, 1, 1, 1]
    logistic = LogisticRegression().fit(
        logistic_x, logistic_y, epochs=500,
        learning_rate=0.1, optimizer="adam",
    )
    print(
        "logistic classes/final BCE:",
        logistic.predict_classes(logistic_x), logistic.loss_history_[-1],
    )
    comparison = {
        "Batch GD / 0.0005": BatchGradientDescent(learning_rate=0.0005),
        "Momentum / 0.0001": Momentum(learning_rate=0.0001, beta=0.8),
        "Adam / 0.01": Adam(learning_rate=0.01),
        "Adam / 0.03": Adam(learning_rate=0.03),
    }
    paths = {
        label: optimize(rosenbrock, rosenbrock_gradient, [-1.2, 1.0], rule, 2000)
        for label, rule in comparison.items()
    }
    path = paths["Adam / 0.03"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_optimization_path(
        rosenbrock,
        path,
        x_bounds=(-2, 2),
        y_bounds=(-1, 3),
        output=args.output_dir / "rosenbrock_path.png",
        show=args.show,
    )
    loss_series = {
        label: [rosenbrock(point) for point in points]
        for label, points in paths.items()
    }
    plot_loss_curves(
        loss_series,
        output=args.output_dir / "optimizer_comparison.png",
        show=args.show,
    )
    plot_loss_curves(
        {"Linear regression": linear.loss_history_, "Logistic regression": logistic.loss_history_},
        output=args.output_dir / "model_loss_curves.png", show=args.show,
    )
    print("saved visualization files in", args.output_dir)


if __name__ == "__main__":
    main()
