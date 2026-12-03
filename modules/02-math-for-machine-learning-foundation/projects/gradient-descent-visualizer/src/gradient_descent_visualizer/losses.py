"""Loss functions used by the demonstrations and models."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
from math import log

from ._validation import scalar, vector


def _paired(
    targets: Sequence[Real],
    predictions: Sequence[Real],
) -> tuple[list[float], list[float]]:
    y, prediction = vector(targets, name="targets"), vector(predictions, name="predictions")
    if len(y) != len(prediction):
        raise ValueError("targets and predictions must have equal length")
    return y, prediction


def mean_squared_error(targets: Sequence[Real], predictions: Sequence[Real]) -> float:
    y, prediction = _paired(targets, predictions)
    try:
        result = sum((a - b) ** 2 for a, b in zip(y, prediction)) / len(y)
    except OverflowError as exc:
        raise ValueError("mean squared error overflowed; scale the inputs") from exc
    return scalar(result, name="mean squared error")


def binary_cross_entropy(
    targets: Sequence[Real],
    probabilities: Sequence[Real],
    *,
    epsilon: float = 1e-12,
) -> float:
    y, p = _paired(targets, probabilities)
    eps = scalar(epsilon, name="epsilon", positive=True)
    if eps >= 0.5:
        raise ValueError("epsilon must be less than 0.5")
    if any(label not in (0.0, 1.0) for label in y):
        raise ValueError("binary cross-entropy targets must be 0 or 1")
    if any(probability < 0 or probability > 1 for probability in p):
        raise ValueError("probabilities must be between 0 and 1")
    terms = (
        label * log(min(1 - eps, max(eps, probability)))
        + (1 - label) * log(min(1 - eps, max(eps, 1 - probability)))
        for label, probability in zip(y, p)
    )
    result = -sum(terms) / len(y)
    return scalar(result, name="binary cross-entropy")


def rosenbrock(parameters: Sequence[Real], *, a: float = 1.0, b: float = 100.0) -> float:
    point = vector(parameters, name="parameters")
    if len(point) != 2:
        raise ValueError("Rosenbrock function requires exactly two parameters")
    target, scale = scalar(a, name="a"), scalar(b, name="b", positive=True)
    x, y = point
    try:
        result = (target - x) ** 2 + scale * (y - x * x) ** 2
    except OverflowError as exc:
        raise ValueError("Rosenbrock loss overflowed; scale the parameters") from exc
    return scalar(result, name="Rosenbrock loss")


def rosenbrock_gradient(
    parameters: Sequence[Real],
    *,
    a: float = 1.0,
    b: float = 100.0,
) -> list[float]:
    point = vector(parameters, name="parameters")
    if len(point) != 2:
        raise ValueError("Rosenbrock function requires exactly two parameters")
    target, scale = scalar(a, name="a"), scalar(b, name="b", positive=True)
    x, y = point
    try:
        result = [-2 * (target - x) - 4 * scale * x * (y - x * x), 2 * scale * (y - x * x)]
    except OverflowError as exc:
        raise ValueError("Rosenbrock gradient overflowed; scale the parameters") from exc
    return vector(result, name="Rosenbrock gradient")
