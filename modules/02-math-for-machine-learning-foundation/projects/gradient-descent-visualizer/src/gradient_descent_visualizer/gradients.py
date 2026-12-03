"""Numerical gradient approximation and elementary gradient helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from numbers import Real

from ._validation import Vector, scalar, vector


def numerical_gradient(
    function: Callable[[Vector], float],
    parameters: Sequence[Real],
    *,
    step: float = 1e-6,
) -> Vector:
    """Estimate each partial derivative with a centered finite difference."""
    point = vector(parameters, name="parameters")
    h = scalar(step, name="step", positive=True)
    result = []
    for index in range(len(point)):
        plus, minus = point.copy(), point.copy()
        plus[index] += h
        minus[index] -= h
        plus_value = scalar(function(plus), name="function value")
        minus_value = scalar(function(minus), name="function value")
        result.append((plus_value - minus_value) / (2 * h))
    return vector(result, name="numerical gradient")
