"""Input validation shared by the pure-Python algorithms."""

from __future__ import annotations

from math import isfinite
from numbers import Real
from typing import Sequence

Vector = list[float]
Matrix = list[list[float]]


def vector(values: Sequence[Real], *, name: str = "vector", allow_empty: bool = False) -> Vector:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a numeric sequence")
    try:
        result = list(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be a numeric sequence") from exc
    if any(isinstance(item, bool) or not isinstance(item, Real) for item in result):
        raise TypeError(f"{name} must contain real numbers")
    try:
        result = [float(item) for item in result]
    except OverflowError as exc:
        raise ValueError(f"{name} values must be finite") from exc
    if not result and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    if not all(isfinite(item) for item in result):
        raise ValueError(f"{name} must contain only finite numbers")
    return result


def matrix(values: Sequence[Sequence[Real]], *, name: str = "matrix") -> Matrix:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a two-dimensional numeric sequence")
    rows = [vector(row, name=f"{name} row {i}") for i, row in enumerate(values)]
    if not rows:
        raise ValueError(f"{name} must contain at least one row")
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"{name} must be rectangular")
    return rows


def scalar(value: Real, *, name: str, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def positive_integer(value: Real, *, name: str) -> int:
    """Validate a positive integer without silently truncating fractions."""
    number = scalar(value, name=name, positive=True)
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(number)
