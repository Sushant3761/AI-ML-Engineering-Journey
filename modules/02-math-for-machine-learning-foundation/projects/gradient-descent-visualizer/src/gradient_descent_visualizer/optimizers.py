"""Stateful, from-scratch parameter update rules."""

from __future__ import annotations

from numbers import Real
from typing import Sequence

from ._validation import Vector, scalar, vector


class Optimizer:
    """Basic gradient descent rule: subtract learning-rate-scaled gradients."""
    def __init__(self, learning_rate: float = 0.01) -> None:
        self.learning_rate = scalar(learning_rate, name="learning_rate", positive=True)
        self.iteration = 0

    def update(self, parameters: Sequence[Real], gradients: Sequence[Real]) -> Vector:
        point, grad = vector(parameters, name="parameters"), vector(gradients, name="gradients")
        if len(point) != len(grad):
            raise ValueError("parameters and gradients must have equal length")
        updated = vector(
            [p - self.learning_rate * g for p, g in zip(point, grad)],
            name="updated parameters",
        )
        self.iteration += 1
        return updated

    def reset(self) -> None:
        self.iteration = 0


class BatchGradientDescent(Optimizer):
    """Use the full-data mean gradient once per training epoch."""


class StochasticGradientDescent(Optimizer):
    """Use a single-example gradient for each parameter update."""


class MiniBatchGradientDescent(Optimizer):
    """Use the mean gradient of a small batch for each parameter update."""


class Momentum(Optimizer):
    """Accumulate an exponentially weighted gradient velocity."""
    def __init__(self, learning_rate: float = 0.01, *, beta: float = 0.9) -> None:
        super().__init__(learning_rate)
        self.beta = scalar(beta, name="beta", nonnegative=True)
        if self.beta >= 1:
            raise ValueError("beta must be less than 1")
        self.velocity: Vector | None = None

    def update(self, parameters: Sequence[Real], gradients: Sequence[Real]) -> Vector:
        point, grad = vector(parameters, name="parameters"), vector(gradients, name="gradients")
        if len(point) != len(grad):
            raise ValueError("parameters and gradients must have equal length")
        if self.velocity is None:
            self.velocity = [0.0] * len(point)
        if len(self.velocity) != len(point):
            raise ValueError("parameter dimension changed; call reset() before reusing optimizer")
        velocity = vector(
            [self.beta * v + g for v, g in zip(self.velocity, grad)],
            name="momentum velocity",
        )
        updated = vector(
            [p - self.learning_rate * v for p, v in zip(point, velocity)],
            name="updated parameters",
        )
        self.velocity = velocity
        self.iteration += 1
        return updated

    def reset(self) -> None:
        super().reset()
        self.velocity = None


class Adam(Optimizer):
    """Adaptive moment estimation with first- and second-moment correction."""
    def __init__(
        self,
        learning_rate: float = 0.001,
        *,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate)
        self.beta1 = scalar(beta1, name="beta1", nonnegative=True)
        self.beta2 = scalar(beta2, name="beta2", nonnegative=True)
        if self.beta1 >= 1 or self.beta2 >= 1:
            raise ValueError("beta1 and beta2 must be less than 1")
        self.epsilon = scalar(epsilon, name="epsilon", positive=True)
        self.first_moment: Vector | None = None
        self.second_moment: Vector | None = None

    def update(self, parameters: Sequence[Real], gradients: Sequence[Real]) -> Vector:
        point, grad = vector(parameters, name="parameters"), vector(gradients, name="gradients")
        if len(point) != len(grad):
            raise ValueError("parameters and gradients must have equal length")
        if self.first_moment is None:
            self.first_moment, self.second_moment = [0.0] * len(point), [0.0] * len(point)
        if len(self.first_moment) != len(point):
            raise ValueError("parameter dimension changed; call reset() before reusing optimizer")
        assert self.second_moment is not None
        next_iteration = self.iteration + 1
        first = vector(
            [self.beta1 * m + (1 - self.beta1) * g for m, g in zip(self.first_moment, grad)],
            name="Adam first moment",
        )
        second = vector(
            [self.beta2 * v + (1 - self.beta2) * g * g for v, g in zip(self.second_moment, grad)],
            name="Adam second moment",
        )
        corrected_m = [m / (1 - self.beta1 ** next_iteration) for m in first]
        corrected_v = [v / (1 - self.beta2 ** next_iteration) for v in second]
        updated = vector(
            [
                p - self.learning_rate * m / (v ** 0.5 + self.epsilon)
                for p, m, v in zip(point, corrected_m, corrected_v)
            ],
            name="updated parameters",
        )
        self.first_moment, self.second_moment = first, second
        self.iteration = next_iteration
        return updated

    def reset(self) -> None:
        super().reset()
        self.first_moment = self.second_moment = None
