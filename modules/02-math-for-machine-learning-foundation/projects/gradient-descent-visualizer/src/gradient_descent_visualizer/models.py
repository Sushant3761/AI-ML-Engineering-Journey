"""Linear and logistic regression trained with the project optimizers."""

from __future__ import annotations

from collections.abc import Sequence
from math import exp
from numbers import Real
from random import Random

from ._validation import Matrix, Vector, matrix, positive_integer, scalar, vector
from .losses import binary_cross_entropy, mean_squared_error
from .optimizers import (
    Adam,
    BatchGradientDescent,
    MiniBatchGradientDescent,
    Momentum,
    Optimizer,
    StochasticGradientDescent,
)


def _sigmoid(value: float) -> float:
    # Two branches avoid overflow for large-magnitude logits.
    if value >= 0:
        z = exp(-value)
        return 1 / (1 + z)
    z = exp(value)
    return z / (1 + z)


class _GradientModel:
    """Shared batch construction, optimizer loop, and prediction plumbing."""

    classification = False

    def __init__(self) -> None:
        self.weights_: Vector | None = None
        self.bias_: float | None = None
        self.loss_history_: list[float] = []

    def _probability(self, score: float) -> float:
        return score

    def fit(
        self, features: Sequence[Sequence[Real]], targets: Sequence[Real], *, epochs: int = 100,
        learning_rate: float = 0.01, optimizer: str | Optimizer = "batch", batch_size: int = 1,
        shuffle: bool = True, seed: int | None = 0,
    ) -> "_GradientModel":
        """Fit the model and retain one full-data loss value per epoch."""
        x, y = matrix(features, name="features"), vector(targets, name="targets")
        if len(x) != len(y):
            raise ValueError("features and targets must contain the same number of samples")
        if self.classification and any(label not in (0, 1) for label in y):
            raise ValueError("logistic regression targets must be 0 or 1")
        epochs = positive_integer(epochs, name="epochs")
        size = positive_integer(batch_size, name="batch_size")
        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a boolean")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError("seed must be an integer or None")
        self.weights_, self.bias_ = [0.0] * len(x[0]), 0.0
        self.loss_history_ = []
        if isinstance(optimizer, str):
            choices = {
                "batch": BatchGradientDescent,
                "sgd": StochasticGradientDescent,
                "mini_batch": MiniBatchGradientDescent,
                "momentum": Momentum,
                "adam": Adam,
            }
            if optimizer not in choices:
                names = ", ".join(choices)
                raise ValueError(f"unknown optimizer {optimizer!r}; choose from {names}")
            update_rule = choices[optimizer](learning_rate)
        elif isinstance(optimizer, Optimizer):
            update_rule = optimizer
        else:
            raise TypeError("optimizer must be a supported name or Optimizer instance")
        rng = Random(seed)
        indices = list(range(len(x)))
        for _ in range(epochs):
            per_sample_optimizer = isinstance(
                update_rule,
                (StochasticGradientDescent, MiniBatchGradientDescent),
            )
            if per_sample_optimizer and shuffle:
                rng.shuffle(indices)
            if isinstance(update_rule, BatchGradientDescent):
                batch = len(x)
            elif isinstance(update_rule, StochasticGradientDescent):
                batch = 1
            else:
                batch = size
            for start in range(0, len(x), batch):
                selected = indices[start:start + batch]
                grad_w = [0.0] * len(self.weights_)
                grad_b = 0.0
                for index in selected:
                    score = sum(
                        weight * feature
                        for weight, feature in zip(self.weights_, x[index])
                    ) + self.bias_
                    prediction = self._probability(score)
                    error = prediction - y[index]
                    if self.classification:
                        # Derivative of BCE composed with sigmoid: (p-y) x.
                        factor = error
                    else:
                        # d/dw mean squared error: 2 (prediction-y) x.
                        factor = 2 * error
                    grad_w = [g + factor * value for g, value in zip(grad_w, x[index])]
                    grad_b += factor
                count = len(selected)
                grad_w = [value / count for value in grad_w]
                grad_b /= count
                params = self.weights_ + [self.bias_]
                updated = update_rule.update(params, grad_w + [grad_b])
                self.weights_, self.bias_ = updated[:-1], updated[-1]
            self.loss_history_.append(self._loss(x, y))
        return self

    def _loss(self, x: Matrix, y: Vector) -> float:
        predictions = self._predict_validated(x)
        if self.classification:
            return binary_cross_entropy(y, predictions)
        return mean_squared_error(y, predictions)

    def _predict_validated(self, x: Matrix) -> Vector:
        if self.weights_ is None or self.bias_ is None:
            raise ValueError("model is not fitted")
        if any(len(row) != len(self.weights_) for row in x):
            raise ValueError("feature dimension does not match fitted model")
        scores = [sum(w * value for w, value in zip(self.weights_, row)) + self.bias_ for row in x]
        return [_sigmoid(value) for value in scores] if self.classification else scores

    def predict(self, features: Sequence[Sequence[Real]]) -> Vector:
        """Predict a numeric target or positive-class probability per row."""
        return self._predict_validated(matrix(features, name="features"))


class LinearRegression(_GradientModel):
    """Linear regression minimized by gradient descent on mean squared error."""


class LogisticRegression(_GradientModel):
    """Binary logistic regression minimized by gradient descent on cross-entropy."""

    classification = True

    def _probability(self, score: float) -> float:
        return _sigmoid(score)

    def predict_classes(
        self,
        features: Sequence[Sequence[Real]],
        *,
        threshold: float = 0.5,
    ) -> list[int]:
        """Classify rows by thresholding predicted positive-class probabilities."""
        cutoff = scalar(threshold, name="threshold")
        if not 0 <= cutoff <= 1:
            raise ValueError("threshold must be between 0 and 1")
        return [int(value >= cutoff) for value in self.predict(features)]
