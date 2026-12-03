import math

import pytest

from gradient_descent_visualizer import (
    Adam, BatchGradientDescent, MiniBatchGradientDescent, Momentum,
    StochasticGradientDescent, binary_cross_entropy, mean_squared_error,
    numerical_gradient, rosenbrock, rosenbrock_gradient,
)


def test_numerical_gradient_matches_known_derivatives():
    gradient = numerical_gradient(lambda p: p[0] ** 2 + 3 * p[1] ** 2, [2, -1])
    assert gradient == pytest.approx([4, -6], abs=1e-8)


def test_losses_and_rosenbrock_gradient():
    assert mean_squared_error([1, 3], [2, 1]) == 2.5
    expected_bce = -(math.log(0.8) + math.log(0.75)) / 2
    assert binary_cross_entropy([1, 0], [0.8, 0.25]) == pytest.approx(expected_bce)
    assert rosenbrock([1, 1]) == 0
    assert rosenbrock_gradient([1, 1]) == [0, 0]
    point = [-0.5, 1.2]
    numerical = numerical_gradient(rosenbrock, point)
    assert rosenbrock_gradient(point) == pytest.approx(numerical, abs=1e-5)


@pytest.mark.parametrize(
    "optimizer",
    [BatchGradientDescent, StochasticGradientDescent, MiniBatchGradientDescent],
)
def test_basic_optimizer_update(optimizer):
    instance = optimizer(learning_rate=0.1)
    assert instance.update([1, -2], [2, -3]) == pytest.approx([0.8, -1.7])
    assert instance.iteration == 1


def test_momentum_and_adam_updates_and_reset():
    momentum = Momentum(learning_rate=0.1, beta=0.5)
    assert momentum.update([1], [2]) == pytest.approx([0.8])
    assert momentum.update([0.8], [2]) == pytest.approx([0.5])
    momentum.reset()
    assert momentum.iteration == 0
    adam = Adam(learning_rate=0.1)
    assert adam.update([1], [2]) == pytest.approx([0.9])
    assert adam.iteration == 1


def test_adam_bias_correction_and_optimizer_failure_does_not_advance_state():
    adam = Adam(learning_rate=0.1, beta1=0.9, beta2=0.999, epsilon=1e-8)
    assert adam.update([1], [2]) == pytest.approx([0.9], abs=1e-7)
    assert adam.update([0.9], [2]) == pytest.approx([0.8], abs=1e-7)
    with pytest.raises(ValueError, match="finite"):
        adam.update([0.8], [1e308])
    assert adam.iteration == 2


@pytest.mark.parametrize("call", [
    lambda: mean_squared_error([1], [1, 2]),
    lambda: binary_cross_entropy([2], [0.5]),
    lambda: rosenbrock([1, 2, 3]),
    lambda: numerical_gradient(lambda p: p[0], [1], step=0),
    lambda: BatchGradientDescent().update([1], [1, 2]),
    lambda: Adam(beta1=1),
])
def test_invalid_inputs_raise(call):
    with pytest.raises((TypeError, ValueError)):
        call()


def test_non_finite_values_rejected():
    with pytest.raises(ValueError, match="finite"):
        mean_squared_error([1], [math.inf])


def test_overflowing_loss_and_optimizer_result_fail_clearly():
    with pytest.raises(ValueError, match="overflowed|finite"):
        mean_squared_error([1e308], [-1e308])
    optimizer = BatchGradientDescent(learning_rate=2)
    with pytest.raises(ValueError, match="finite"):
        optimizer.update([1e308], [-1e308])
    assert optimizer.iteration == 0
