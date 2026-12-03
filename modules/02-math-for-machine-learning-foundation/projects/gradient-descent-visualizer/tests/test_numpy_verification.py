import numpy as np
import pytest

from gradient_descent_visualizer import LinearRegression, mean_squared_error, rosenbrock_gradient


def test_mse_against_numpy_reference():
    actual = mean_squared_error([1.0, -2.0, 3.5], [0.5, -1.0, 4.0])
    expected = np.mean((np.array([1.0, -2.0, 3.5]) - np.array([0.5, -1.0, 4.0])) ** 2)
    assert actual == pytest.approx(float(expected))


def test_linear_regression_prediction_against_known_numpy_fit():
    x = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
    y = np.array([2.0, -1.0, 1.0, 3.0, 3.0])
    model = LinearRegression().fit(x.tolist(), y.tolist(), epochs=5000, learning_rate=0.03)
    design = np.column_stack([x, np.ones(len(x))])
    expected = np.linalg.lstsq(design, y, rcond=None)[0]
    actual = model.predict([[0.5, 0.5], [1.5, 1.0]])
    query = np.array([[0.5, 0.5], [1.5, 1.0]])
    expected_predictions = np.column_stack([query, np.ones(2)]) @ expected
    assert actual == pytest.approx(expected_predictions.tolist(), abs=1e-5)


def test_rosenbrock_gradient_matches_numpy_finite_difference():
    point = np.array([-0.3, 0.8])
    h = 1e-6
    expected = []
    for index in range(2):
        plus, minus = point.copy(), point.copy()
        plus[index] += h
        minus[index] -= h
        def f(p):
            x, y = p
            return (1 - x) ** 2 + 100 * (y - x**2) ** 2
        expected.append((f(plus) - f(minus)) / (2 * h))
    assert rosenbrock_gradient(point.tolist()) == pytest.approx(expected, abs=1e-6)
