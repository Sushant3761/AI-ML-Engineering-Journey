import math

import pytest

from gradient_descent_visualizer import LinearRegression, LogisticRegression


def test_linear_regression_converges_on_exact_line():
    features = [[float(i)] for i in range(8)]
    targets = [3 * row[0] - 2 for row in features]
    model = LinearRegression().fit(features, targets, epochs=1200, learning_rate=0.02)
    assert model.predict([[8], [9]]) == pytest.approx([22, 25], abs=1e-4)
    assert model.loss_history_[-1] < model.loss_history_[0] * 1e-6


def test_logistic_regression_separates_binary_examples():
    features = [[-3], [-2], [-1], [1], [2], [3]]
    targets = [0, 0, 0, 1, 1, 1]
    model = LogisticRegression().fit(
        features, targets, epochs=500, learning_rate=0.1, optimizer="adam"
    )
    assert model.predict_classes([[-2], [2]]) == [0, 1]
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_sgd_and_minibatch_training_and_stable_sigmoid():
    x, y = [[0.0], [1.0], [2.0], [3.0]], [1.0, 3.0, 5.0, 7.0]
    for optimizer, batch_size in [("sgd", 1), ("mini_batch", 2), ("momentum", 1)]:
        model = LinearRegression().fit(
            x, y, epochs=250, learning_rate=0.01,
            optimizer=optimizer, batch_size=batch_size,
        )
        assert model.loss_history_[-1] < model.loss_history_[0]
    classifier = LogisticRegression().fit([[-1000], [1000]], [0, 1], epochs=1)
    probs = classifier.predict([[-1000], [1000]])
    assert all(math.isfinite(value) for value in probs)


@pytest.mark.parametrize("fit_args", [
    ([], []),
    ([[1], [2]], [1]),
    ([[1]], [2]),
])
def test_model_rejects_invalid_training_data(fit_args):
    with pytest.raises((TypeError, ValueError)):
        LogisticRegression().fit(*fit_args)


def test_prediction_requires_fit_and_matching_feature_dimension():
    model = LinearRegression()
    with pytest.raises(ValueError, match="not fitted"):
        model.predict([[1]])
    model.fit([[1], [2]], [2, 4], epochs=5)
    with pytest.raises(ValueError, match="dimension"):
        model.predict([[1, 2]])


def test_epoch_and_batch_sizes_must_be_integers():
    with pytest.raises(ValueError, match="integer"):
        LinearRegression().fit([[1], [2]], [1, 2], epochs=1.5)
    with pytest.raises(ValueError, match="integer"):
        LinearRegression().fit(
            [[1], [2]], [1, 2], epochs=2,
            optimizer="mini_batch", batch_size=1.5,
        )


def test_stochastic_order_is_reproducible_for_a_fixed_seed():
    features = [[float(i)] for i in range(8)]
    targets = [float((i * 7) % 5) for i in range(8)]
    first = LinearRegression().fit(
        features, targets, epochs=20, learning_rate=0.001, optimizer="sgd", seed=42
    )
    second = LinearRegression().fit(
        features, targets, epochs=20, learning_rate=0.001, optimizer="sgd", seed=42
    )
    assert first.loss_history_ == second.loss_history_
    assert first.weights_ == second.weights_
