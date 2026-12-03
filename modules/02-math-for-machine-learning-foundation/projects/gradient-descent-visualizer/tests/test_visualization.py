import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from gradient_descent_visualizer.visualization import plot_loss_curves, plot_optimization_path


def test_plot_helpers_create_files(tmp_path):
    loss_path = tmp_path / "loss.png"
    surface_path = tmp_path / "surface.png"
    figure, _ = plot_loss_curves({"run": [3, 2, 1]}, output=loss_path)
    assert loss_path.exists()
    import matplotlib.pyplot as plt
    plt.close(figure)
    objective = lambda point: point[0] ** 2 + point[1] ** 2
    figure, _ = plot_optimization_path(
        objective, [[1, 1], [0, 0]], resolution=10, output=surface_path
    )
    assert surface_path.exists()
    plt.close(figure)


def test_plot_validation_rejects_empty_histories_and_fractional_resolution():
    with pytest.raises(ValueError, match="at least one"):
        plot_loss_curves({})
    with pytest.raises(ValueError, match="integer"):
        plot_optimization_path(lambda p: p[0] ** 2 + p[1] ** 2, [[1, 1]], resolution=2.5)
