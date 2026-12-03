# Gradient Descent Visualizer

An educational library for exploring numerical gradients, loss functions, gradient descent variants, and small regression models. Optimization and model training use Python lists and loops; NumPy and machine-learning libraries are not runtime dependencies. Matplotlib is imported only by the optional plotting module.

## Learning objectives

- Relate a loss surface's gradient to iterative parameter updates.
- Compare full-data, per-example, and mini-batch updates, including momentum and Adam.
- Connect analytical gradients to finite-difference checks.
- Observe how learning rate and optimizer choice affect convergence.
- Train and inspect simple regression models without an ML framework.

## Features

- Centered finite-difference gradient approximation and analytical Rosenbrock gradient.
- Mean squared error, binary cross-entropy, and the two-dimensional Rosenbrock function.
- Batch, stochastic, and mini-batch gradient descent, momentum, and Adam update rules.
- Linear regression and binary logistic regression trained from scratch.
- Loss history plots and contour plots with parameter trajectories.

## Mathematical foundations

For an objective J(theta), centered finite differences estimate each partial derivative as `dJ/dtheta_i ~= (J(theta + h e_i) - J(theta - h e_i)) / (2h)`.

Gradient descent updates `theta_(t+1) = theta_t - eta * grad J(theta_t)`, where eta is the learning rate. Batch descent uses the mean gradient over all examples. Stochastic descent updates from one example at a time. Mini-batch descent averages a selected subset. Momentum uses `v_t = beta v_(t-1) + g_t`, then `theta_(t+1) = theta_t - eta v_t`. Adam maintains `m_t = beta1*m_(t-1) + (1-beta1)*g_t` and `v_t = beta2*v_(t-1) + (1-beta2)*g_t^2`; it corrects initialization bias with `mhat=m_t/(1-beta1^t)` and `vhat=v_t/(1-beta2^t)`, then updates `theta -= eta*mhat/(sqrt(vhat)+epsilon)`.

For regression, `MSE = (1/m) sum (prediction - target)^2`; its output gradient is `2(prediction-target)`. Logistic regression uses `sigmoid(z) = 1/(1+exp(-z))` and binary cross-entropy. The sigmoid/BCE composition has logit derivative `probability - target`. Binary cross-entropy clips probabilities by epsilon to keep logarithms finite. Rosenbrock's function is `(a-x)^2 + b(y-x^2)^2`; its minimum is `(a, a^2)` with value zero. Its analytical gradient supports direct optimizer-path comparisons.

## Architecture

```text
src/gradient_descent_visualizer/
├── _validation.py    finite scalar, vector, and matrix checks
├── gradients.py     numerical gradient approximation
├── losses.py        MSE, binary cross-entropy, Rosenbrock
├── optimizers.py    update rules and optimizer state
├── models.py        linear and logistic regression
└── visualization.py Matplotlib loss and contour plots
tests/               algorithm, model, invalid-input, and reference tests
examples/demo.py     model training and Rosenbrock visualization
```

## Installation and usage

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
python -m pip install -e ".[test,visualization]"
```

```python
from gradient_descent_visualizer import LinearRegression, LogisticRegression

model = LinearRegression().fit([[0], [1], [2]], [1, 3, 5], epochs=500, learning_rate=0.05)
print(model.predict([[3]]))

classifier = LogisticRegression().fit(
    [[-2], [-1], [1], [2]], [0, 0, 1, 1], epochs=300, learning_rate=0.1, optimizer="adam"
)
print(classifier.predict_classes([[-1.5], [1.5]]))
```

Optimizer names accepted by `fit` are `batch`, `sgd`, `mini_batch`, `momentum`, and `adam`; `batch_size` controls mini-batch size. SGD and mini-batch shuffling are deterministic by default (`seed=0`) and can be disabled. Run `python examples/demo.py` from the project directory to save `optimizer_comparison.png`, `model_loss_curves.png`, and `rosenbrock_path.png` under `outputs/`; the comparison covers multiple optimizers and learning rates. Add `--show` to open the plots interactively.

## Testing

```bash
python -m pip install -e ".[test]"
python -m pytest
```

Tests verify gradients, loss values, optimizer updates, model convergence, invalid inputs, and numerical stability. NumPy comparisons are confined to independent test references; the library has no NumPy import.

## Limitations

- This teaching implementation targets small datasets, not high-performance training.
- Inputs are in-memory sequences; there is no feature scaling, missing-value handling, regularization, multiclass classification, or data loader.
- Convergence depends on feature scales, learning rate, and data. Models initialize coefficients to zero and have no early stopping.
- Plotting requires optional Matplotlib and the surface plot supports two parameters.
