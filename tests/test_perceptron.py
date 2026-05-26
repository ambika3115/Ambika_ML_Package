import numpy as np
import pytest
from ambika_ml_package.neural_network.perceptron import Perceptron


# -----------------------------
# Generate synthetic dataset
# -----------------------------
def generate_data(n_samples=100):
    np.random.seed(42)

    X = np.random.randn(n_samples, 2)

    # linearly separable rule (not hard-coded table)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    return X, y


class TestPerceptron:

    def test_shape_consistency(self):
        X, y = generate_data()

        model = Perceptron(lr=0.01, n_iter=500)
        model.fit(X, y)

        preds = model.predict(X)

        assert preds.shape == y.shape


    def test_model_learns_pattern(self):
        X, y = generate_data()

        model = Perceptron(lr=0.01, n_iter=1000)
        model.fit(X, y)

        preds = model.predict(X)

        # learning check (not exact accuracy requirement)
        accuracy = np.mean((preds > 0.5).astype(int) == y)

        assert accuracy > 0.7


    def test_loss_reduction(self):
        X, y = generate_data()

        model = Perceptron(lr=0.01, n_iter=200)
        model.fit(X, y)

        loss_history = model.get_loss_history()

        assert loss_history[-1] <= loss_history[0]


    def test_prediction_runs_without_error(self):
        X, y = generate_data()

        model = Perceptron()
        model.fit(X, y)

        try:
            model.predict(X)
        except Exception:
            pytest.fail("Prediction failed unexpectedly")