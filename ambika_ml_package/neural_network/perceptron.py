import numpy as np


class Perceptron:
    """
    Single-layer Perceptron using online learning rule.
    """

    def __init__(self, lr=0.01, n_iter=1000, epsilon=1e-3):
        self.lr = lr
        self.n_iter = n_iter
        self.epsilon = epsilon
        self.weights = None
        self.loss_history = []

    # -----------------------------
    # Step 1 + 2 + 3
    # -----------------------------
    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        # add bias column
        X = self._add_bias(X)

        n_samples, n_features = X.shape

        # initialize weights (0 to 1)
        self.weights = np.random.rand(n_features)

        # training loop
        for i in range(self.n_iter):

            # -----------------------------
            # Step 4: feed forward
            # -----------------------------
            y_pred = self._predict_raw(X)

            # -----------------------------
            # Step 5: error
            # -----------------------------
            error = y - y_pred

            loss = np.mean(np.abs(error))
            self.loss_history.append(loss)

            # -----------------------------
            # Step 6: stopping condition
            # -----------------------------
            if loss < self.epsilon:
                break

            # -----------------------------
            # Step 7: weight update (Hebbian-like rule)
            # w_new = w_old + lr * delta * X
            # -----------------------------
            delta = error
            self.weights += self.lr * np.dot(X.T, delta) / n_samples

        return self

    # -----------------------------
    # Step 4 helper
    # -----------------------------
    def _predict_raw(self, X):
        return np.dot(X, self.weights)

    # -----------------------------
    # bias handling
    # -----------------------------
    def _add_bias(self, X):
        return np.c_[np.ones(X.shape[0]), X]

    # -----------------------------
    # prediction
    # -----------------------------
    def predict(self, X):
        if self.weights is None:
            raise RuntimeError("Model is not trained yet. Call fit() first.")

        X = self._add_bias(np.array(X))
        return self._predict_raw(X)

    # -----------------------------
    # optional helper
    # -----------------------------
    def get_loss_history(self):
        return self.loss_history