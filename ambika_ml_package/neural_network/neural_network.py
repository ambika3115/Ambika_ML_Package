import numpy as np
from ambika_ml_package.neural_network.activations import sigmoid

class HebbianNN:
    def __init__(self, lr=0.01, epsilon=0.001):
        self.lr = lr
        self.epsilon = epsilon

    def fit(self, X, y):
        X = self._normalize(X)

        self.w = np.random.randn(X.shape[1])

        max_iter = 1000   
        for i in range(max_iter):   
            pred = sigmoid(X @ self.w)

            delta = y - pred

            # stopping condition
            if np.mean(np.abs(delta)) < self.epsilon:
                break

            # weight update
            self.w = self.w + self.lr * np.mean(delta) * np.mean(X, axis=0)

        return self

    def predict(self, X):
        X = self._normalize(X)
        return sigmoid(X @ self.w)

    def _normalize(self, X):
        return (X - X.mean(axis=0)) / X.std(axis=0)