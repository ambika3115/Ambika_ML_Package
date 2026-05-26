import numpy as np
from ambika_ml_package.base.base_estimator import BaseEstimator

class LinearRegression(BaseEstimator):
    def __init__(self, lr=0.01, n_iter=1000):
        self.lr = lr
        self.n_iter = n_iter

    # 1 + 2 Add intercept + OLS
    def fit(self, X, y):
        X = self._add_intercept(X)
        self.w = np.linalg.inv(X.T @ X) @ X.T @ y
        return self

    def predict(self, X):
        X = self._add_intercept(X)
        return X @ self.w

    def _add_intercept(self, X):
        return np.c_[np.ones(X.shape[0]), X]