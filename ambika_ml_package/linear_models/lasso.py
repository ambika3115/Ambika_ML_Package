import numpy as np

class LassoRegression:
    def __init__(self, lr=0.01, alpha=0.1, n_iter=1000):
        self.lr = lr
        self.alpha = alpha
        self.n_iter = n_iter

    def fit(self, X, y):
        X = np.c_[np.ones(X.shape[0]), X]
        self.w = np.zeros(X.shape[1])

        for _ in range(self.n_iter):
            y_pred = X @ self.w
            dw = (X.T @ (y_pred - y)) / len(y)

            # L1 penalty
            dw += self.alpha * np.sign(self.w)

            self.w -= self.lr * dw
        return self

    def predict(self, X):
        X = np.c_[np.ones(X.shape[0]), X]
        return X @ self.w