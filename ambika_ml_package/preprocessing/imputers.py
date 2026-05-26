import numpy as np

class SimpleImputer:
    def __init__(self, strategy="mean"):
        self.strategy = strategy

    def fit(self, X):
        self.fill_values = []
        for i in range(X.shape[1]):
            col = X[:, i]
            if self.strategy == "mean":
                self.fill_values.append(np.nanmean(col))
            elif self.strategy == "median":
                self.fill_values.append(np.nanmedian(col))
        return self

    def transform(self, X):
        X = X.copy()
        for i in range(X.shape[1]):
            X[np.isnan(X[:, i]), i] = self.fill_values[i]
        return X