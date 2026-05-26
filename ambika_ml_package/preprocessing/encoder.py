import numpy as np
import pandas as pd

class LabelEncoder:
    def __init__(self):
        self.classes_ = None
        self.mapping = {}

    def fit(self, X):
        # X should be 1D array-like
        self.classes_ = np.unique(X)
        self.mapping = {val: idx for idx, val in enumerate(self.classes_)}
        return self

    def transform(self, X):
        return np.array([self.mapping[val] for val in X])

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        inv_map = {v: k for k, v in self.mapping.items()}
        return np.array([inv_map[val] for val in X])


class OneHotEncoder:
    def __init__(self):
        self.categories_ = None

    def fit(self, X):
        # X should be 1D categorical array
        self.categories_ = np.unique(X)
        return self

    def transform(self, X):
        X = np.array(X)
        one_hot = np.zeros((len(X), len(self.categories_)))

        for i, val in enumerate(X):
            idx = np.where(self.categories_ == val)[0][0]
            one_hot[i, idx] = 1

        return one_hot

    def fit_transform(self, X):
        return self.fit(X).transform(X)