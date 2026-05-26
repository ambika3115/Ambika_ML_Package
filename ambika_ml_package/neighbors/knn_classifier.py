import numpy as np
from ambika_ml_package.neighbors.distance import city_block

class KNNClassifier:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X = self._normalize(X)
        self.y = y
        return self

    def _normalize(self, X):
        return (X - X.mean(axis=0)) / X.std(axis=0)

    def predict(self, X):
        X = self._normalize(X)
        preds = []

        for x in X:
            distances = [city_block(x, xi) for xi in self.X]
            idx = np.argsort(distances)[:self.k]
            labels = self.y[idx]
            preds.append(np.bincount(labels).argmax())

        return np.array(preds)