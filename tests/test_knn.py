#----------------------------------------
#      Tests for KNN module
#----------------------------------------
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest

from ambika_ml_package.neighbors.knn_classifier import KNNClassifier


np.random.seed(1)

X = np.random.randn(80, 2)
y = (X[:,0] + X[:,1] > 0).astype(int)


class TestKNNClassifier:
    def test_fit_predict_shape(self):
        m = KNNClassifier(k=3)
        m.fit(X, y)
        assert m.predict(X).shape == (80,)

    def test_accuracy_basic(self):
        m = KNNClassifier(k=3)
        m.fit(X, y)
        preds = m.predict(X)
        assert np.mean(preds == y) >= 0.5