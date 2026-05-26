#----------------------------------------------------------------
#                Tests for Neural Network module
#----------------------------------------------------------------
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest

from ambika_ml_package.neural_network.neural_network import HebbianNN


np.random.seed(7)

X = np.random.randn(100, 3)
y = 2*X[:,0] - X[:,1] + np.random.randn(100)*0.3


class TestNeuralNetwork:
    def test_predict_shape(self):
        m = HebbianNN(lr=0.01, epsilon=0.01)
        m.fit(X, y)
        assert m.predict(X).shape == (100,)

    def test_not_fitted_raises(self):
        with pytest.raises(Exception):
            HebbianNN().predict(X)

    def test_training_runs(self):
        m = HebbianNN(lr=0.01, epsilon=0.01)
        m.fit(X, y)
        assert True
