#--------------------------------------------------------------
#              Tests for linear_models module
#--------------------------------------------------------------
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest

from ambika_ml_package.linear_models.linear_regression import LinearRegression
from ambika_ml_package.linear_models.ridge import RidgeRegression
from ambika_ml_package.linear_models.lasso import LassoRegression
from ambika_ml_package.linear_models.forward_selection import forward_selection
from ambika_ml_package.linear_models.backward_elimination import backward_elimination


np.random.seed(42)
X = np.random.randn(100, 3)
y = 3*X[:,0] + 2*X[:,1] - X[:,2] + np.random.randn(100)*0.1


# ---------------- Linear Regression ----------------
class TestLinearRegression:
    def test_fit_predict_shape(self):
        m = LinearRegression()
        m.fit(X, y)
        assert m.predict(X).shape == (100,)

    def test_not_fitted_raises(self):
        with pytest.raises(Exception):
            LinearRegression().predict(X)


# ---------------- Ridge ----------------
class TestRidge:
    def test_fit_predict(self):
        m = RidgeRegression(alpha=1.0)
        m.fit(X, y)
        assert m.predict(X).shape == (100,)


# ---------------- Lasso ----------------
class TestLasso:
    def test_fit_predict(self):
        m = LassoRegression(alpha=0.01)
        m.fit(X, y)
        assert m.predict(X).shape == (100,)


# ---------------- Feature Selection ----------------
class TestFeatureSelection:
    def test_forward_selection_runs(self):
        selected = forward_selection(X, y, LinearRegression())
        assert len(selected) > 0

    def test_backward_elimination_runs(self):
        selected = backward_elimination(X, y)
        assert len(selected) >= 1