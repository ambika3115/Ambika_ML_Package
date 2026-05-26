#-----------------------------------------------
#                Tests for PCA module
#-----------------------------------------------
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest

from ambika_ml_package.decomposition.pca import PCA


np.random.seed(0)
X = np.random.randn(80, 5)


class TestPCA:
    def test_fit_transform_shape(self):
        pca = PCA(n_components=2)
        Z = pca.fit_transform(X)
        assert Z.shape == (80, 2)

    def test_components_exist(self):
        pca = PCA(n_components=3)
        Z = pca.fit_transform(X)
        assert pca.components.shape[1] == 3