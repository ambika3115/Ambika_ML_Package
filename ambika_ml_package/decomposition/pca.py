import numpy as np
import pandas as pd

class PCA:
    def __init__(self, n_components=2):
        self.n_components = n_components

    # 1 + 2
    def fit_transform(self, X):
        self.df = pd.DataFrame(X)

        X = (X - X.mean(axis=0)) / X.std(axis=0)

        # 3 covariance + eigen
        cov = np.cov(X.T)
        eig_vals, eig_vecs = np.linalg.eig(cov)

        # 4 components
        idx = np.argsort(eig_vals)[::-1]
        eig_vecs = eig_vecs[:, idx]

        self.components = eig_vecs[:, :self.n_components]

        # 5 transform
        self.X_pca = X @ self.components

        return self.X_pca

    def explained_variance(self, X):
        cov = np.cov(X.T)
        eig_vals, _ = np.linalg.eig(cov)
        return eig_vals / eig_vals.sum()