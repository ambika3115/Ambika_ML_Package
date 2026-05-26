import numpy as np

def multicollinearity(X):
    corr = np.corrcoef(X.T)
    return corr

def residuals(y, y_pred):
    return y - y_pred