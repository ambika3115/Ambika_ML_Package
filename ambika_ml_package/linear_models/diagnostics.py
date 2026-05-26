import numpy as np
from scipy.stats import shapiro

def normality_test(residuals):
    return shapiro(residuals)

def heteroscedasticity(residuals, X):
    return np.var(residuals) / np.mean(X)