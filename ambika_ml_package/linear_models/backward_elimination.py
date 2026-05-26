import numpy as np

def backward_elimination(X, y, threshold=0.05):
    features = list(range(X.shape[1]))

    while len(features) > 0:
        best_corr = np.abs(np.corrcoef(X[:, features].T, y)[:-1, -1])
        min_idx = np.argmin(best_corr)

        if best_corr[min_idx] < threshold:
            features.pop(min_idx)
        else:
            break

    return features