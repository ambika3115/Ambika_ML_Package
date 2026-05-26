import numpy as np

def train_test_split(X, y, test_size=0.2):
    idx = np.arange(len(X))
    np.random.shuffle(idx)

    split = int(len(X) * (1 - test_size))

    return X[idx[:split]], X[idx[split:]], y[idx[:split]], y[idx[split:]]