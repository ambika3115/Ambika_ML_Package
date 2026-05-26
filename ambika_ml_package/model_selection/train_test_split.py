import numpy as np

# -----------------------------
# Basic Train-Test Split
# -----------------------------
def train_test_split(X, y, test_size=0.2, shuffle=True, random_state=None):
    """
    Splits dataset into training and testing sets
    """
    if random_state is not None:
        np.random.seed(random_state)

    X = np.array(X)
    y = np.array(y)

    indices = np.arange(len(X))

    if shuffle:
        np.random.shuffle(indices)

    split_idx = int(len(X) * (1 - test_size))

    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


# -----------------------------
# Stratified Train-Test Split
# (maintains class distribution)
# -----------------------------
def stratified_train_test_split(X, y, test_size=0.2, random_state=None):
    """
    Keeps class proportion same in train and test
    """
    if random_state is not None:
        np.random.seed(random_state)

    X = np.array(X)
    y = np.array(y)

    train_idx = []
    test_idx = []

    classes = np.unique(y)

    for c in classes:
        idx = np.where(y == c)[0]
        np.random.shuffle(idx)

        split = int(len(idx) * (1 - test_size))

        train_idx.extend(idx[:split])
        test_idx.extend(idx[split:])

    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]