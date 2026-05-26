import numpy as np

def forward_selection(X, y, model):
    selected = []
    remaining = list(range(X.shape[1]))

    while remaining:
        best_score = float("inf")
        best_feature = None

        for f in remaining:
            cols = selected + [f]
            model.fit(X[:, cols], y)
            pred = model.predict(X[:, cols])
            mse = np.mean((y - pred) ** 2)

            if mse < best_score:
                best_score = mse
                best_feature = f

        selected.append(best_feature)
        remaining.remove(best_feature)

    return selected