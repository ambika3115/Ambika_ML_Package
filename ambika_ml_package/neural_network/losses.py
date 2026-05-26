import numpy as np

class MeanSquaredError:
    def __init__(self):
        pass

    def forward(self, y_true, y_pred):
        """
        MSE = (1/n) * Σ(y - y_hat)^2
        """
        return np.mean((y_true - y_pred) ** 2)

    def backward(self, y_true, y_pred):
        """
        Gradient of MSE w.r.t predictions
        """
        return 2 * (y_pred - y_true) / len(y_true)


class BinaryCrossEntropy:
    def __init__(self, epsilon=1e-8):
        self.epsilon = epsilon

    def forward(self, y_true, y_pred):
        """
        BCE = -[y log(p) + (1-y) log(1-p)]
        """
        y_pred = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        loss = -np.mean(
            y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
        )
        return loss

    def backward(self, y_true, y_pred):
        """
        Gradient of BCE w.r.t predictions
        """
        y_pred = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        return (y_pred - y_true) / (y_pred * (1 - y_pred))