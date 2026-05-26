import numpy as np

# =========================
# 1. LINEAR REGRESSION
# =========================
from ambika_ml_package.linear_models.linear_regression import LinearRegression
from ambika_ml_package.metrics.regression import mse, r2_score

print("\n===== LINEAR REGRESSION =====")

X_lr = np.random.randn(100, 1)
y_lr = 3 * X_lr[:, 0] + 2 + np.random.randn(100) * 0.1

lr_model = LinearRegression()
lr_model.fit(X_lr, y_lr)

pred_lr = lr_model.predict(X_lr)

print("MSE:", mse(y_lr, pred_lr))
print("R2 :", r2_score(y_lr, pred_lr))


# =========================
# 2. KNN CLASSIFIER
# =========================
from ambika_ml_package.neighbors.knn_classifier import KNNClassifier
from ambika_ml_package.metrics.classification import accuracy

print("\n===== KNN CLASSIFIER =====")

X_knn = np.random.randn(100, 2)
y_knn = (X_knn[:, 0] + X_knn[:, 1] > 0).astype(int)

knn = KNNClassifier(k=5)
knn.fit(X_knn, y_knn)

pred_knn = knn.predict(X_knn)

print("Accuracy:", accuracy(y_knn, pred_knn))


# =========================
# 3. PCA
# =========================
from ambika_ml_package.decomposition.pca import PCA
from ambika_ml_package.visualization.pca_plots import plot_pca_2d

print("\n===== PCA =====")

X_pca = np.random.randn(200, 5)

pca = PCA(n_components=2)
X_transformed = pca.fit_transform(X_pca)

print("PCA shape:", X_transformed.shape)

# Visualization
plot_pca_2d(X_transformed)


# =========================
# 4. NEURAL NETWORK (HEBBIAN)
# =========================
from ambika_ml_package.neural_network.neural_network import HebbianNN

print("\n===== NEURAL NETWORK =====")

X_nn = np.random.randn(120, 3)
y_nn = (X_nn[:, 0] + X_nn[:, 1] > 0).astype(int)

nn = HebbianNN(lr=0.01, epsilon=0.01)
nn.fit(X_nn, y_nn)

pred_nn = nn.predict(X_nn)

pred_labels = (pred_nn > 0.5).astype(int)

print("NN raw:", pred_nn[:5])
print("NN class:", pred_labels[:5])
print("NN accuracy:", np.mean(pred_labels == y_nn))


# =========================
# 5. PERCEPTRON
# =========================
from ambika_ml_package.neural_network.perceptron import Perceptron

print("\n===== PERCEPTRON =====")

X_p = np.random.randn(100, 2)
y_p = (X_p[:, 0] + X_p[:, 1] > 0).astype(int)

perceptron = Perceptron(lr=0.01, n_iter=500)
perceptron.fit(X_p, y_p)

pred_p = perceptron.predict(X_p)

print("Perceptron accuracy:", np.mean((pred_p > 0.5) == y_p))


print("\n===== DEMO COMPLETED =====")