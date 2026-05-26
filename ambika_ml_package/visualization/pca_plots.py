import matplotlib.pyplot as plt
import numpy as np


# -----------------------------
# 1. PCA 2D Scatter Plot
# -----------------------------
def plot_pca_2d(X_pca, y=None, title="PCA - First Two Components"):
    """
    X_pca: output of PCA (n_samples x 2 or more)
    y: optional class labels for coloring
    """

    plt.figure()

    if y is not None:
        y = np.array(y)
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="viridis")
        plt.colorbar(scatter)
    else:
        plt.scatter(X_pca[:, 0], X_pca[:, 1])

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title(title)
    plt.grid(True)
    plt.show()


# -----------------------------
# 2. Explained Variance Plot
# -----------------------------
def plot_explained_variance(explained_variance_ratio):
    """
    Bar plot of variance explained by each component
    """

    plt.figure()

    plt.bar(
        range(1, len(explained_variance_ratio) + 1),
        explained_variance_ratio
    )

    plt.xlabel("Principal Components")
    plt.ylabel("Explained Variance Ratio")
    plt.title("Explained Variance by PCA Components")
    plt.grid(True)
    plt.show()


# -----------------------------
# 3. Cumulative Variance Plot
# -----------------------------
def plot_cumulative_variance(explained_variance_ratio):
    """
    Shows how many components are needed
    """

    cumulative = np.cumsum(explained_variance_ratio)

    plt.figure()
    plt.plot(range(1, len(cumulative) + 1), cumulative, marker="o")

    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Cumulative Variance")
    plt.grid(True)
    plt.show()