import numpy as np


class PCA:
    def __init__(self, n_components=None, alpha=0.95):
        self.n_components = n_components
        self.alpha = alpha
        self.mean_ = None
        self.components_ = None
        self.eigenvalues_ = None
        self.explained_variance_ratio_ = None
        self.n_components_ = None

    def fit(self, X, alpha=None):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("PCA expects a 2D matrix")

        self.mean_ = np.mean(X, axis=0)
        centered = X - self.mean_

        covariance_matrix = np.cov(centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

        sorted_indices = np.argsort(eigenvalues)[::-1]
        self.eigenvalues_ = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        total_variance = np.sum(self.eigenvalues_)
        if total_variance == 0:
            raise ValueError("Input data has zero variance")

        self.explained_variance_ratio_ = self.eigenvalues_ / total_variance

        if self.n_components is not None:
            self.n_components_ = int(min(self.n_components, X.shape[1]))
        else:
            threshold = self.alpha if alpha is None else alpha
            if threshold is None:
                threshold = 0.95

            if not 0 < threshold <= 1:
                raise ValueError("alpha must be in the interval (0, 1]")

            cumulative_variance = np.cumsum(self.explained_variance_ratio_)
            self.n_components_ = int(np.searchsorted(cumulative_variance, threshold) + 1)

        self.components_ = eigenvectors[:, : self.n_components_]
        return self

    def transform(self, X):
        if self.components_ is None or self.mean_ is None:
            raise ValueError("PCA instance is not fitted yet")

        X = np.asarray(X, dtype=float)
        centered = X - self.mean_
        return centered @ self.components_

    def fit_transform(self, X, alpha=None):
        return self.fit(X, alpha=alpha).transform(X)

    def fit_transform_with_thresholds(self, X, thresholds=(0.8, 0.85, 0.9, 0.95)):
        results = {}
        for threshold in thresholds:
            pca = PCA(alpha=threshold)
            reduced = pca.fit_transform(X)
            results[threshold] = {
                "X_reduced": reduced,
                "n_components": pca.n_components_,
                "explained_variance_ratio": pca.explained_variance_ratio_,
                "components": pca.components_,
            }
        return results
