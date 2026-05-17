import numpy as np

class GMMCustom:
    def __init__(self, n_clusters=8, max_iter=100, tol=1e-4,
                random_state=None, reg_covar=1e-6):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.reg_covar = reg_covar

        self.means_ = None
        self.covariances_ = None
        self.weights_ = None
        self.responsibilities_ = None
        self.labels_ = None
        self.log_likelihood_ = None

    def initialize_parameters(self, X):
        rng = np.random.RandomState(self.random_state)
        n_samples, n_features = X.shape

        indices = rng.choice(n_samples, self.n_clusters, replace=False)
        self.means_ = X[indices]
        self.covariances_ = np.array([np.eye(n_features) for _ in range(self.n_clusters)])
        self.weights_ = np.ones(self.n_clusters) / self.n_clusters


    def _log_gaussian_pdf(self, X, mean, covariance):
        n_features = X.shape[1]
        cov_reg = covariance + self.reg_covar * np.eye(n_features)
        
        try:
            L = np.linalg.cholesky(cov_reg)
        except np.linalg.LinAlgError:
            cov_reg += 1e-4 * np.eye(n_features)
            L = np.linalg.cholesky(cov_reg)

        
        log_det = 2.0 * np.sum(np.log(np.diagonal(L)))


        diff = X - mean
        y = np.linalg.solve(L, diff.T)
        
        exponent = -0.5 * np.sum(y ** 2, axis=0)
        
        return -0.5 * n_features * np.log(2 * np.pi) - 0.5 * log_det + exponent


    def _estimate_log_prob(self, X):
        n_samples = X.shape[0]
        log_weighted_probs = np.zeros((n_samples, self.n_clusters))
        
        for k in range(self.n_clusters):
            log_weighted_probs[:, k] = np.log(self.weights_[k] + 1e-12) + self._log_gaussian_pdf(X, self.means_[k], self.covariances_[k])
            
        # Log-Sum-Exp Trick for stable normalization
        max_log = np.max(log_weighted_probs, axis=1, keepdims=True)
        sum_exp = np.sum(np.exp(log_weighted_probs - max_log), axis=1, keepdims=True)
        
        log_likelihood_per_sample = max_log + np.log(sum_exp)
        log_responsibilities = log_weighted_probs - log_likelihood_per_sample
        
        return log_likelihood_per_sample, np.exp(log_responsibilities)

    def maximization_step(self, X, responsibilities):
        n_samples, n_features = X.shape
        Nk = responsibilities.sum(axis=0) + 1e-10  # Prevent division by zero

        self.weights_ = Nk / n_samples
        self.means_ = (responsibilities.T @ X) / Nk[:, np.newaxis]

        covariances = []
        for k in range(self.n_clusters):
            diff = X - self.means_[k]
            weighted_diff = responsibilities[:, k][:, np.newaxis] * diff
            covariance = (weighted_diff.T @ diff) / Nk[k]
            covariances.append(covariance)

        self.covariances_ = np.array(covariances)

    def fit(self, X):
        self.initialize_parameters(X)
        prev_log_likelihood = -np.inf

        for iteration in range(self.max_iter):
            log_likelihood_per_sample, responsibilities = self._estimate_log_prob(X)
            log_likelihood = np.sum(log_likelihood_per_sample)

            self.maximization_step(X, responsibilities)

            if abs(log_likelihood - prev_log_likelihood) < self.tol:
                break
            prev_log_likelihood = log_likelihood

        self.responsibilities_ = responsibilities
        self.labels_ = np.argmax(responsibilities, axis=1)
        self.log_likelihood_ = log_likelihood
        return self

    def predict(self, X):
        _, responsibilities = self._estimate_log_prob(X)
        return np.argmax(responsibilities, axis=1)

    def predict_proba(self, X):
        _, responsibilities = self._estimate_log_prob(X)
        return responsibilities