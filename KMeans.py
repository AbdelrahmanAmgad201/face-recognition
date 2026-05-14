import numpy as np
from scipy.optimize import linear_sum_assignment

class KMeansCustom:
    
    def __init__(self, n_clusters=8, max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None
        
    def initialize_centroids(self, X):
        rng = np.random.RandomState(self.random_state)
        indices = rng.permutation(X.shape[0])[:self.n_clusters]
        self.centroids = X[indices].copy()
        
    def assign_clusters(self, X):
        # Vectorized Euclidean distance calculation
        X_sq = np.sum(X**2, axis=1)[:, np.newaxis]
        C_sq = np.sum(self.centroids**2, axis=1)[np.newaxis, :]
        distances = np.sqrt(np.maximum(X_sq - 2 * np.dot(X, self.centroids.T) + C_sq, 0))
        labels = np.argmin(distances, axis=1)
        return labels, distances
        
    def update_centroids(self, X, labels):
        new_centroids = np.zeros((self.n_clusters, X.shape[1]))
        rng = np.random.RandomState(self.random_state)
        
        for i in range(self.n_clusters):
            cluster_points = X[labels == i]
            if len(cluster_points) == 0:
                # Handle empty clusters by selecting a random data point
                random_idx = rng.choice(X.shape[0])
                new_centroids[i] = X[random_idx]
            else:
                new_centroids[i] = np.mean(cluster_points, axis=0)
        return new_centroids
        
    def fit(self, X):
        self.initialize_centroids(X)
        
        for iteration in range(self.max_iter):
            old_centroids = self.centroids.copy()
            
            # Assign clusters
            self.labels_, _ = self.assign_clusters(X)
            
            # Update centroids
            self.centroids = self.update_centroids(X, self.labels_)
            
            # Check convergence
            centroid_shift = np.linalg.norm(self.centroids - old_centroids)
            if centroid_shift <= self.tol:
                break
                
        # Compute final inertia
        self.inertia_ = self.compute_inertia(X, self.labels_)
        return self
        
    def predict(self, X):
        labels, _ = self.assign_clusters(X)
        return labels
        
    def fit_predict(self, X):
        return self.fit(X).labels_
        
    def compute_inertia(self, X, labels):
        inertia = 0.0
        for i in range(self.n_clusters):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                inertia += np.sum((cluster_points - self.centroids[i])**2)
        return inertia

def map_clusters_to_labels(y_true, y_pred):
    y_true = np.array(y_true, dtype=np.int64)
    y_pred = np.array(y_pred, dtype=np.int64)
    
    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)
    
    cost_matrix = np.zeros((len(pred_labels), len(true_labels)), dtype=np.int64)
    
    for i, p_label in enumerate(pred_labels):
        for j, t_label in enumerate(true_labels):
            cost_matrix[i, j] = np.sum((y_pred == p_label) & (y_true == t_label))
            
    # Hungarian matching
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    
    mapped_y_pred = np.full_like(y_pred, -1)
    
    for r, c in zip(row_ind, col_ind):
        mapped_y_pred[y_pred == pred_labels[r]] = true_labels[c]
        
    return mapped_y_pred

def clustering_accuracy(y_true, y_pred):
    y_true = np.array(y_true, dtype=np.int64)
    mapped_pred = map_clusters_to_labels(y_true, y_pred)
    
    correct_matches = np.sum(mapped_pred == y_true)
    return correct_matches / len(y_true)
