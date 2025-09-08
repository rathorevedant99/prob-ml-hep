import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm

class GaussianProcess:
    """Simple Gaussian Process implementation using scipy."""
    
    def __init__(self, kernel='rbf', noise=1e-6):
        self.kernel = kernel
        self.noise = noise
        self.X_train = None
        self.y_train = None
        self.K = None
        self.L = None
        self.alpha = None
        
    def _rbf_kernel(self, X1, X2, length_scale=1.0, signal_variance=1.0):
        """RBF kernel function."""
        length_scale = getattr(self, "_rbf_len", length_scale)
        if X1.ndim == 1:
            X1 = X1.reshape(1, -1)
        if X2.ndim == 1:
            X2 = X2.reshape(1, -1)
            
        # Compute squared distances
        sqdist = np.sum(X1**2, 1).reshape(-1, 1) + np.sum(X2**2, 1) - 2 * np.dot(X1, X2.T)
        return signal_variance * np.exp(-0.5 / length_scale**2 * sqdist)

    
    def fit(self, X, y):
        """Fit the Gaussian Process."""
        self.X_train = np.array(X)
        self.y_train = np.array(y).flatten()
        
        # Check for numerical issues in training data
        if not np.all(np.isfinite(self.y_train)):
            raise ValueError("Training targets contain NaN or infinite values")
        if not np.all(np.isfinite(self.X_train)):
            raise ValueError("Training inputs contain NaN or infinite values")
        
        # Compute kernel matrix
        self.K = self._rbf_kernel(self.X_train, self.X_train)
        self.K += self.noise * np.eye(len(self.X_train))
        
        # Cholesky decomposition for numerical stability
        try:
            self.L = np.linalg.cholesky(self.K)
        except np.linalg.LinAlgError:
            # Add jitter if matrix is not positive definite
            jitter = 1e-6
            max_jitter = 1e-3
            while jitter <= max_jitter:
                try:
                    self.K += jitter * np.eye(len(self.X_train))
                    self.L = np.linalg.cholesky(self.K)
                    break
                except np.linalg.LinAlgError:
                    jitter *= 10
            else:
                raise ValueError("Could not make kernel matrix positive definite even with large jitter")
        
        # Solve for alpha
        self.alpha = solve_triangular(self.L.T, solve_triangular(self.L, self.y_train, lower=True))
            
    def predict(self, X):
        if self.X_train is None:
            raise ValueError("GP must be fitted before prediction")
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        K_star = self._rbf_kernel(X, self.X_train)
        mean = K_star @ self.alpha

        v = solve_triangular(self.L, K_star.T, lower=True)
        K_ss = self._rbf_kernel(X, X)
        var_mat = K_ss - v.T @ v
        var = np.clip(np.diag(var_mat), 1e-12, None) + self.noise  # add small noise
        return mean.flatten(), var

