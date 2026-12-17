import numpy as np

class LRModel:
    """Linear Regression Model."""
    
    def __init__(self):
        """Create a Linear Regression model instance."""
        self._weights = np.array([])
        self._hasFitted = False
        self._predictions = np.array([])
    
    def fit(self, X, y):
        """
        Fit model onto data.
        
        Assume n data points with k features.
        X -- input data (np.array (n x k)).
        y -- output data (np.array (n x 1)).
        
        OBS! y is expected to be a column vector.
        """
        
        # Check if inputs are as expected.
        assert type(X) == np.ndarray
        assert type(y) == np.ndarray
        
        if X.shape[0] != y.shape[0]: 
            raise ValueError(f"Dimension mismatch between X: {X.shape} and "
                             f"y: {y.shape}")
        
        # Add ones column to X.
        if not np.array_equal(X[:, 0], np.ones(X.shape[0])):
            X = np.insert(X, 0, 1, axis=1)

        # Solve.
        self._weights = np.linalg.solve(X.T @ X, X.T @ y)
        self._hasFitted = True
    
    def predict(self, X):
        """
        Predict data.
        
        X -- input data (np.array).
        
        return predicted data (np.array).
        """
        
        # Add ones column to X.
        if not np.array_equal(X[:, 0], np.ones(X.shape[0])):
            X = np.insert(X, 0, 1, axis=1)
        self._predictions = X @ self._weights
        return self._predictions