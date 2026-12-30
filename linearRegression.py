import numpy as np

class LinRegModel:
    """Linear Regression Model."""
    
    def __init__(self):
        """Create a Linear Regression model instance."""
        self._weights = np.array([])
        self._predictions = np.array([])
    
    def fit(self, X, y):
        """
        Fit model onto data.
        
        Assume n data points with k features.
        X -- input data (np.array (n x k) or array-like).
        y -- output data (np.array (n x 1) or array-like).
        
        OBS! The model expects the user to encode data properly
        such that it only contains numerical values.
        """
        
        # Convert to ndarray.
        X = np.asarray(X)
        y = np.asarray(y)
        
        # Check that the shapes match.
        if X.shape[0] != y.shape[0]: 
            raise ValueError(f"Dimension mismatch between X: {X.shape} and "
                             f"y: {y.shape}")
        
        # Add ones column to X, if necessary.
        if not np.array_equal(X[:, 0], np.ones(X.shape[0])):
            X = np.insert(X, 0, 1, axis=1)

        # Solve.
        self._weights = np.linalg.solve(X.T @ X, X.T @ y)
        
    
    def predict(self, X):
        """
        Predict data.
        
        X -- input data (np.array, or array-like).
        
        return predicted data (np.array).
        """
        
        # Make sure X is ndarray.
        X = np.asarray(X)
        
        # Add ones column to X.
        if not np.array_equal(X[:, 0], np.ones(X.shape[0])):
            X = np.insert(X, 0, 1, axis=1)
        self._predictions = X @ self._weights
        return self._predictions
    
    def score(self, trueValues):
        """
        Score predictions.
        
        trueValues -- true values that belong to most recent predict. 
        (array-like).
        
        Currently using squared error.
        """
        
        tot = len(trueValues)
        
        J = (1 / tot) * np.sum((self._predictions - trueValues) ** 2)
        
        return J
        