import numpy as np

class LogRegModel:
    """Logistic Regression Model."""
    
    def __init__(self):
        """Create a Logistic Regression Model instance."""
        self._predictions = np.array([])
        self._weights = np.array([[]]) # Parameter matrix.
        self._classes = np.array([])
    
    def _softmax(self, z):
        """Multivariate softmax.
        
        z -- logits (array-like).
        """
        z = np.asarray(z)
        
        # Subtract the largest element for numerical stability.
        z = z - np.max(z)
        
        ez = np.power(np.e, z)
        
        return (1 / np.sum(ez)) * ez
    
    def _gradient(self, X, scores, y, amountOfClasses):
        """PRIVATE: Compute gradient."""
        
        gradient = np.zeros_like(self._weights)
        
        for i in range(len(y)):
            yi = y[i]
            
            # Calculate softmax probabilites.
            probs = self._softmax(scores[i])
            
            # Subtract 1 from the probability of the correct class.
            probs[yi] -= 1
            
            # Calculate the gradient contribution.
            gradient += np.outer(X[i], probs)
        
        # Normalize.
        gradient /= len(y)
        
        return gradient
    
    def _loss(self, scores, y):
        """PRIVATE: Compute loss."""
        totLoss = 0
        
        for i in range(len(y)):
            probs = self._softmax(scores[i])
            totLoss -= np.log(probs[y[i]] + 1e-15)
        
        return totLoss / len(y)
    
    def fit(self, X, y, classes=None):
        """
        Fit model onto data.
        
        Assume n data points with k features.
        X -- input data (np.array (n x k) or array-like).
        y -- output data (np.array (n x 1) or array-like).
        OBS!
        The model expects the user to encode data properly
        such that it only contains numerical values.
        
        OPTIONAL:
        classes -- labels of each class (array-like).
        Otherwise it becomes the unique values of y.
        """
        
        # Convert to ndarray.
        X = np.asarray(X)
        y = np.asarray(y)
        
        # Get possible classes:
        if classes is None:
            classes = np.unique(y)
        
        self._classes = np.asarray(classes)
        classToIndex = {c: i for i, c in enumerate(self._classes)}
        amountOfClasses = len(self._classes)
        
        # Check if the user has correctly created the class labels.
        if not np.all(np.isin(y, self._classes)): 
            raise ValueError("Unknown class label in y!")
        
        # Translate y.
        y = np.array([classToIndex[label] for label in y])
        
        # Check that the shapes match.
        if X.shape[0] != y.shape[0]: 
            raise ValueError(f"Dimension mismatch between X: {X.shape} and "
                             f"y: {y.shape}")
        
        # Add ones column to X, if necessary.
        if not np.array_equal(X[:, 0], np.ones(X.shape[0])):
            X = np.insert(X, 0, 1, axis=1)   
        
        # Initialize weights.
        self._weights = 0.01 * np.random.rand(X.shape[1], amountOfClasses)
        #self._weights = np.zeros((X.shape[1], amountOfClasses))
        
        epochs = 200
        learningRate = 0.001
        breakCriterion = 1e-6
        for epoch in range(epochs):
        
            # Compute class scores and loss:
            scores = X @ self._weights
            loss = self._loss(scores, y)
            
            # Get gradient for current weights.
            gradient = self._gradient(X, scores, y, amountOfClasses)
            
            # Now calculate new weights.
            newWeights = self._weights - learningRate * gradient
            
            # Check if new weights are too close to old weights.
            dist = np.linalg.norm(newWeights - self._weights, ord=np.inf)

            if np.linalg.norm(newWeights - self._weights, ord=np.inf) < breakCriterion: break
            
            # Otherwise update weights and continue.
            self._weights = newWeights
            
            # Print progress.
            print(f"\rEpoch: {epoch+1}/{epochs}: Loss = {loss:.6f}", 
                  end="", 
                  flush=True
                  )
        print()
    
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
        
        classPreds = X @ self._weights # Each row is the predicted probability
        # for each class for each data point.
        
        predictedIndices = np.argmax(classPreds, axis = 1)
        self._predictions = self._classes[predictedIndices]
    
    def score(self, trueValues):
        """
        Score predictions.
        
        trueValues -- true values that belong to most recent predict. 
        (array-like).
        
        Currently using squared error.
        """
        
        trueValues = np.asarray(trueValues)
        
        tot = len(trueValues)
        
        #for i, pred in enumerate(self._predictions):
        #   print(f"Predicted: {pred} for actual value {trueValues[i]}")
        
        J = (1 / tot) * np.sum(np.where(trueValues == self._predictions, 1, 0))
        
        return J