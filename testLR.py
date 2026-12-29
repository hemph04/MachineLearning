from linearRegression import LRModel
from data.getData import getAutoMPG
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

data = getAutoMPG()

data.info()
manipData = True
if manipData:
    
    toOneHotEncode = ["origin", "cylinders"]
    
    # One-hot encode above given list.
    for feature in toOneHotEncode:
        unq = data[feature].unique()
        unq.sort()
        for u in unq:
            data[f"{feature}{u}"] = np.where(data[feature] == u, 1, 0)
    
    data = data.drop(columns = toOneHotEncode)

# Split into test and train data.
trainFrac = 0.8
seed = 1
trainData = data.sample(frac = trainFrac, random_state=seed)
testData = data.drop(trainData.index)

# Split into X and y.
XTrain = trainData.drop(columns=["mpg"])
yTrain = trainData["mpg"]

XTest =  testData.drop(columns=["mpg"])
yTest = testData["mpg"]


# Fit model.
model = LRModel()
model.fit(XTrain, yTrain)

# Evaluate model.
predictions = model.predict(XTest)
score = model.score(yTest)
print(f"Model squared error: {score}")