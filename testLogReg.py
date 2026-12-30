from logisticRegression import LogRegModel
from linearRegression import LinRegModel
from data.getData import getStudentPerformance
import numpy as np
import pandas as pd

# Get data:
data = pd.read_csv("data/siren_data_train.csv")

# Pre-process data:
data["dist"] = np.log((data["ycoor"] - data["near_y"]) ** 2 + 
                      (data["xcoor"] - data["near_x"]) ** 2
                      )
data = data.drop(columns=["xcoor", "ycoor", "near_x", "near_y"])
data = data.drop(columns=["near_fid"])
data["near_angle"] = np.sin(data["near_angle"])
data.info()
# Split into test and train data.
trainFrac = 0.8
seed = 1
trainData = data.sample(frac = trainFrac, random_state=seed)
testData = data.drop(trainData.index)

# Split into X and y.
XTrain = trainData.drop(columns=["heard"])
yTrain = trainData["heard"]

XTest =  testData.drop(columns=["heard"])
yTest = testData["heard"]

# Fit (train) model.
model = LogRegModel()
model.fit(XTrain, yTrain, classes=[0, 1])

# Score the model.
model.predict(XTest)
score = model.score(yTest)
print(score)

# Fit model.
model = LinRegModel()
model.fit(XTrain, yTrain)

# Evaluate model.
predictions = model.predict(XTest)
score = model.score(yTest)
print(f"Model squared error: {score}")