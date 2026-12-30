from ucimlrepo import fetch_ucirepo as fuc
import pandas as pd
from os.path import exists

def getAutoMPG():
    try: return pd.read_csv("data/auto_mpg.csv")
    except: print("Please run getData.py once before using this function.") 

def getStudentPerformance():
    try: return pd.read_csv("data/student_performance.csv")
    except: print("Please run getData.py once before using this function.") 

if __name__ == "__main__":
    
    autoMPGPath = "data/auto_mpg.csv"
    studentPerformancePath = "data/student_performance.csv"
    paths = [(9, autoMPGPath), (320, studentPerformancePath)]
    for idNum, path in paths:
        if not exists(path):
            d = fuc(id = idNum)
            X = d.data.features
            y = d.data.targets
            df = pd.concat([X, y], axis=1)
            filename = path.split('/')[-1]
            df.to_csv(filename, index=False)