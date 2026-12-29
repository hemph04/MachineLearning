from ucimlrepo import fetch_ucirepo as fuc
import pandas as pd

def getAutoMPG():
    try: return pd.read_csv("data/auto_mpg.csv")
    except: print("Please run getData.py once before using this function.") 

if __name__ == "__main__":
    auto_mpg = fuc(id = 9)
    X = auto_mpg.data.features
    y = auto_mpg.data.targets
    df = pd.concat([X, y], axis=1)
    df_cleaned = df.dropna(subset=["horsepower"])
    df_cleaned.to_csv("auto_mpg.csv", index=False)