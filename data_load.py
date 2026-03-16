import pandas as pd
import numpy as np


def load_data():
    df = pd.read_csv(r"C:\Users\USER\Titanic.csv")
    print("successfully loaded data")
    print(f"Relevant information to the dataframe {df.info()}")
    return df
