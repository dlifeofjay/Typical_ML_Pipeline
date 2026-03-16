import pandas as pd
import numpy as np
import os
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler


def clean_data(df):
    df.drop(["Name", "Cabin", "Ticket", "PassengerId"], axis=1, inplace=True)
    df["Age"].fillna(df["Age"].mean(), inplace=True)
    df.dropna(inplace=True)
    num_col = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    df[num_col] = df[num_col].apply(pd.to_numeric)
    print(f"Converted {num_col} to numeric")
    obj_col = df.columns.difference(num_col)
    df[obj_col] = df[obj_col].astype(str)
    print(f"Converted {obj_col} to string")
    print(f"These are the available columns: {df.columns}, Length of data: {len(df)}")
    return df, num_col, obj_col

def preprocess(df, num_col, obj_col):
    X = df.drop("Survived", axis=1)
    y = df["Survived"]
    num_col.remove("Survived")
    preprocessor=ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_col),
            ("obj", OneHotEncoder(), obj_col)
        ]
    )
    transformed_data = preprocessor.fit_transform(X)
    cat_col_names=preprocessor.named_transformers_["obj"].get_feature_names_out(obj_col)
    total_cols = list(cat_col_names) + num_col
    X = pd.DataFrame(transformed_data, columns=total_cols)
    print("Seperated and transformed data")
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(preprocessor, "artifacts/preprocessor.joblib")
    return X, y

def split(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: {len(X_train)}, Testing set: {len(X_test)}")
    return X_train, X_test, y_train, y_test

def balance_data(X_train, y_train):
    ros = RandomOverSampler()
    X_train, y_train = ros.fit_resample(X_train, y_train)
    return X_train, y_train

def last_split(X_train, y_train):
    X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    print(f"Training set: {len(X_train)}, Testing set: {len(X_test)}")
    return X_train, X_test, y_train, y_test


