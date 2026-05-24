import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(file_path):
    df = pd.read_csv(file_path)
    return df


def preprocess_data(df):

    df = df.drop(columns=["nameOrig", "nameDest"])

    df = pd.get_dummies(
        df,
        columns=["type"],
        drop_first=True
    )

    df = df.drop_duplicates()

    X = df.drop(columns=["isFraud", "isFlaggedFraud"])
    y = df["isFraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        scaler,
        "models/scaler.pkl"
    )

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test
    )


if __name__ == "__main__":

    DATA_PATH = (
        "data/processed/featured_paysim.csv"
    )

    df = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test = preprocess_data(df)

    print(f"X_train Shape : {X_train.shape}")
    print(f"X_test Shape  : {X_test.shape}")