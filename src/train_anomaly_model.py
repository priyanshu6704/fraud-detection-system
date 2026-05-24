import os
import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report

from data_preprocessing import (
    load_data,
    preprocess_data
)


def train_anomaly_model(X_train):

    model = IsolationForest(
        n_estimators=200,
        contamination=0.002,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    return model


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    predictions = [
        1 if pred == -1 else 0
        for pred in predictions
    ]

    print(
        classification_report(
            y_test,
            predictions
        )
    )


def save_model(model):

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        model,
        "models/anomaly_model.pkl"
    )


if __name__ == "__main__":

    DATA_PATH = (
        "data/processed/featured_paysim.csv"
    )

    df = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test = (
        preprocess_data(df)
    )

    anomaly_model = train_anomaly_model(
        X_train
    )

    evaluate_model(
        anomaly_model,
        X_test,
        y_test
    )

    save_model(anomaly_model)

    print(
        "Anomaly detection model saved successfully."
    )