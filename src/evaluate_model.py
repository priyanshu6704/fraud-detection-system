import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from data_preprocessing import (
    load_data,
    preprocess_data
)


def evaluate_fraud_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    print("\nFraud Detection Model Evaluation\n")

    print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC AUC   : {roc_auc_score(y_test, y_prob):.4f}")

    print("\nConfusion Matrix\n")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report\n")
    print(classification_report(y_test, y_pred))


def evaluate_anomaly_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    predictions = [
        1 if pred == -1 else 0
        for pred in predictions
    ]

    print("\nAnomaly Detection Model Evaluation\n")

    print(f"Accuracy  : {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision : {precision_score(y_test, predictions):.4f}")
    print(f"Recall    : {recall_score(y_test, predictions):.4f}")
    print(f"F1 Score  : {f1_score(y_test, predictions):.4f}")

    print("\nConfusion Matrix\n")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report\n")
    print(classification_report(y_test, predictions))


if __name__ == "__main__":

    DATA_PATH = (
        "data/processed/featured_paysim.csv"
    )

    df = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test = (
        preprocess_data(df)
    )

    fraud_model = joblib.load(
        "models/fraud_model.pkl"
    )

    anomaly_model = joblib.load(
        "models/anomaly_model.pkl"
    )

    evaluate_fraud_model(
        fraud_model,
        X_test,
        y_test
    )

    evaluate_anomaly_model(
        anomaly_model,
        X_test,
        y_test
    )