import os
import joblib
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from data_preprocessing import (
    load_data,
    preprocess_data
)


def train_model(X_train, y_train):

    scale_pos_weight = (
        len(y_train[y_train == 0]) /
        len(y_train[y_train == 1])
    )

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=200,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss"
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC AUC   : {roc_auc:.4f}")


def save_model(model):

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        model,
        "models/fraud_model.pkl"
    )


if __name__ == "__main__":

    DATA_PATH = (
        "data/processed/featured_paysim.csv"
    )

    df = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test = (
        preprocess_data(df)
    )

    model = train_model(
        X_train,
        y_train
    )

    evaluate_model(
        model,
        X_test,
        y_test
    )

    save_model(model)

    print("Fraud detection model saved successfully.")