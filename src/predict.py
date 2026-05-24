import joblib
import pandas as pd


model = joblib.load(
    "models/fraud_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)


def predict_transaction(input_data):

    df = pd.DataFrame([input_data])

    df = pd.get_dummies(
        df,
        columns=["type"],
        drop_first=True
    )

    expected_columns = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "orig_balance_diff",
        "dest_balance_diff",
        "amount_balance_ratio",
        "is_large_transaction",
        "zero_orig_balance",
        "zero_dest_balance",
        "transaction_hour",
        "is_night_transaction",
        "balance_error_orig",
        "balance_error_dest",
        "type_CASH_OUT",
        "type_DEBIT",
        "type_PAYMENT",
        "type_TRANSFER"
    ]

    for column in expected_columns:
        if column not in df.columns:
            df[column] = 0

    df = df[expected_columns]

    scaled_data = scaler.transform(df)

    prediction = model.predict(scaled_data)[0]

    probability = model.predict_proba(
        scaled_data
    )[0][1]

    return prediction, probability


if __name__ == "__main__":

    sample_transaction = {
        "step": 1,
        "type": "TRANSFER",
        "amount": 500000,
        "oldbalanceOrg": 600000,
        "newbalanceOrig": 100000,
        "oldbalanceDest": 0,
        "newbalanceDest": 500000,
        "orig_balance_diff": 500000,
        "dest_balance_diff": 500000,
        "amount_balance_ratio": 0.83,
        "is_large_transaction": 1,
        "zero_orig_balance": 0,
        "zero_dest_balance": 1,
        "transaction_hour": 1,
        "is_night_transaction": 1,
        "balance_error_orig": 0,
        "balance_error_dest": 0
    }

    prediction, probability = predict_transaction(
        sample_transaction
    )

    print(f"Prediction : {prediction}")
    print(f"Fraud Probability : {probability:.4f}")