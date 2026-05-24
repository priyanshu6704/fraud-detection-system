import os
import pandas as pd


def create_features(df):

    df["orig_balance_diff"] = (
        df["oldbalanceOrg"] - df["newbalanceOrig"]
    )

    df["dest_balance_diff"] = (
        df["newbalanceDest"] - df["oldbalanceDest"]
    )

    df["amount_balance_ratio"] = (
        df["amount"] / (df["oldbalanceOrg"] + 1)
    )

    df["is_large_transaction"] = (
        df["amount"] > 200000
    ).astype(int)

    df["zero_orig_balance"] = (
        df["oldbalanceOrg"] == 0
    ).astype(int)

    df["zero_dest_balance"] = (
        df["oldbalanceDest"] == 0
    ).astype(int)

    df["transaction_hour"] = (
        df["step"] % 24
    )

    df["is_night_transaction"] = (
        df["transaction_hour"].between(0, 5)
    ).astype(int)

    df["balance_error_orig"] = (
        df["oldbalanceOrg"] -
        df["amount"] -
        df["newbalanceOrig"]
    )

    df["balance_error_dest"] = (
        df["oldbalanceDest"] +
        df["amount"] -
        df["newbalanceDest"]
    )

    return df


if __name__ == "__main__":

    df = pd.read_csv("data/raw/paysim.csv")

    df = create_features(df)

    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(
        "data/processed/featured_paysim.csv",
        index=False
    )

    print("Feature engineered dataset saved successfully.")
    print(df.head())