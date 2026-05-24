import os
import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from data_preprocessing import load_data


def prepare_data(df):

    features = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "orig_balance_diff",
        "dest_balance_diff",
        "amount_balance_ratio"
    ]

    X = df[features]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler


def train_clustering_model(X):

    model = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    model.fit(X)

    return model


def assign_clusters(df, model, X):

    clusters = model.predict(X)

    df["cluster"] = clusters

    return df


def save_models(model, scaler):

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        model,
        "models/clustering_model.pkl"
    )

    joblib.dump(
        scaler,
        "models/clustering_scaler.pkl"
    )


if __name__ == "__main__":

    DATA_PATH = (
        "data/processed/featured_paysim.csv"
    )

    df = load_data(DATA_PATH)

    X_scaled, scaler = prepare_data(df)

    clustering_model = train_clustering_model(
        X_scaled
    )

    df = assign_clusters(
        df,
        clustering_model,
        X_scaled
    )

    save_models(
        clustering_model,
        scaler
    )

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    df.to_csv(
        "data/processed/clustered_paysim.csv",
        index=False
    )

    print(df["cluster"].value_counts())

    print(
        "Clustering model saved successfully."
    )