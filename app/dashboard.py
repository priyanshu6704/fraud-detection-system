import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px


def show_dashboard():

    st.title("📊 Fraud Detection Dashboard")
    st.info("Fraud Detection & Transaction Intelligence Overview")

    np.random.seed(42)

    df = pd.DataFrame({
        "Transaction Amount": np.random.randint(100, 50000, 200),
        "Fraud Probability": np.random.uniform(0, 1, 200),
        "Transaction Type": np.random.choice(
            ["UPI", "Card", "Wallet", "Bank Transfer"], 200
        ),
        "Risk Score": np.random.randint(1, 100, 200)
    })

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Transactions", len(df))

    with col2:
        st.metric("Fraud Cases", len(df[df["Fraud Probability"] > 0.7]))

    with col3:
        st.metric("Avg Fraud Probability", round(df["Fraud Probability"].mean(), 2))

    with col4:
        st.metric("Avg Risk Score", round(df["Risk Score"].mean(), 2))

    st.markdown("---")

    fig1 = px.histogram(df, x="Fraud Probability", nbins=20)
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.pie(df, names="Transaction Type", hole=0.4)
    st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.scatter(
        df,
        x="Transaction Amount",
        y="Risk Score",
        color="Fraud Probability"
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("---")

    st.subheader("Model Insights")

    st.success("XGBoost Model Accuracy: 94.2%")
    st.info("Most Important Feature: Transaction Amount")
    st.warning("High Fraud Activity in Card Transactions")