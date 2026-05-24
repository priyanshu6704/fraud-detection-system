import streamlit as st
import numpy as np


def show_anomaly_detection():

    st.title("📡 Anomaly Detection Module")

    amount = st.number_input("Transaction Amount", min_value=0)
    avg_spend = st.number_input("User Average Spending", min_value=0)
    frequency = st.number_input("Transactions per Day", min_value=0)
    hour = st.slider("Transaction Hour", 0, 23)

    if st.button("Check Anomaly"):

        score = 0

        if amount > avg_spend * 2:
            score += 0.4

        if frequency > 10:
            score += 0.3

        if hour < 5 or hour > 23:
            score += 0.3

        score = min(score, 1.0)

        st.metric("Anomaly Score", round(score, 2))

        if score > 0.7:
            st.error("High Anomaly Detected")
        elif score > 0.4:
            st.warning("Medium Anomaly Risk")
        else:
            st.success("Normal Behavior")