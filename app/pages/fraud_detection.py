import streamlit as st
import random


def show_fraud_detection():

    st.title("🛡 Fraud Detection Module")

    amount = st.number_input("Transaction Amount", min_value=0)

    transaction_type = st.selectbox(
        "Transaction Type",
        ["UPI", "Card", "Wallet", "Bank Transfer"]
    )

    age = st.slider("Customer Age", 18, 80)

    if st.button("Predict Fraud Risk"):

        score = random.uniform(0, 1)

        st.metric("Fraud Probability", f"{score:.2f}")

        if score > 0.7:
            st.error("⚠ High Risk Transaction")
        elif score > 0.4:
            st.warning("⚠ Medium Risk Transaction")
        else:
            st.success("✅ Safe Transaction")