import streamlit as st

from app.pages.fraud_detection import show_fraud_detection
from app.pages.anomaly_detection import show_anomaly_detection
from app.pages.user_segmentation import show_user_segmentation


st.set_page_config(
    page_title="Fraud Detection System",
    layout="wide"
)

st.sidebar.title("🧠 Navigation")

menu = st.sidebar.radio(
    "Select Module",
    ["Dashboard", "Fraud Detection", "Anomaly Detection", "User Segmentation"]
)


if menu == "Dashboard":
    st.title("📊 Dashboard Overview")

    st.info("Fraud Detection & Transaction Intelligence Platform")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Transactions", "12,540")

    with col2:
        st.metric("Fraud Alerts", "342")

    with col3:
        st.metric("Avg Risk Score", "0.63")


elif menu == "Fraud Detection":
    show_fraud_detection()

elif menu == "Anomaly Detection":
    show_anomaly_detection()


elif menu == "User Segmentation":
    show_user_segmentation()