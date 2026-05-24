import streamlit as st
import random


def show_user_segmentation():

    st.title("👥 User Segmentation Module")

    age = st.slider("Age", 18, 80)
    income = st.number_input("Monthly Income")

    if st.button("Segment User"):

        segment = random.choice(["Low Value", "Mid Value", "High Value"])

        st.success(f"User Segment: {segment}")