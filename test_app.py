import streamlit as st

st.set_page_config(
    page_title="Streamlit Test",
    layout="wide"
)

st.title("Heart Disease Prediction")

st.success("Streamlit is working successfully!")

age = st.number_input(
    "Enter your age",
    min_value=18,
    max_value=100,
    value=25
)

if st.button("Test Application"):
    st.write(f"Entered age: {age}")