import streamlit as st

st.set_page_config(
    page_title="My First App",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 My First Streamlit App")

st.write("Welcome to my first Python dashboard!")

name = st.text_input("Enter your name")

age = st.number_input(
    "Enter your age",
    min_value=1,
    max_value=100
)

if st.button("Submit"):
    st.success(f"Hello {name}! You are {age} years old.")

st.header("My Dashboard")

col1, col2 = st.columns(2)

col1.metric("My Learning Progress", "50%")
col2.metric("Projects Completed", 2)