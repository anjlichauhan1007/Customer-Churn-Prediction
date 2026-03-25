import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.title("Customer Churn Prediction")

st.write("Enter customer details:")

# Load dataset
df = pd.read_csv("cust.csv")

# Separate features
X = df.drop("Churn", axis=1)

# Input fields
input_dict = {}

for col in X.columns:
    if df[col].dtype == "object":
        input_dict[col] = st.selectbox(col, df[col].unique())
    else:
        input_dict[col] = st.number_input(col)

# Convert to dataframe
input_df = pd.DataFrame([input_dict])

# Apply same encoding
input_df = pd.get_dummies(input_df)

# Match columns with model
input_df = input_df.reindex(columns=model.feature_names_in_, fill_value=0)

# Predict
if st.button("Predict"):
    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.error(" Customer will CHURN")
    else:
        st.success(" Customer will NOT churn")