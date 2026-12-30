import streamlit as st
import pandas as pd
import joblib

# load the trained pipeline
model = joblib.load('fraud_detection_model.pkl')

# page title and instuctions
st.title("Fraud Detection Prediction App")
st.markdown("Please enter the transaction details and use the predict button")
st.divider()

# user input fields (matching the 6 features used in training )
transaction_type = st.selectbox(
    "Transaction Type",
    ["CASH_OUT", "PAYMENT", "CASH_IN","TRANSFER", "DEBIT"]
)
amount = st.number_input("Amount", min_value=0.0, value = 1000.0)
oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0, value = 10000.0)
newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0, value = 9000.0)
oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0, value = 0.0)
newbalanceDest = st.number_input("New Balance (Receiver)", min_value=0.0, value = 0.0)

# predict button 
if st.button("Predict"):
    # create a dataframe with the user input
    input_data = pd.DataFrame([{
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest
    }])

    # make prediction
    prediction = model.predict(input_data)[0]
    st.subheader(f"Prediction : '{int(prediction)}'")

    # display result
    if prediction == 1:
        st.error("The transaction can be  FRAUD.")
    else:
        st.success("The transaction looks like its not a fraud .")