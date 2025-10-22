import streamlit as st
import pandas as pd
import joblib

model=joblib.load("extra_trees_model.pkl")
encoder={col:joblib.load(f"{col}_encoder.pkl")for col in ["sex","housing","Saving account","Checking account"]}
st.title("Credit Risk Prediction App")
st.write("enter applicant details to predict if the credit risk is good or bad ")
age = st.number_input("Age", min_value=18, max_value=80, value=30)
sex=st.selectbox("Sex",["male","female"])
job=st.number_input("Job",min_value=0,max_value=3,value=1)
housing=st.selectbox("Housing",["own","free","rent"])
Saving_account=st.selectbox("Saving account",["little","moderate","rich","quite rich"])
Checking_account=st.selectbox("Checking account",["little","moderate","rich"])
credit_amount=st.number_input("Credit amount",min_value=0,value=1000)
duration =st.number_input("Duration(months)",min_value=1,value=12)
input_df=pd .DataFrame({        
    "age":[age],
    "Sex":[encoder["sex"].transform([sex])[0]],
    "job":[job],            
    "housing":[encoder["housing"].transform([housing])[0]],
    "Saving account":[encoder["Saving account"].transform([Saving_account])[0]],
    "Checking account":[encoder["Checking account"].transform([Checking_account])[0]],
    "credit amount":[credit_amount],
    "duration":[duration]
})
if st.button("Predict Risk"):
    pred=model.predict(input_df)[0]

    if pred==1:
        st.success("The credit risk is **Good**")
    else:
        st.error("The credit risk is **Bad**")




