import streamlit as st
from PIL import Image
import joblib
import numpy as np

st.title("Titanic Data Analysis")
st.header('Data Analysis')
st.subheader('Data description')
st.write('Enter description here')
st.image(Image.open('parrot.jpeg'))

pclass=st.number_input("Enter your PClass: ")
options=["male","female"]
sex=st.selectbox("Choose your gender: ",options)

age=st.number_input("Enter your age: ")
sibsp=st.number_input("Enter your SibSp: ")
parch=st.number_input("Enter your Parch: ")
embarked_options=['C','Q','S']
Embarked=st.selectbox("Choose ur embarkation port : ",embarked_options)

model=joblib.load('titanic.pkl')
le1=joblib.load('le1.pkl')
le2=joblib.load('le2.pkl')
scaler=joblib.load('scaler.pkl')

#button
if st.button("Predict"):
    if sex and Embarked:  # Check if inputs are not empty
        try:
            sex = le1.transform([sex])[0]
            Embarked = le2.transform([Embarked])[0]
            
            # Model prediction
            prediction = model.predict(scaler.transform([[pclass, sex, age, sibsp, parch, Embarked]]))[0]
            
            # Check the prediction output format
            if prediction == 1:  # Direct check if prediction is not nested
                st.write("Prediction: Alive")
            else:
                st.write("Prediction: Dead")
        except Exception as e:
            st.error(f"Error in prediction: {e}")