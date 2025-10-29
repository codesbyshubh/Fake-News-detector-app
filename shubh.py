import streamlit as st
import joblib


vectorizer = joblib.load("vectorizer.jb")
model = joblib.load("lr_model.jb")

st.title("Fake News Detector App")
st.write("Enter the information below to check whether it is Fake or Real. ")

inputn = st.text_area("Enter information here:","")

if st.button("submit"):
    if inputn.strip():
        transform_input = vectorizer.transform([inputn])
        prediction = model.predict(transform_input)

        if prediction[0] == 1:
            st.success("The Given information is True !! ")
        else:
             st.success("The Given information is false !! ")
    else:
        st.warning("Please enter some information to Analyze. ") 