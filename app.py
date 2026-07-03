import streamlit as st
import joblib

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title(" Fake News Detection")

st.write("Enter a news article below to check whether it is Fake or Real.")

news = st.text_area("Enter News")

if st.button("Predict"):

    news_vector = vectorizer.transform([news])

    prediction = model.predict(news_vector)

    if prediction[0] == 0:
        st.error(" Fake News")
    else:
        st.success(" Real News")