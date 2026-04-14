import streamlit as st
import pickle
import re
import numpy as np

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

def cleantext(text):
    text = text.lower()
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def predict_resume(text):
    cleaned = cleantext(text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)
    scores = model.decision_function(vector)
    exp_scores = np.exp(scores)
    probs = exp_scores / np.sum(exp_scores)
    confidence_percent = round(np.max(probs) * 100, 2)    
    category= le.inverse_transform(prediction)   
    return category[0], confidence_percent

st.title("📄 AI Resume Screening System")
st.write("Paste your resume below to predict job category")

resume_text = st.text_area("Paste Resume Here", height=200)

if st.button("Predict"):
    if resume_text.strip() == "":
        st.warning("Please enter resume text")
    elif len(resume_text.split()) < 20:
        st.warning("Please enter a detailed resume for better prediction")
    else:
        with st.spinner("Analyzing resume..."):
            category,confidence = predict_resume(resume_text)
            st.success(f"Predicted Category: {category}")
            st.info(f"Confidence Score: {confidence}%")
