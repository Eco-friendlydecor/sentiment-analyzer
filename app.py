from transformers import pipeline
import streamlit as st

st.title("AI Sentiment Analyzer")
st.write("Enter text below and let AI analyze the sentiment.")

text = st.text_area("Enter your text:")

if st.button("Analyze"):
    classifier = pipeline("sentiment-analysis")
    result = classifier(text)[0]
    
    st.subheader("Result")
    st.write("**Label:**", result['label'])
    st.write("**Confidence:**", round(result['score'], 4))
