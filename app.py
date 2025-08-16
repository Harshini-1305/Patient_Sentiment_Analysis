import streamlit as st
import joblib
import re

# Load models and vectorizer
svm_model = joblib.load("svm_model.pkl")
rf_model = joblib.load("rf_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Function to check for negative keywords
def contains_negative_keywords(text):
    negative_keywords = [
        "wait", "long", "delay", "slow", "bad", "poor", "terrible", 
        "awful", "horrible", "rude", "unprofessional", "expensive", 
        "overpriced", "disappointed", "disappointing", "unhappy", 
        "not satisfied", "worst", "never", "problem", "issue", 
        "complaint", "difficult", "pain", "painful", "uncomfortable",
        "dirty", "unclean", "messy", "disorganized", "confusing",
        "unfriendly", "unhelpful", "not helpful", "inefficient"
    ]
    
    return any(keyword in text for keyword in negative_keywords)

# Streamlit UI setup
st.set_page_config(page_title="Patient Sentiment Analysis", page_icon="💊")

st.title("🩺 Patient Sentiment Analysis")
st.write("Enter patient feedback below and get one final sentiment from combined model prediction.")

# Input box
user_input = st.text_area("📝 Patient Feedback", height=150)

# Prediction
if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        cleaned_input = clean_text(user_input)
        vectorized_input = vectorizer.transform([cleaned_input])

        # Get individual predictions
        svm_pred = svm_model.predict(vectorized_input)[0]
        rf_pred = rf_model.predict(vectorized_input)[0]
        
        # Check for negative keywords
        has_negative_keywords = contains_negative_keywords(cleaned_input)
        
        # Enhanced voting logic with keyword detection
        if has_negative_keywords or rf_pred == 0:
            combined_pred = 0  # Negative
        else:
            combined_pred = svm_pred

        # Final sentiment label
        sentiment_label = "😊 Positive" if combined_pred == 1 else "☹️ Negative"

        # Display result
        st.success(f"Final Sentiment: **{sentiment_label}**")