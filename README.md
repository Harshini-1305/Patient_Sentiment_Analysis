# Patient_Sentiment_Analysis
This project analyzes patient feedback to determine sentiment (Positive 😊 , Negative ☹️).
It combines SVM and Random Forest predictions with a custom keyword check for improved accuracy.
A Streamlit web app provides an easy interface to test the model.<br>
<h2>Models</h2>

Support Vector Machine (SVM)

Random Forest Classifier

TF-IDF Vectorizer for feature extraction

Voting Logic with Keyword Detection  -   If negative keywords are present or Random Forest predicts Negative, final output is Negative.

Otherwise, SVM prediction is used.
<h2>Output</h2>
<img width="1878" height="948" alt="image" src="https://github.com/user-attachments/assets/0a23d076-ef7f-462a-9b02-73019ad30cd8" />
