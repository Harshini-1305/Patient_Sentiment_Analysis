import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import re

# Step 1: Define the text cleaning function
def clean_text(text):
    # If text is NaN, replace it with an empty string
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters, numbers, and extra spaces
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Remove extra spaces between words
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Step 2: Load and clean the dataset
df = pd.read_csv("data/PatientFeedback.csv", encoding='ISO-8859-1')  # Specify encoding

# Step 2.1: Print the column names to inspect them
print("Dataset Columns:", df.columns)

# Check if 'description-text' is present in the dataset
if 'description-text' not in df.columns or 'overall-rating' not in df.columns:
    print("Required columns ('description-text' and 'overall-rating') are missing in the dataset.")
else:
    # Step 3: Create a 'sentiment' column based on 'overall-rating'
    df['sentiment'] = df['overall-rating'].apply(lambda x: 1 if x >= 3 else 0)  # 1 for Positive, 0 for Negative
    
    # Apply the cleaning function to the text data
    df['cleaned_text'] = df['description-text'].apply(clean_text)

    # Prepare features (X) and target (y)
    X = df['cleaned_text']  # Assuming the feedback column is 'description-text'
    y = df['sentiment']  # Using the newly created 'sentiment' column

    # Step 4: Split the data into training and testing sets (80% for training, 20% for testing) with stratified sampling
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Step 5: Convert text to numerical format using TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(max_features=5000)  # Limiting to 5000 most frequent words
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Step 6: Train the SVM model
    svm_model = SVC(kernel='linear')  # Using a linear kernel for SVM
    svm_model.fit(X_train_tfidf, y_train)

    # Step 7: Train the Random Forest model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_tfidf, y_train)

    # Step 8: Make predictions with both models
    svm_pred = svm_model.predict(X_test_tfidf)
    rf_pred = rf_model.predict(X_test_tfidf)

    # Step 9: Evaluate the SVM model
    print("SVM Model Accuracy:")
    print("Accuracy:", accuracy_score(y_test, svm_pred))  # Accuracy of SVM model
    print("Classification Report:\n", classification_report(y_test, svm_pred))  # Detailed metrics for SVM

    # Step 10: Evaluate the Random Forest model
    print("\nRandom Forest Model Accuracy:")
    print("Accuracy:", accuracy_score(y_test, rf_pred))  # Accuracy of Random Forest model
    print("Classification Report:\n", classification_report(y_test, rf_pred))  # Detailed metrics for Random Forest

    # Step 11: Save the models and vectorizer for later use in Streamlit or other applications
    joblib.dump(svm_model, 'svm_model.pkl')
    joblib.dump(rf_model, 'rf_model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')

    print("\n✅ Models and vectorizer saved successfully!")
