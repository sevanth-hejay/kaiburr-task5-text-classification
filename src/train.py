import argparse
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from preprocessing import clean_text
import os

# ------------------------------
# Parse command-line arguments
# ------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="Path to consumer_complaints.csv")
args = parser.parse_args()

# ------------------------------
# Load dataset
# ------------------------------
print("🔹 Loading data...")
data = pd.read_csv(args.data)

# Normalize column names
data.columns = [c.strip().lower().replace(" ", "_") for c in data.columns]

# Check for required columns
if 'product' not in data.columns or 'consumer_complaint_narrative' not in data.columns:
    raise ValueError("CSV must contain 'product' and 'consumer_complaint_narrative' columns")

# Drop missing rows
data = data.dropna(subset=['product', 'consumer_complaint_narrative'])

# ------------------------------
# Text cleaning
# ------------------------------
print("🔹 Cleaning text...")
data['clean_text'] = data['consumer_complaint_narrative'].apply(clean_text)

# ------------------------------
# Train-test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data['clean_text'], data['product'], test_size=0.2, random_state=42
)

# ------------------------------
# TF-IDF Vectorization
# ------------------------------
print("🔹 Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=3000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ------------------------------
# Model Training (CPU-based)
# ------------------------------
print("🔹 Training Logistic Regression model...")
model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

# ------------------------------
# Evaluation
# ------------------------------
print("🔹 Evaluating model...")
y_pred = model.predict(X_test_vec)
print(classification_report(y_test, y_pred))

# ------------------------------
# Save model and vectorizer
# ------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/text_classifier.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
print("✅ Model and vectorizer saved in models/ folder.")
