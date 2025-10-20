import argparse
import joblib
from preprocessing import clean_text

parser = argparse.ArgumentParser()
parser.add_argument("--text", required=True, help="Complaint text to classify")
args = parser.parse_args()

# Load saved model and vectorizer
model = joblib.load("models/text_classifier.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Preprocess and predict
cleaned = clean_text(args.text)
X_vec = vectorizer.transform([cleaned])
pred = model.predict(X_vec)[0]

print(f"🔹 Complaint Text: {args.text}")
print(f"✅ Predicted Product: {pred}")
