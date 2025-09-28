import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from transformers import pipeline

# Load data
data = {
    "feedback": [
    "The product is great, I love it!",
    "Very bad experience, I want a refund",
    "Delivery was late but support was helpful",
    "Excellent quality, fast shipping!",
    "Terrible, the item broke after one use"
    ],
    "sentiment": ["positive", "negative", "neutral", "positive", "negative"]
}
df = pd.DataFrame(data)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    df["feedback"], df["sentiment"], test_size=0.2, random_state=42
)

# Baseline TF-IDF + Logistic Regression
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
baseline_model = LogisticRegression()
baseline_model.fit(X_train_tfidf, y_train)

# Evaluate baseline
y_pred = baseline_model.predict(X_test_tfidf)
print("=== Baseline Model Report ===")
print(classification_report(y_test, y_pred))

# Save baseline model & vectorizer
joblib.dump(baseline_model, "baseline_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

# Hugging Face Transformer (pretrained)
transformer_model = pipeline("sentiment-analysis")
print("=== Hugging Face Predictions ===")
for text in X_test:
    print(text, "->", transformer_model(text))


