import joblib
from pathlib import Path

from app.ml.preprocess import preprocess_text

# Get project root
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "model.pkl"
TFIDF_PATH = BASE_DIR / "models" / "tfidf.pkl"

# Load model and vectorizer once when the app starts
model = joblib.load(MODEL_PATH)
tfidf = joblib.load(TFIDF_PATH)


def predict_job(
    title: str,
    company_profile: str,
    description: str,
    requirements: str,
    benefits: str,
):
    # Combine all text fields
    text = " ".join([
        title,
        company_profile,
        description,
        requirements,
        benefits,
    ])

    # Preprocess
    clean_text = preprocess_text(text)

    # TF-IDF transformation
    vector = tfidf.transform([clean_text])

    # Prediction
    prediction = model.predict(vector)[0]

    result = "Fake Job" if prediction == 1 else "Real Job"

    return {
        "prediction": result
    }