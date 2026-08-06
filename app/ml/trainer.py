import os
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from app.ml.preprocess import preprocess_text


BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = BASE_DIR / "dataset" / "fake_job_postings.csv"
MODEL_DIR = BASE_DIR / "models"


def load_data():
    df = pd.read_csv(DATASET_PATH)

    df = df.drop(columns=["job_id", "salary_range"])

    text_columns = [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits"
    ]

    for col in text_columns:
        df[col] = df[col].fillna("")

    df["text"] = (
        df["title"] + " " +
        df["company_profile"] + " " +
        df["description"] + " " +
        df["requirements"] + " " +
        df["benefits"]
    )

    df = df[["text", "fraudulent"]]

    df["clean_text"] = df["text"].apply(preprocess_text)

    return df

def train():

    df = load_data()

    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.8
    )

    X = tfidf.fit_transform(df["clean_text"])

    y = df["fraudulent"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    model = LinearSVC(
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(model, MODEL_DIR / "model.pkl")
    joblib.dump(tfidf, MODEL_DIR / "tfidf.pkl")

    print("Training Completed")
    
    
if __name__ == "__main__":
    train()