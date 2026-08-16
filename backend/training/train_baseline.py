"""TF-IDF + Logistic Regression baseline for review rating prediction (1-5 stars)."""
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

from backend.training.data import load_splits

BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # backend/training
MODEL_DIR = os.path.join(os.path.dirname(BASE_DIR), "models")  # backend/models
MODEL_PATH = os.path.join(MODEL_DIR, "baseline_model.pkl")


def main():
    train_df, val_df, _test_df = load_splits()
    X_train, y_train = train_df["text"], train_df["label"]
    X_val, y_val = val_df["text"], val_df["label"]

    tfidf = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=20000,
        min_df=3,
        max_df=0.9,
        stop_words="english",
        sublinear_tf=True,
    )
    X_train_vec = tfidf.fit_transform(X_train)
    X_val_vec = tfidf.transform(X_val)

    clf = LogisticRegression(
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
    )
    clf.fit(X_train_vec, y_train)

    y_train_pred = clf.predict(X_train_vec)
    y_val_pred = clf.predict(X_val_vec)

    print("=== Train ===")
    print(f"Accuracy: {accuracy_score(y_train, y_train_pred):.4f}")
    print(f"Macro-F1: {f1_score(y_train, y_train_pred, average='macro'):.4f}")

    print("\n=== Validation ===")
    print(f"Accuracy: {accuracy_score(y_val, y_val_pred):.4f}")
    print(f"Macro-F1: {f1_score(y_val, y_val_pred, average='macro'):.4f}")
    print(classification_report(y_val, y_val_pred, digits=4))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"model": clf, "vectorizer": tfidf}, MODEL_PATH)
    print(f"\nSaved baseline model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
