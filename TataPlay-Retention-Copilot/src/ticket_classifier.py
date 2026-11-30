
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "tickets.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 55)
    print("TATA PLAY SUPPORT TICKET CLASSIFICATION")
    print("=" * 55)

    # 1. Load ticket data
    print("\nLoading support tickets...")
    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("\nTicket categories:")
    print(df["true_category"].value_counts().to_string())

    # 2. Prepare text and target
    X = df["text"].fillna("").astype(str)
    y = df["true_category"].astype(str)

    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    print("\nDataset split:")
    print("Training tickets:", len(X_train))
    print("Testing tickets:", len(X_test))

    # 4. Build TF-IDF + Logistic Regression pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                max_features=5000,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    # 5. Train model
    print("\nTraining ticket classification model...")
    model.fit(X_train, y_train)

    # 6. Evaluate model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nCLASSIFICATION RESULTS")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification report:")
    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
    )
    print(report)

    print("\nConfusion matrix:")
    labels = sorted(y.unique())
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )
    print(pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    ).to_string())

    # 7. Save model
    model_path = OUTPUT_DIR / "ticket_classifier.joblib"
    joblib.dump(model, model_path)

    # 8. Save predictions
    results = pd.DataFrame({
        "actual_category": y_test.values,
        "predicted_category": predictions,
        "ticket_text": X_test.values,
    })

    results.to_csv(
        OUTPUT_DIR / "ticket_classification_results.csv",
        index=False,
    )

    # 9. Save evaluation metrics
    metrics = pd.DataFrame([{
        "accuracy": accuracy,
    }])

    metrics.to_csv(
        OUTPUT_DIR / "ticket_classification_metrics.csv",
        index=False,
    )

    print("\n" + "=" * 55)
    print("TICKET CLASSIFICATION COMPLETED!")
    print("=" * 55)

    print("\nSaved files:")
    print(model_path)
    print(OUTPUT_DIR / "ticket_classification_results.csv")
    print(OUTPUT_DIR / "ticket_classification_metrics.csv")


if __name__ == "__main__":
    main()
