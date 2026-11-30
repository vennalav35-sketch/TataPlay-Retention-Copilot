
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "clean" / "subscribers_clean.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "churned"

# Columns that must not be used as model features.
LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr",
]


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n" + "=" * 55)
print("TATA PLAY CHURN PREDICTION")
print("=" * 55)

print("\nLoading cleaned subscriber data...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found!")

if df[TARGET].isnull().any():
    raise ValueError("Target column contains missing values.")

df[TARGET] = df[TARGET].astype(int)

print("\nChurn distribution:")
print(df[TARGET].value_counts().sort_index())


# --------------------------------------------------
# 3. PREPARE FEATURES AND TARGET
# --------------------------------------------------

# Subscriber ID is an identifier, not a useful predictor.
columns_to_drop = ["subscriber_id", TARGET] + LEAKAGE_COLUMNS

X = df.drop(columns=columns_to_drop, errors="ignore")
y = df[TARGET]

print("\nExcluded columns:")
print(columns_to_drop)

print("\nFeatures used:")
print(X.columns.tolist())

# Identify numeric and categorical features.
numeric_features = X.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)


# --------------------------------------------------
# 4. SPLIT INTO TRAIN, VALIDATION AND TEST SETS
# --------------------------------------------------

# First, separate 20% for final testing.
X_train_validation, X_test, y_train_validation, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
)

# From the remaining 80%, separate 25% for validation.
X_train, X_validation, y_train, y_validation = (
    train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_validation,
    )
)

print("\nDataset split:")
print("Training:", X_train.shape[0])
print("Validation:", X_validation.shape[0])
print("Testing:", X_test.shape[0])

assert len(X_train) == 1440
assert len(X_validation) == 480
assert len(X_test) == 480


# --------------------------------------------------
# 5. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ]
)


# --------------------------------------------------
# 6. DEFINE MACHINE LEARNING MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}


# --------------------------------------------------
# 7. TRAIN AND COMPARE MODELS
# --------------------------------------------------

print("\n" + "=" * 55)
print("TRAINING AND VALIDATION")
print("=" * 55)

trained_models = {}
validation_results = []

for model_name, classifier in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    pipeline.fit(X_train, y_train)

    validation_predictions = pipeline.predict(X_validation)
    validation_probabilities = pipeline.predict_proba(
        X_validation
    )[:, 1]

    results = {
        "model": model_name,
        "accuracy": accuracy_score(
            y_validation, validation_predictions
        ),
        "precision": precision_score(
            y_validation,
            validation_predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_validation,
            validation_predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_validation,
            validation_predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_validation, validation_probabilities
        ),
    }

    validation_results.append(results)
    trained_models[model_name] = pipeline

    print("Validation ROC-AUC:", round(results["roc_auc"], 4))


# --------------------------------------------------
# 8. SELECT BEST MODEL USING VALIDATION ROC-AUC
# --------------------------------------------------

validation_df = pd.DataFrame(validation_results)

print("\nValidation comparison:")
print(validation_df.round(4).to_string(index=False))

best_model_name = validation_df.sort_values(
    by="roc_auc",
    ascending=False,
).iloc[0]["model"]

best_model = trained_models[best_model_name]

print("\nSelected model:", best_model_name)


# --------------------------------------------------
# 9. FINAL EVALUATION ON TEST DATA
# --------------------------------------------------

print("\n" + "=" * 55)
print("FINAL TEST EVALUATION")
print("=" * 55)

test_predictions = best_model.predict(X_test)
test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_results = {
    "model": best_model_name,
    "accuracy": accuracy_score(y_test, test_predictions),
    "precision": precision_score(
        y_test, test_predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, test_predictions, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, test_predictions, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, test_probabilities),
}

for metric, value in test_results.items():
    if metric != "model":
        print(f"{metric}: {value:.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0,
    )
)

print("\nConfusion matrix:")
print(confusion_matrix(y_test, test_predictions))


# --------------------------------------------------
# 10. SAVE MODEL AND RESULTS
# --------------------------------------------------

model_path = OUTPUT_DIR / "churn_model.joblib"

joblib.dump(best_model, model_path)

validation_path = OUTPUT_DIR / "churn_validation_scores.csv"

validation_df.to_csv(validation_path, index=False)

test_path = OUTPUT_DIR / "churn_test_scores.csv"

pd.DataFrame([test_results]).to_csv(test_path, index=False)

predictions_path = OUTPUT_DIR / "churn_test_predictions.csv"

prediction_df = pd.DataFrame({
    "actual_churn": y_test.to_numpy(),
    "predicted_churn": test_predictions,
    "churn_probability": test_probabilities,
})

prediction_df.to_csv(predictions_path, index=False)


# --------------------------------------------------
# 11. COMPLETION MESSAGE
# --------------------------------------------------

print("\n" + "=" * 55)
print("CHURN MODEL TRAINING COMPLETED!")
print("=" * 55)

print("\nSelected model:", best_model_name)

print("\nSaved files:")
print(model_path)
print(validation_path)
print(test_path)
print(predictions_path)
