
import json
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.preprocessing import load_dataset

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

CATEGORICAL = ["protocol_type", "service", "flag"]


def create_preprocessor(X):
    numerical = [
        col for col in X.columns
        if col not in CATEGORICAL
    ]

    return ColumnTransformer([
        ("categorical",
         OneHotEncoder(handle_unknown="ignore"),
         CATEGORICAL),

        ("numerical",
         StandardScaler(),
         numerical)
    ])


def train():

    print("\nLoading datasets...")

    X_train, y_train = load_dataset("KDDTrain+.TXT")
    X_test, y_test = load_dataset("KDDTest+.TXT")

    # Independent preprocessing for Random Forest
    print("\nTraining Random Forest...")

    rf_pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    rf_pipeline.fit(X_train, y_train)

    predictions = rf_pipeline.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions,
            pos_label="Attack",
            zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions,
            pos_label="Attack",
            zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions,
            pos_label="Attack",
            zero_division=0
        )
    }

    print("\nRANDOM FOREST RESULTS")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Independent preprocessing for Isolation Forest
    print("\nTraining Isolation Forest...")

    normal_data = X_train[y_train == "Normal"]

    anomaly_pipeline = Pipeline([
        ("preprocessor", create_preprocessor(normal_data)),
        ("model", IsolationForest(
            n_estimators=100,
            contamination="auto",
            random_state=42,
            n_jobs=-1
        ))
    ])

    anomaly_pipeline.fit(normal_data)

    # Save both independent pipelines
    model_bundle = {
        "classifier": rf_pipeline,
        "anomaly_detector": anomaly_pipeline
    }

    joblib.dump(
        model_bundle,
        MODEL_DIR / "cybershield_model.joblib"
    )

    with open(MODEL_DIR / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nMODEL TRAINING COMPLETED!")
    print("Models saved successfully.")


if __name__ == "__main__":
    train()
