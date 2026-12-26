
import joblib
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "cybershield_model.joblib"

# Load trained models
model_bundle = joblib.load(MODEL_PATH)

classifier = model_bundle["classifier"]
anomaly_detector = model_bundle["anomaly_detector"]


def detect_threats(data):

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    # Get attack predictions
    predictions = classifier.predict(data)

    probabilities = classifier.predict_proba(data)
    classes = list(classifier.classes_)
    attack_index = classes.index("Attack")

    confidence = probabilities[:, attack_index]

    # Detect anomalies
    anomaly_predictions = anomaly_detector.predict(data)
    anomalies = anomaly_predictions == -1

    results = []

    for i in range(len(data)):

        prediction = predictions[i]
        score = float(confidence[i] * 100)
        anomaly = bool(anomalies[i])

        if prediction == "Attack" and score >= 85:
            severity = "High"
        elif prediction == "Attack":
            severity = "Medium"
        elif anomaly:
            severity = "Review"
        else:
            severity = "Low"

        results.append({
            "prediction": prediction,
            "confidence": round(float(confidence[i]), 4),
            "anomaly": anomaly,
            "severity": severity,
            "risk_score": round(score, 2)
        })

    return pd.DataFrame(results)
