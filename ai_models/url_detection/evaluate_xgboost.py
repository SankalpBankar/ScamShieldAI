
from pathlib import Path
import json

import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "urls"
MODEL_DIR = ROOT / "ai_models" / "url_detection" / "model_output"

def main():
    print("Loading test dataset and trained model...")

    test = pd.read_csv(DATA_DIR / "test_urls.csv")

    with open(MODEL_DIR / "feature_columns.json") as file:
        feature_columns = json.load(file)

    model = XGBClassifier()
    model.load_model(str(MODEL_DIR / "xgboost_url_model.json"))

    X_test = test[feature_columns]
    y_test = test["label"]

    print("Testing records:", len(test))

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "test_accuracy": accuracy_score(y_test, predictions),
        "test_precision": precision_score(y_test, predictions),
        "test_recall": recall_score(y_test, predictions),
        "test_f1": f1_score(y_test, predictions),
        "test_roc_auc": roc_auc_score(y_test, probabilities),
    }

    print("\nFINAL TEST RESULTS:")
    for name, value in results.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Legitimate", "Phishing"],
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    with open(MODEL_DIR / "test_metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nTest metrics saved successfully.")

if __name__ == "__main__":
    main()

