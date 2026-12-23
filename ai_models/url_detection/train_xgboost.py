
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

TRAIN_FILE = DATA_DIR / "train_urls.csv"
VAL_FILE = DATA_DIR / "validation_urls.csv"


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading URL datasets...")
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VAL_FILE)

    feature_columns = [
        column for column in train.columns
        if column not in ["URL", "label"]
    ]

    X_train = train[feature_columns]
    y_train = train["label"]

    X_val = validation[feature_columns]
    y_val = validation["label"]

    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Number of features:", len(feature_columns))

    print("\nStarting XGBoost training...")

    model = XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    print("\nEvaluating validation performance...")

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    results = {
        "validation_accuracy": accuracy_score(y_val, predictions),
        "validation_precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "validation_recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "validation_f1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "validation_roc_auc": roc_auc_score(y_val, probabilities),
    }

    print("\nValidation metrics:")
    for name, value in results.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_val,
            predictions,
            target_names=["Legitimate", "Phishing"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_val, predictions))

    model_path = MODEL_DIR / "xgboost_url_model.json"
    model.save_model(str(model_path))

    with open(MODEL_DIR / "feature_columns.json", "w") as file:
        json.dump(feature_columns, file, indent=4)

    with open(MODEL_DIR / "validation_metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nModel saved to:", model_path)
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
