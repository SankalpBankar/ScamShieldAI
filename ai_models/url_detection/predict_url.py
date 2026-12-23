
from pathlib import Path
import json
import argparse

import pandas as pd
from xgboost import XGBClassifier

from feature_extraction import extract_features

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "ai_models" / "url_detection" / "model_output"


def predict_url(url):
    model = XGBClassifier()
    model.load_model(str(MODEL_DIR / "xgboost_url_model.json"))

    with open(MODEL_DIR / "feature_columns.json") as file:
        feature_columns = json.load(file)

    features = extract_features(url)
    input_data = pd.DataFrame([features])[feature_columns]

    probabilities = model.predict_proba(input_data)[0]

    legitimate_probability = float(probabilities[0])
    phishing_probability = float(probabilities[1])

    prediction = (
        "PHISHING"
        if phishing_probability >= 0.5
        else "LEGITIMATE"
    )

    return {
        "url": url,
        "prediction": prediction,
        "legitimate_probability": round(legitimate_probability, 4),
        "phishing_probability": round(phishing_probability, 4),
        "warning": (
            "This model analyzes URL patterns. "
            "It cannot guarantee that a website is safe."
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="ScamShield URL Detection"
    )
    parser.add_argument("--url", required=True)
    args = parser.parse_args()

    try:
        result = predict_url(args.url)

        print("\nSCAMSHIELD URL ANALYSIS")
        print("----------------------")
        for key, value in result.items():
            print(f"{key}: {value}")

    except (ValueError, KeyError) as error:
        print("Could not analyze URL:", error)


if __name__ == "__main__":
    main()
