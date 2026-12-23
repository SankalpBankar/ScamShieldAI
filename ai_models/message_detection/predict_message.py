
"""Predict whether an SMS message is legitimate or spam using ScamShield DistilBERT."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = Path(__file__).resolve().parent / "model_output"
MAX_LENGTH = 128


def main():
    parser = argparse.ArgumentParser(
        description="ScamShield SMS message detection"
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Message text to classify"
    )
    args = parser.parse_args()

    message = args.text.strip()

    if not message:
        raise SystemExit("Error: Please provide a non-empty message.")

    if not (MODEL_DIR / "config.json").exists():
        raise SystemExit(
            f"No trained model found at {MODEL_DIR}. "
            "Run train_distilbert.py first."
        )

    # Automatically use GPU when available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading ScamShield model on: {device}")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR)
    )
    model.to(device)
    model.eval()

    # Convert the message into model input.
    inputs = tokenizer(
        message,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    # Run prediction without calculating gradients.
    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

    legitimate_probability = float(probabilities[0].item())
    spam_probability = float(probabilities[1].item())

    predicted_id = int(torch.argmax(probabilities).item())
    prediction = "SPAM" if predicted_id == 1 else "LEGITIMATE"

    print("\n" + "=" * 45)
    print("             SCAMSHIELD RESULT")
    print("=" * 45)

    print(f"\nPrediction: {prediction}")
    print(f"Legitimate probability: {legitimate_probability * 100:.2f}%")
    print(f"Spam probability:       {spam_probability * 100:.2f}%")

    print(f"\nDevice used: {device}")

    print("\nImportant:")
    print("This model detects SMS spam patterns.")
    print("It cannot guarantee that a message is safe or malicious.")
    print("=" * 45)


if __name__ == "__main__":
    main()
