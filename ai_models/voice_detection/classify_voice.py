
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = Path(__file__).parent / "model_output" / "final_model"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Loading voice scam classifier on {DEVICE}...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH)
)

model.to(DEVICE)
model.eval()

print("Voice scam classifier loaded successfully!")


def analyze_voice_transcript(transcript):
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    inputs = tokenizer(
        transcript,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    legitimate_probability = probabilities[0].item()
    scam_probability = probabilities[1].item()

    prediction = (
        "SCAM" if scam_probability >= 0.5 else "LEGITIMATE"
    )

    return {
        "prediction": prediction,
        "scam_probability": round(scam_probability, 4),
        "legitimate_probability": round(legitimate_probability, 4),
        "device": str(DEVICE),
        "model": "ICFD-31k DistilBERT",
        "warning": (
            "Experimental classifier trained on synthetic conversations. "
            "It does not guarantee detection of real-world scams."
        )
    }
