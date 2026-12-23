
import csv
import json
import re
import zstandard
from pathlib import Path

SOURCE_DIR = Path("datasets/voice_detection/ICFD-31k/source_conversations")
OUTPUT_FILE = Path("datasets/voice_detection/processed/icfd_train.csv")

def clean_text(text):
    """Remove obvious personal contact details while preserving scam-related context."""
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", text)
    text = re.sub(r"\b(?:\+?\d[\d\s().-]{7,}\d)\b", "[PHONE]", text)
    text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {SOURCE_DIR}")

    files = sorted(SOURCE_DIR.glob("train-*.jsonl.zst"))

    if not files:
        raise FileNotFoundError("No training .jsonl.zst files found.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    skipped = 0
    label_counts = {0: 0, 1: 0}

    fields = [
        "text",
        "label",
        "scenario_id",
        "case_type",
        "domain",
        "source_batch",
        "conversation_uid",
    ]

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()

        for file_path in files:
            print(f"Processing: {file_path.name}")

            with zstandard.open(file_path, "rt", encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue

                    record = json.loads(line)
                    verdict = str(record.get("final_verdict", "")).upper()

                    if verdict not in ("YES", "NO"):
                        skipped += 1
                        continue

                    turns = record.get("transcript", [])
                    conversation = []

                    for turn in turns:
                        speaker = str(turn.get("speaker", "Unknown"))
                        message = clean_text(str(turn.get("text", "")))

                        if message:
                            conversation.append(f"{speaker}: {message}")

                    full_text = "\n".join(conversation)

                    if not full_text.strip():
                        skipped += 1
                        continue

                    label = 1 if verdict == "YES" else 0
                    metadata = record.get("release_metadata", {})
                    scenario = record.get("scenario", {})

                    writer.writerow({
                        "text": full_text,
                        "label": label,
                        "scenario_id": scenario.get("scenario_id", ""),
                        "case_type": scenario.get("case_type", ""),
                        "domain": metadata.get("domain", ""),
                        "source_batch": metadata.get("source_batch", ""),
                        "conversation_uid": metadata.get("conversation_uid", ""),
                    })

                    label_counts[label] += 1
                    total += 1

    print("\nPREPROCESSING COMPLETE")
    print("Total conversations:", total)
    print("Scam conversations:", label_counts[1])
    print("Legitimate conversations:", label_counts[0])
    print("Skipped conversations:", skipped)
    print("Output file:", OUTPUT_FILE.resolve())

if __name__ == "__main__":
    main()
