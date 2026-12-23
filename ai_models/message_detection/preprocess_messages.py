
"""Prepare ScamShield message datasets for model training."""

from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# Dataset locations
UCI_INPUT = ROOT / "datasets" / "messages" / "raw" / "SMSSpamCollection"
SAMPLE_INPUT = ROOT / "datasets" / "messages" / "raw_messages.csv"

# Output location
OUTPUT = ROOT / "datasets" / "messages" / "processed_messages.csv"


def clean_text(value):
    """Clean whitespace and normalize message text."""
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def load_uci_dataset():
    """Load the UCI SMS Spam Collection."""
    if not UCI_INPUT.exists():
        raise FileNotFoundError(
            f"UCI dataset not found: {UCI_INPUT}"
        )

    df = pd.read_csv(
        UCI_INPUT,
        sep="\t",
        header=None,
        names=["category", "text"],
        encoding="utf-8",
        encoding_errors="replace"
    )

    # Convert ham to 0 and spam to 1
    df["label"] = df["category"].map({
        "ham": 0,
        "spam": 1
    })

    df = df[["text", "label"]]

    print(f"UCI messages loaded: {len(df)}")
    return df


def load_sample_dataset():
    """Load the original ScamShield sample dataset."""
    if not SAMPLE_INPUT.exists():
        print("Original sample dataset not found. Skipping it.")
        return pd.DataFrame(columns=["text", "label"])

    df = pd.read_csv(SAMPLE_INPUT)

    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(
            "Original dataset must contain text and label columns."
        )

    return df[["text", "label"]]


def main():
    print("Starting ScamShield message preprocessing...")

    # Load both datasets
    uci_df = load_uci_dataset()
    sample_df = load_sample_dataset()

    print(f"Original sample messages: {len(sample_df)}")

    # Combine datasets
    df = pd.concat(
        [uci_df, sample_df],
        ignore_index=True
    )

    # Clean message text
    df["text"] = df["text"].fillna("").map(clean_text)

    # Validate labels
    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df = df.dropna(subset=["label"])
    df = df[df["label"].isin([0, 1])]
    df = df[df["text"].str.len() > 0]

    df["label"] = df["label"].astype("int64")

    # Remove messages that have conflicting labels
    label_counts = df.groupby("text")["label"].nunique()
    valid_texts = label_counts[label_counts == 1].index
    df = df[df["text"].isin(valid_texts)]

    # Remove duplicate messages
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Save processed dataset
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False, encoding="utf-8")

    print("\nPreprocessing completed successfully!")
    print(f"Total cleaned messages: {len(df)}")
    print(f"Saved to: {OUTPUT}")

    print("\nLabel distribution:")
    print("0 = Legitimate (ham)")
    print("1 = Spam")
    print(df["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
