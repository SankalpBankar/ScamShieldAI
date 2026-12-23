
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "urls"
OUTPUT_FILE = OUTPUT_DIR / "phiusiil_raw.csv"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading PhiUSIIL dataset from UCI...")
    dataset = fetch_ucirepo(id=967)

    # Combine original features and target labels
    features = dataset.data.features
    targets = dataset.data.targets

    data = pd.concat([features, targets], axis=1)

    print("\nDataset downloaded successfully!")
    print("Dataset shape:", data.shape)
    print("\nColumn names:")
    print(data.columns.tolist())

    print("\nLabel distribution:")
    print(data["label"].value_counts().sort_index())

    # Save the original dataset without changing its labels
    data.to_csv(OUTPUT_FILE, index=False)

    print("\nDataset saved to:")
    print(OUTPUT_FILE)

    print("\nLabel meanings:")
    print("0 = Phishing")
    print("1 = Legitimate")


if __name__ == "__main__":
    main()
