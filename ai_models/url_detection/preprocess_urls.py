
"""Clean the PhiUSIIL dataset and extract URL features."""

from pathlib import Path

import pandas as pd

from feature_extraction import extract_features


ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "datasets" / "urls" / "phiusiil_raw.csv"
OUTPUT = ROOT / "datasets" / "urls" / "processed_urls.csv"


def main():
    print("Loading PhiUSIIL URL dataset...")

    if not INPUT.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT}")

    df = pd.read_csv(INPUT, usecols=["URL", "label"])

    print("Original records:", len(df))

    # Clean missing values and invalid labels.
    df = df.dropna(subset=["URL", "label"]).copy()

    df["URL"] = df["URL"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    df = df.dropna(subset=["label"])
    df = df[df["URL"] != ""]
    df = df[df["label"].isin([0, 1])]

    # Remove duplicate URLs.
    df = df.drop_duplicates(subset=["URL"]).reset_index(drop=True)

    # Original UCI labels:
    # 0 = Phishing, 1 = Legitimate
    #
    # ScamShield labels:
    # 0 = Legitimate, 1 = Phishing
    df["label"] = df["label"].map({
        0: 1,
        1: 0,
    }).astype(int)

    print("Records after cleaning:", len(df))
    print("\nExtracting 25 URL features...")

    feature_rows = []
    valid_urls = []
    valid_labels = []

    for index, row in df.iterrows():
        try:
            features = extract_features(row["URL"])

            feature_rows.append(features)
            valid_urls.append(row["URL"])
            valid_labels.append(row["label"])

        except (ValueError, TypeError):
            continue

        if (index + 1) % 10000 == 0:
            print(f"Processed {index + 1}/{len(df)} URLs")

    result = pd.DataFrame(feature_rows)

    result.insert(0, "URL", valid_urls)
    result["label"] = valid_labels

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)

    print("\nPreprocessing completed!")
    print("Valid records:", len(result))

    print("\nLabel distribution:")
    print(
        result["label"]
        .value_counts()
        .sort_index()
        .rename(index={
            0: "Legitimate",
            1: "Phishing",
        })
    )

    print("\nTotal feature columns:", len(feature_rows[0]) if feature_rows else 0)
    print("\nSaved dataset to:", OUTPUT)


if __name__ == "__main__":
    main()
