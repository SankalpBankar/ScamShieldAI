
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import tldextract


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "datasets" / "urls" / "processed_urls.csv"

OUTPUT_DIR = ROOT / "datasets" / "urls"

extract_domain = tldextract.TLDExtract(suffix_list_urls=())


def get_domain(url):
    hostname = urlsplit(url).hostname or ""
    extracted = extract_domain(hostname)

    if extracted.top_domain_under_public_suffix:
        return extracted.top_domain_under_public_suffix

    return hostname


def show_distribution(name, data):
    print(f"\n{name}: {len(data)} records")
    print(
        data["label"]
        .value_counts()
        .sort_index()
        .rename(index={
            0: "Legitimate",
            1: "Phishing",
        })
    )


def main():
    print("Loading processed URL dataset...")

    df = pd.read_csv(DATA_FILE)

    df["domain_group"] = df["URL"].apply(get_domain)

    # First split: 70% training, 30% temporary.
    splitter_one = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42,
    )

    train_idx, temporary_idx = next(
        splitter_one.split(df, df["label"], groups=df["domain_group"])
    )

    train = df.iloc[train_idx].copy()
    temporary = df.iloc[temporary_idx].copy()

    # Second split: divide temporary into 15% validation
    # and 15% testing of the original dataset.
    splitter_two = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42,
    )

    val_idx, test_idx = next(
        splitter_two.split(
            temporary,
            temporary["label"],
            groups=temporary["domain_group"],
        )
    )

    validation = temporary.iloc[val_idx].copy()
    test = temporary.iloc[test_idx].copy()

    # Remove helper column before saving.
    for data in [train, validation, test]:
        data.drop(columns=["domain_group"], inplace=True)

    train.to_csv(OUTPUT_DIR / "train_urls.csv", index=False)
    validation.to_csv(OUTPUT_DIR / "validation_urls.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test_urls.csv", index=False)

    show_distribution("Training set", train)
    show_distribution("Validation set", validation)
    show_distribution("Testing set", test)

    print("\nDomain overlap checks:")

    train_domains = set(train["URL"].apply(get_domain))
    val_domains = set(validation["URL"].apply(get_domain))
    test_domains = set(test["URL"].apply(get_domain))

    print("Train vs validation:", len(train_domains & val_domains))
    print("Train vs test:", len(train_domains & test_domains))
    print("Validation vs test:", len(val_domains & test_domains))

    print("\nURL dataset splitting completed!")


if __name__ == "__main__":
    main()
