
"""Train and evaluate DistilBERT for ScamShield message detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    balanced_accuracy_score,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "datasets" / "messages" / "splits"
MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = ROOT / "ai_models" / "message_detection" / "model_output"


class MessageDataset(torch.utils.data.Dataset):

    def __init__(self, texts, labels, tokenizer, max_length):

        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

        self.labels = list(map(int, labels))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        item = {
            key: torch.tensor(value[index], dtype=torch.long)
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return item


def load_split(name):

    path = SPLIT_DIR / f"{name}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    df = pd.read_csv(path)

    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(f"{path} must contain text and label columns.")

    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    df = df.dropna(subset=["label"])
    df = df[df["label"].isin([0, 1])]
    df = df[df["text"].str.len() > 0]
    df["label"] = df["label"].astype(int)

    if df.empty:
        raise ValueError(f"No usable rows in {path}")

    return df.reset_index(drop=True)


def compute_metrics(eval_pred):

    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "spam_precision": float(precision),
        "spam_recall": float(recall),
        "spam_f1": float(f1),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    if args.max_length < 1:
        raise ValueError("Maximum sequence length must be positive.")

    train_df = load_split("train")
    val_df = load_split("validation")
    test_df = load_split("test")

    for name, frame in [
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df),
    ]:

        counts = Counter(frame["label"].tolist())

        if set(counts) != {0, 1}:
            raise ValueError(
                f"{name} split must contain both labels. Found: {dict(counts)}"
            )

        print(f"{name.capitalize()} label counts: {dict(counts)}")

    set_seed(args.seed)

    use_cuda = torch.cuda.is_available()

    if use_cuda:
        device_name = torch.cuda.get_device_name(0)
        print(f"\nGPU detected: {device_name}")
        print(
            "GPU memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1024**3,
                2,
            ),
            "GB",
        )
    else:
        print("\nCUDA unavailable. Using CPU.")

    print(f"Training messages: {len(train_df)}")
    print(f"Validation messages: {len(val_df)}")
    print(f"Test messages: {len(test_df)}")

    print("\nLoading DistilBERT tokenizer and model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={
            0: "LEGITIMATE",
            1: "SPAM",
        },
        label2id={
            "LEGITIMATE": 0,
            "SPAM": 1,
        },
    )

    train_dataset = MessageDataset(
        train_df["text"].tolist(),
        train_df["label"].tolist(),
        tokenizer,
        args.max_length,
    )

    val_dataset = MessageDataset(
        val_df["text"].tolist(),
        val_df["label"].tolist(),
        tokenizer,
        args.max_length,
    )

    test_dataset = MessageDataset(
        test_df["text"].tolist(),
        test_df["label"].tolist(),
        tokenizer,
        args.max_length,
    )

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),

        num_train_epochs=args.epochs,

        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,

        gradient_accumulation_steps=2,

        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,

        fp16=use_cuda,

        gradient_checkpointing=use_cuda,

        logging_steps=25,

        save_strategy="epoch",
        eval_strategy="epoch",

        load_best_model_at_end=True,
        metric_for_best_model="eval_spam_f1",
        greater_is_better=True,

        save_total_limit=2,

        dataloader_num_workers=0,

        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    print("\nStarting DistilBERT training...")

    trainer.train()

    print("\nEvaluating on validation dataset...")
    validation_metrics = trainer.evaluate()

    print("\nEvaluating on independent test dataset...")
    test_metrics = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    predictions_output = trainer.predict(test_dataset)

    predicted_labels = np.argmax(
        predictions_output.predictions,
        axis=-1,
    )

    matrix = confusion_matrix(
        test_df["label"],
        predicted_labels,
        labels=[0, 1],
    )

    results = {
        "model": MODEL_NAME,
        "device": "CUDA" if use_cuda else "CPU",
        "gpu": (
            torch.cuda.get_device_name(0)
            if use_cuda else None
        ),
        "training_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "validation_metrics": {
            key: float(value)
            for key, value in validation_metrics.items()
        },
        "test_metrics": {
            key: float(value)
            for key, value in test_metrics.items()
        },
        "test_confusion_matrix": matrix.tolist(),
        "label_meaning": {
            "0": "LEGITIMATE",
            "1": "SPAM",
        },
    }

    metrics_path = OUTPUT_DIR / "training_metrics.json"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\nTRAINING COMPLETED!")
    print(f"Model saved to: {OUTPUT_DIR}")
    print(f"Metrics saved to: {metrics_path}")
    print("\nFinal test metrics:")
    print(json.dumps(results["test_metrics"], indent=2))
    print("\nTest confusion matrix:")
    print(matrix)


if __name__ == "__main__":
    main()
