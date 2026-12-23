
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

# ---------------- CONFIGURATION ----------------

DATA_FILE = Path("datasets/voice_detection/processed/icfd_train.csv")
OUTPUT_DIR = Path("ai_models/voice_detection/model_output")

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
TEST_SIZE = 0.20
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------------- LOAD DATA ----------------

print("Loading processed conversations...")

df = pd.read_csv(DATA_FILE)

df = df.dropna(subset=["text", "label", "scenario_id"])
df["label"] = df["label"].astype(int)

# ---------------- SCENARIO-AWARE SPLIT ----------------

print("Preparing scenario-held-out validation split...")

splitter = GroupShuffleSplit(
    n_splits=200,
    test_size=TEST_SIZE,
    random_state=SEED,
)

best_split = None
best_score = float("inf")
overall_ratio = df["label"].mean()

for train_idx, val_idx in splitter.split(
    df,
    df["label"],
    groups=df["scenario_id"],
):
    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]

    if train_df["label"].nunique() < 2 or val_df["label"].nunique() < 2:
        continue

    ratio_difference = abs(val_df["label"].mean() - overall_ratio)
    size_difference = abs(len(val_df) / len(df) - TEST_SIZE)

    score = ratio_difference + size_difference

    if score < best_score:
        best_score = score
        best_split = (train_idx, val_idx)

if best_split is None:
    raise RuntimeError(
        "Could not create a scenario-held-out split containing both labels."
    )

train_df = df.iloc[best_split[0]].reset_index(drop=True)
val_df = df.iloc[best_split[1]].reset_index(drop=True)

train_scenarios = set(train_df["scenario_id"])
val_scenarios = set(val_df["scenario_id"])

assert train_scenarios.isdisjoint(val_scenarios)

print("Training conversations:", len(train_df))
print("Validation conversations:", len(val_df))
print("Training scenarios:", sorted(train_scenarios))
print("Validation scenarios:", sorted(val_scenarios))
print("Training label counts:", train_df["label"].value_counts().to_dict())
print("Validation label counts:", val_df["label"].value_counts().to_dict())

# ---------------- TOKENIZER ----------------

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class ConversationDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe):
        self.texts = dataframe["text"].astype(str).tolist()
        self.labels = dataframe["label"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        encoding = tokenizer(
            self.texts[index],
            truncation=True,
            max_length=MAX_LENGTH,
        )

        encoding["labels"] = int(self.labels[index])
        return encoding

train_dataset = ConversationDataset(train_df)
val_dataset = ConversationDataset(val_df)

# ---------------- MODEL ----------------

print("\nLoading DistilBERT classification model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "LEGITIMATE", 1: "SCAM"},
    label2id={"LEGITIMATE": 0, "SCAM": 1},
)

if torch.cuda.is_available():
    print("Training device: CUDA GPU")
    model.gradient_checkpointing_enable()
else:
    print("Training device: CPU")

# ---------------- METRICS ----------------

def compute_metrics(eval_prediction):
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=[1],
        average="binary",
        zero_division=0,
    )

    return {
        "accuracy": accuracy_score(labels, predictions),
        "scam_precision": precision,
        "scam_recall": recall,
        "scam_f1": f1,
    }

# ---------------- TRAINING ----------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR / "checkpoints"),
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    fp16=torch.cuda.is_available(),
    gradient_checkpointing=torch.cuda.is_available(),
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="scam_f1",
    greater_is_better=True,
    save_total_limit=2,
    logging_steps=100,
    report_to="none",
    seed=SEED,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

print("\nStarting training...")
trainer.train()

# ---------------- EVALUATION ----------------

print("\nEvaluating on held-out scenarios...")

results = trainer.evaluate()

predictions = trainer.predict(val_dataset)
predicted_labels = np.argmax(predictions.predictions, axis=-1)
actual_labels = predictions.label_ids

matrix = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1],
)

print("\nConfusion matrix:")
print(matrix)

print("\nValidation metrics:")
print(json.dumps(results, indent=2))

# ---------------- SAVE MODEL ----------------

FINAL_DIR = OUTPUT_DIR / "final_model"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

trainer.save_model(str(FINAL_DIR))
tokenizer.save_pretrained(str(FINAL_DIR))

with open(FINAL_DIR / "training_results.json", "w", encoding="utf-8") as file:
    json.dump(
        {
            "model": MODEL_NAME,
            "training_samples": len(train_df),
            "validation_samples": len(val_df),
            "training_scenarios": sorted(map(str, train_scenarios)),
            "validation_scenarios": sorted(map(str, val_scenarios)),
            "validation_metrics": results,
            "confusion_matrix": matrix.tolist(),
            "warning": (
                "Synthetic dataset evaluation only. "
                "Independent real-world validation is required."
            ),
        },
        file,
        indent=2,
        default=str,
    )

print("\nTRAINING COMPLETE!")
print("Saved model:", FINAL_DIR.resolve())
print("Results:", (FINAL_DIR / "training_results.json").resolve())
