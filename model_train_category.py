# model_train_category.py
# Windows-compatible version

import os
import sys
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset

DATA_PATH = os.path.join("outputs", "train_with_category.csv")
MODEL_DIR = os.path.join("models", "category_classifier")

def compute_metrics(pred):
    preds = pred.predictions.argmax(-1)
    return {"accuracy": accuracy_score(pred.label_ids, preds)}

def main():
    print("Loading and preprocessing labeled disaster data...")
    # Windows fix: explicit utf-8 encoding when reading CSV
    df = pd.read_csv(DATA_PATH, encoding="utf-8")

    df = df[df["target"] == 1]
    print(f"{len(df)} disaster-related tweets found.")

    le = LabelEncoder()
    df["label_id"] = le.fit_transform(df["category"])
    label2id = dict(zip(le.classes_, le.transform(le.classes_)))
    id2label  = {v: k for k, v in label2id.items()}

    X_train, X_val, y_train, y_val = train_test_split(
        df["text"].tolist(), df["label_id"].tolist(), test_size=0.1, random_state=42
    )

    print("Loading tokenizer and encoding data...")
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    train_enc = tokenizer(X_train, truncation=True, padding=True, max_length=128)
    val_enc   = tokenizer(X_val,   truncation=True, padding=True, max_length=128)
    train_enc["labels"] = y_train
    val_enc["labels"]   = y_val

    train_ds = Dataset.from_dict(train_enc)
    val_ds   = Dataset.from_dict(val_enc)

    label2id = {str(label): int(idx) for label, idx in label2id.items()}
    id2label  = {int(idx): str(label) for label, idx in label2id.items()}

    print("Loading DistilBERT model...")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id
    )

    os.makedirs(MODEL_DIR, exist_ok=True)
    logs_dir = os.path.join(MODEL_DIR, "logs")

    training_args = TrainingArguments(
        output_dir=MODEL_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        logging_dir=logs_dir,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        # Windows fix: set dataloader_num_workers=0.
        # HuggingFace Trainer on Windows with num_workers > 0
        # triggers multiprocessing spawn errors unless inside __main__.
        dataloader_num_workers=0,
        use_cpu=not torch.cuda.is_available(),
    )

    print("Training starting...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics
    )

    trainer.train()
    print("Training completed.")

    print("Evaluating model...")
    trainer.evaluate()

    predictions = trainer.predict(val_ds)
    y_true = predictions.label_ids
    y_pred = predictions.predictions.argmax(-1)

    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=[id2label[i] for i in sorted(id2label)]))

    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score (weighted): {f1:.4f}")

    print("Saving model, tokenizer, and label encoders...")
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    # Windows fix: use pickle directly instead of pd.to_pickle —
    # identical behaviour but avoids a pandas deprecation warning on Windows.
    import pickle
    with open(os.path.join(MODEL_DIR, "label2id.pkl"), "wb") as f:
        pickle.dump(label2id, f)
    with open(os.path.join(MODEL_DIR, "id2label.pkl"), "wb") as f:
        pickle.dump(id2label, f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)

    print("All artifacts saved successfully.")


# Windows fix: REQUIRED guard — HuggingFace Trainer spawns subprocesses
if __name__ == "__main__":
    main()