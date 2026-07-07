# model_train_binary.py
# Windows-compatible version

import os
import sys
import subprocess
import torch
import json
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

NUM_WORKERS = 0 if sys.platform == "win32" else 2

def get_latest_json_file(folder="outputs"):
    os.makedirs(folder, exist_ok=True)
    files = [f for f in os.listdir(folder) if f.endswith(".json") and f.startswith("disaster_reports")]
    if not files:
        print("No scraped data found. Running tweet.py to scrape data first...")
        subprocess.run([sys.executable, "tweet.py"], check=True)
        files = [f for f in os.listdir(folder) if f.endswith(".json") and f.startswith("disaster_reports")]
    if not files:
        raise FileNotFoundError("No disaster_reports JSON found even after scraping. Check .env API keys.")
    files.sort(key=lambda f: os.path.getmtime(os.path.join(folder, f)), reverse=True)
    return os.path.join(folder, files[0])

def load_data():
    filepath = get_latest_json_file()
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} records from: {filepath}")
    return data

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

class DisasterDataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=128)
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def main():
    data = load_data()
    texts  = [item["text"]  for item in data if isinstance(item, dict) and item.get("text")]
    labels = [1 if item.get("label", 0) == 1 else 0 for item in data if isinstance(item, dict) and item.get("text")]

    dataset = DisasterDataset(texts, labels)

    train_size = int(0.8 * len(dataset))
    val_size   = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_dataset,   batch_size=16, num_workers=NUM_WORKERS)

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
        id2label={0: "not_disaster", 1: "disaster"},
        label2id={"not_disaster": 0, "disaster": 1}
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=5e-5)

    EPOCHS = 3
    for epoch in range(EPOCHS):
        model.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        total_loss = 0
        for batch in loop:
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss    = outputs.loss
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            loop.set_postfix(loss=loss.item())
        print(f"Epoch {epoch+1} loss: {total_loss:.4f}")

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds   = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            lbls    = batch["labels"].cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(lbls)

    print(f"\nValidation Accuracy: {accuracy_score(all_labels, all_preds):.4f}")

    # Fix: only show labels that actually appear in the validation set
    unique_labels = sorted(set(all_labels) | set(all_preds))
    label_names   = {0: "Not Disaster", 1: "Disaster"}
    target_names  = [label_names[l] for l in unique_labels]
    print(classification_report(all_labels, all_preds, labels=unique_labels, target_names=target_names))

    MODEL_DIR = os.path.join("models", "binary_disaster_classifier")
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    print(f"\nBinary classifier saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()