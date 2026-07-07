# model_utils.py
# Windows-compatible version (no structural changes needed —
# annotated for clarity)

import os
import json
import pickle
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

def load_model(model_path):
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    model.eval()

    # Try to load label mapping from config.json
    id2label = {}
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        # Windows fix: explicit utf-8 encoding
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
            id2label = config.get("id2label", {})

    # Fallback: load from pickle
    pkl_path = os.path.join(model_path, "id2label.pkl")
    if not id2label and os.path.exists(pkl_path):
        with open(pkl_path, "rb") as f:
            id2label = pickle.load(f)

    return tokenizer, model, id2label

def predict(text, tokenizer, model, id2label):
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, padding=True, max_length=128
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    predicted_class_id = logits.argmax().item()
    return id2label.get(str(predicted_class_id), str(predicted_class_id))
