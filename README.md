# SARVA — Disaster Response Intelligent System
## Windows Setup Guide

### 1. Prerequisites
- Python 3.10 or 3.11 (recommended)
- Git for Windows
- (Optional) CUDA-capable GPU for faster model training

### 2. Create a virtual environment
```
python -m venv venv
venv\Scripts\activate
```

### 3. Install PyTorch (CPU or GPU)
Go to https://pytorch.org/get-started/locally/ and copy the right command.
Example for CPU-only:
```
pip install torch torchvision torchaudio
```

### 4. Install all other dependencies
```
pip install -r requirements.txt
```

### 5. Download the spaCy model
```
python -m spacy download en_core_web_sm
```

### 6. Configure environment variables
Edit `.env` with your API keys (already present).

### 7. Run order
```
# Step 1 — scrape disaster data
python tweet.py

# Step 2 — map keywords to categories
python keyword_mapper.py

# Step 3 — cluster/label keywords (optional review)
python labelizer.py

# Step 4 — train binary classifier (disaster vs not)
python model_train_binary.py

# Step 5 — train category classifier (flood, fire, etc.)
python model_train_category.py
```

---

## Windows-specific changes made to the codebase

| File | Issue | Fix |
|---|---|---|
| `scrape_all_sources.py` | `TelegramClient` used as sync context manager (hangs on Windows) | Replaced with `async` function + `asyncio.run()` with `WindowsSelectorEventLoopPolicy` |
| `scrape_utils.py` | Same Telethon sync issue | Same fix; session path now absolute |
| `tweet.py` | Default file encoding (cp1252) breaks non-ASCII location names | Added `encoding="utf-8"` to all file writes |
| `geo_utils.py` | `ssl_context` kwarg silently ignored by Nominatim on Windows | Set `ssl._create_default_https_context` globally instead |
| `model_train_binary.py` | `DataLoader` with `num_workers > 0` deadlocks on Windows (spawn) | Set `num_workers=0` on Windows; added `if __name__ == "__main__"` guard |
| `model_train_category.py` | HuggingFace `Trainer` spawns workers → deadlock without guard | Added `dataloader_num_workers=0`; added `if __name__ == "__main__"` guard |
| `keyword_mapper.py` | CSV/JSON read without encoding → cp1252 errors | Added `encoding="utf-8"` everywhere |
| `labelizer.py` | JSON keys were `int` → not serialisable on Windows json module | Converted cluster map keys to `str` before dump |
| `model_utils.py` | Minor: no encoding on `config.json` open | Added `encoding="utf-8"` |
| `requirements.txt` | Missing ML deps (`spacy`, `sentence-transformers`, etc.) | Added all required packages with Windows install notes |
