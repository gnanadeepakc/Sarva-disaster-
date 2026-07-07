# keyword_mapper.py
# Windows-compatible version

import os
import json
import pandas as pd
from collections import defaultdict
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH      = os.path.join("data", "train.csv")
OUTPUT_CSV     = os.path.join("outputs", "train_with_category.csv")
OUTPUT_MAPPING = os.path.join("outputs", "keyword_category_mapping.json")

CATEGORIES = [
    "Fire", "Flood", "Earthquake", "Landslide", "Accident",
    "Explosion", "Rescue", "Medical Emergency", "Evacuation",
    "Terrorism", "Weather", "Collapse", "War", "Other"
]

N_CLUSTERS  = 40
EMBED_MODEL = "all-MiniLM-L6-v2"

def load_keywords():
    # Windows fix: explicit utf-8 encoding
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    kws = df["keyword"].dropna().unique()
    return [k.strip().replace("%20", " ") for k in kws]

def cluster_keywords(keywords):
    model = SentenceTransformer(EMBED_MODEL)
    embeds = model.encode(keywords, show_progress_bar=True)
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42).fit(embeds)
    clusters = defaultdict(list)
    for kw, cid in zip(keywords, kmeans.labels_):
        clusters[cid].append(kw)
    return clusters, model

def map_keywords_to_categories(keywords, model):
    cat_emb  = model.encode(CATEGORIES)
    kw_embeds = model.encode(keywords)
    mapping = {}
    for kw, emb in zip(keywords, kw_embeds):
        sims = cosine_similarity([emb], cat_emb)[0]
        mapping[kw] = CATEGORIES[sims.argmax()]
    return mapping

def main():
    print("Loading keywords...")
    keywords = load_keywords()
    print(f"{len(keywords)} unique keywords found.")

    print("Clustering keywords for review...")
    clusters, model = cluster_keywords(keywords)
    for cid, ks in clusters.items():
        print(f"\nCluster {cid} ({len(ks)}): {ks[:10]}{'...' if len(ks) > 10 else ''}")

    print("\nMapping keywords to categories...")
    mapping = map_keywords_to_categories(keywords, model)
    os.makedirs("outputs", exist_ok=True)
    # Windows fix: explicit utf-8 encoding when writing JSON
    with open(OUTPUT_MAPPING, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)

    print("Enriching dataset with categories...")
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    df["keyword_clean"] = df["keyword"].fillna("").str.replace("%20", " ")
    df["category"] = df["keyword_clean"].apply(lambda k: mapping.get(k.strip(), "Other"))
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Saved enriched data to {OUTPUT_CSV}")


# Windows fix: guard for KMeans / SentenceTransformer multiprocessing
if __name__ == "__main__":
    main()
