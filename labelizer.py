# labelizer.py
# Windows-compatible version

import os
import json
import pandas as pd
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
from collections import defaultdict
from tqdm import tqdm

INPUT_PATH       = os.path.join("data", "train.csv")
NUM_CLUSTERS     = 40
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"
LABEL_SAVE_PATH  = os.path.join("outputs", "keyword_clusters.json")

def load_unique_keywords(filepath):
    # Windows fix: explicit utf-8 encoding
    df = pd.read_csv(filepath, encoding="utf-8")
    keywords = df["keyword"].dropna().unique()
    keywords = [kw.replace("%20", " ") for kw in keywords]
    return list(set(keywords))

def generate_embeddings(keywords):
    model = SentenceTransformer(EMBEDDING_MODEL)
    return model.encode(keywords, show_progress_bar=True), model

def cluster_keywords(embeddings, keywords, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(embeddings)
    cluster_map = defaultdict(list)
    for keyword, cluster_id in zip(keywords, clusters):
        cluster_map[cluster_id].append(keyword)
    return dict(cluster_map)


def main():
    print(f"Loading keywords from {INPUT_PATH}...")
    keywords = load_unique_keywords(INPUT_PATH)
    print(f"Loaded {len(keywords)} unique keywords.")

    print("Generating embeddings...")
    embeddings, model = generate_embeddings(keywords)

    print("Clustering keywords...")
    cluster_map = cluster_keywords(embeddings, keywords, NUM_CLUSTERS)

    print(f"Found {len(cluster_map)} clusters.\n")
    for cid, kws in sorted(cluster_map.items()):
        print(f"Cluster {cid} ({len(kws)} labels):")
        for kw in sorted(kws):
            print(f" - {kw}")
        print()

    os.makedirs("outputs", exist_ok=True)
    # Windows fix: convert int keys to strings for JSON serialisation
    cluster_map_serialisable = {str(k): v for k, v in cluster_map.items()}
    with open(LABEL_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(cluster_map_serialisable, f, indent=2, ensure_ascii=False)
    print(f"Clusters saved to {LABEL_SAVE_PATH}")


# Windows fix: guard for SentenceTransformer / KMeans multiprocessing
if __name__ == "__main__":
    main()
