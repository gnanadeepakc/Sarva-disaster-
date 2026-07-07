# tweet.py
# Windows-compatible version

import os
import sys
import json
import asyncio
from datetime import datetime

# Windows fix: import scrape_all from the corrected scrape_all_sources module
from scrape_all_sources import scrape_all

def save_json(data, output_dir="outputs"):
    # Windows fix: os.makedirs with exist_ok is fine on Windows,
    # but backslash paths are handled automatically by os.path.join.
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"disaster_reports_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)

    # Windows fix: open with explicit utf-8 encoding.
    # On Windows the default encoding is cp1252 which breaks
    # non-ASCII characters (common in disaster location names).
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(data)} posts to {filepath}")

def main():
    # Windows fix: multiprocessing / asyncio guard required on Windows
    # when using frozen executables or scripts with spawn start method.
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    print("Fetching disaster posts...")
    all_data = scrape_all()
    save_json(all_data)

if __name__ == "__main__":
    main()
