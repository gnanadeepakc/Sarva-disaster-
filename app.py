# app.py — SARVA Dashboard with smart geo-tagging
import os, json, glob, re, sys
from flask import Flask, render_template, jsonify
from apscheduler.schedulers.background import BackgroundScheduler

app = Flask(__name__)

def extract_coords(text):
    """Extract (lat, lon) from text like (39.33, -119.04)"""
    match = re.search(r'\((-?\d+\.\d+),\s*(-?\d+\.\d+)\)', text)
    if match:
        return float(match.group(1)), float(match.group(2))
    return None, None

# Hardcoded location database for common place names
LOCATION_DB = {
    "texas": (31.0, -100.0), "california": (36.7, -119.7),
    "nevada": (39.5, -116.9), "new mexico": (34.5, -106.0),
    "alaska": (64.2, -153.0), "florida": (27.6, -81.5),
    "idaho": (44.0, -114.7), "oregon": (43.8, -120.5),
    "washington": (47.4, -120.5), "mississippi": (32.7, -89.7),
    "north carolina": (35.5, -79.0), "philippines": (12.8, 121.8),
    "greece": (39.0, 22.0), "australia": (-25.0, 133.0),
    "chile": (-35.0, -71.0), "nepal": (28.3, 84.1),
    "india": (20.6, 78.9), "japan": (36.2, 138.2),
    "indonesia": (-0.8, 113.9), "turkey": (38.9, 35.2),
    "myanmar": (19.2, 96.7), "haiti": (18.9, -72.3),
    "iran": (32.4, 53.7), "pakistan": (30.4, 69.3),
    "italy": (41.9, 12.5), "mexico": (23.6, -102.5),
    "usa": (37.0, -95.7), "united states": (37.0, -95.7),
}

def get_location(post):
    text  = (post.get("text") or "").lower()
    title = (post.get("title") or "").lower()
    combined = text + " " + title

    # Try coordinate extraction first
    lat, lon = extract_coords(post.get("text") or "")
    if lat:
        return lat, lon

    # Try place name matching
    for place, coords in LOCATION_DB.items():
        if place in combined:
            return coords

    return None, None

def get_latest_scraped_data():
    folder = "outputs"
    if not os.path.exists(folder):
        return []
    files = sorted(
        glob.glob(os.path.join(folder, "disaster_reports_*.json")),
        key=os.path.getmtime, reverse=True
    )
    if not files:
        return []
    with open(files[0], "r", encoding="utf-8") as f:
        return json.load(f)

def process_posts(posts):
    results = []
    for post in posts:
        if not isinstance(post, dict):
            continue
        text = str(post.get("text") or post.get("title") or "").strip()
        if not text:
            continue
        category = str(post.get("category") or "Other").strip().capitalize()
        lat, lon = get_location(post)
        results.append({
            "source":    str(post.get("source") or "Unknown"),
            "title":     str(post.get("title") or ""),
            "text":      text,
            "url":       str(post.get("url") or "#"),
            "category":  category,
            "latitude":  lat,
            "longitude": lon,
            "location":  "Unknown",
        })
    return results

def auto_scrape():
    print("Auto-scraping new disaster data...")
    try:
        import subprocess
        subprocess.run([sys.executable, "tweet.py"], check=True)
        print("Auto-scrape complete.")
    except Exception as e:
        print(f"Auto-scrape failed: {e}")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/alerts")
def alerts():
    try:
        posts = get_latest_scraped_data()
        return jsonify(process_posts(posts))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/stats")
def stats():
    try:
        posts  = get_latest_scraped_data()
        alerts = process_posts(posts)
        cats, sources = {}, {}
        for a in alerts:
            cats[a["category"]]  = cats.get(a["category"], 0) + 1
            sources[a["source"]] = sources.get(a["source"], 0) + 1
        return jsonify({"total": len(alerts), "categories": cats, "sources": sources})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/scrape-now")
def scrape_now():
    try:
        auto_scrape()
        return jsonify({"status": "Scrape complete!"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    scheduler = BackgroundScheduler()
    scheduler.add_job(auto_scrape, "interval", minutes=10)
    scheduler.start()
    print("Auto-scraper started — runs every 10 minutes.")
    app.run(debug=True, use_reloader=False, host="127.0.0.1", port=8000)