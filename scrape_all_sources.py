# scrape_all_sources.py
# Windows-compatible version

import os
import asyncio
import sys
import requests
import feedparser
import praw
from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.tl.functions.messages import GetHistoryRequest

load_dotenv()

# --- Config ---
REDDIT_CLIENT_ID     = os.getenv("REDDIT_CLIENT_ID")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET")
REDDIT_USER_AGENT    = os.getenv("REDDIT_USER_AGENT")
TELEGRAM_API_ID      = int(os.getenv("TELEGRAM_API_ID"))
TELEGRAM_API_HASH    = os.getenv("TELEGRAM_API_HASH")
NEWSAPI_KEY          = os.getenv("NEWSAPI_KEY")

# --- Helper: Unified format ---
def format_data(source, title, text, url, label=0, category="unknown"):
    return {
        "source": source,
        "title": title,
        "text": text,
        "url": url,
        "label": label,
        "category": category
    }

# --- Reddit ---
def scrape_reddit(query, max_posts=20):
    reddit = praw.Reddit(
        client_id=REDDIT_CLIENT_ID,
        client_secret=REDDIT_CLIENT_SECRET,
        user_agent=REDDIT_USER_AGENT
    )
    results = []
    for submission in reddit.subreddit("all").search(query, limit=max_posts, sort="new"):
        results.append(format_data(
            source="Reddit",
            title=submission.title,
            text=submission.selftext,
            url=submission.url,
            label=1,
            category=query
        ))
    return results

# --- NewsAPI ---
def scrape_newsapi(query, max_posts=20):
    url = (
        f"https://newsapi.org/v2/everything"
        f"?q={query}&language=en&sortBy=publishedAt"
        f"&pageSize={max_posts}&apiKey={NEWSAPI_KEY}"
    )
    res = requests.get(url).json()
    articles = res.get("articles", [])[:max_posts]
    return [
        format_data(
            source="NewsAPI",
            title=a.get("title", ""),
            text=a.get("description", ""),
            url=a.get("url", ""),
            label=1,
            category=query
        )
        for a in articles
    ]

# --- USGS ---
def scrape_usgs(max_posts=20):
    url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson"
    res = requests.get(url).json()
    features = sorted(
        res.get("features", []),
        key=lambda x: x["properties"].get("time", 0),
        reverse=True
    )[:max_posts]
    return [
        format_data(
            source="USGS",
            title=f"{x['properties'].get('place', 'Unknown')} - M{x['properties'].get('mag', '?')}",
            text=x["properties"].get("title", ""),
            url=x["properties"].get("url", ""),
            label=1,
            category="earthquake"
        )
        for x in features
    ]

# --- ReliefWeb ---
def scrape_reliefweb(max_posts=20):
    url = "https://reliefweb.int/disasters/rss"
    feed = feedparser.parse(url)
    entries = feed.entries[:max_posts]
    return [
        format_data(
            source="ReliefWeb",
            title=entry.title,
            text=entry.summary,
            url=entry.link,
            label=1,
            category="disaster"
        )
        for entry in entries
    ]

# --- GDACS ---
def scrape_gdacs(max_posts=20):
    url = "https://www.gdacs.org/rss.aspx"
    feed = feedparser.parse(url)
    entries = feed.entries[:max_posts]
    return [
        format_data(
            source="GDACS",
            title=entry.title,
            text=entry.summary,
            url=entry.link,
            label=1,
            category="disaster"
        )
        for entry in entries
    ]

# --- NASA EONET ---
def scrape_eonet(max_posts=20):
    url = "https://eonet.gsfc.nasa.gov/api/v3/events"
    res = requests.get(url).json()
    events = sorted(
        res.get("events", []),
        key=lambda e: e.get("geometry", [{}])[0].get("date", ""),
        reverse=True
    )[:max_posts]
    return [
        format_data(
            source="EONET",
            title=event["title"],
            text=event.get("description", ""),
            url=event["sources"][0]["url"] if event.get("sources") else "",
            label=1,
            category="disaster"
        )
        for event in events
    ]

# --- Telegram ---
# Windows fix: Telethon's sync shortcut (TelegramClient as context manager
# with .sync) can hang on Windows because it uses a background thread with
# its own event loop that conflicts with Python 3.10+ on Windows.
# Solution: use a plain async function + asyncio.run() with
# WindowsSelectorEventLoopPolicy set beforehand.

async def _fetch_telegram(channel_username, limit):
    # Session file next to this script — avoids path issues on Windows
    session_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "session_name")
    client = TelegramClient(session_path, TELEGRAM_API_ID, TELEGRAM_API_HASH)
    await client.connect()
    if not await client.is_user_authorized():
        print("Telegram session not authorized. Run auth once interactively.")
        await client.disconnect()
        return []
    entity = await client.get_entity(channel_username)
    messages = await client(GetHistoryRequest(
        peer=entity,
        limit=limit,
        offset_date=None,
        offset_id=0,
        max_id=0,
        min_id=0,
        add_offset=0,
        hash=0
    ))
    results = [
        format_data(
            source="Telegram",
            title=f"Message from {channel_username}",
            text=msg.message,
            url=f"https://t.me/{channel_username.replace('@', '')}/{msg.id}",
            label=1,
            category="disaster"
        )
        for msg in messages.messages if hasattr(msg, "message") and msg.message
    ]
    await client.disconnect()
    return results

def scrape_telegram(channel_username="reliefweb", limit=20):
    """Sync entry point for Telegram scraping — Windows-safe."""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(_fetch_telegram(channel_username, limit))

# --- Unified All Sources ---
def scrape_all(limit_per_source=20, query="earthquake"):
    return (
        scrape_reddit(query, max_posts=limit_per_source) +
        scrape_newsapi(query, max_posts=limit_per_source) +
        scrape_usgs(max_posts=limit_per_source) +
        scrape_reliefweb(max_posts=limit_per_source) +
        scrape_gdacs(max_posts=limit_per_source) +
        scrape_eonet(max_posts=limit_per_source) +
        scrape_telegram(limit=limit_per_source)
    )
