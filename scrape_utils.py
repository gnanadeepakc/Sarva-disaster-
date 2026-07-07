# scrape_utils.py
# Windows-compatible version
# Key change: Telegram async function now uses asyncio.run()
# which works correctly on Windows (no uvloop needed).

import os
import asyncio
import requests
import feedparser
import praw
from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.tl.functions.messages import GetHistoryRequest

load_dotenv()

# 1. Reddit Scraper
def scrape_reddit(query, max_posts=20):
    reddit = praw.Reddit(
        client_id=os.getenv("REDDIT_CLIENT_ID"),
        client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
        user_agent=os.getenv("REDDIT_USER_AGENT")
    )
    results = []
    for submission in reddit.subreddit("all").search(query, limit=max_posts, sort="new"):
        results.append({
            "source": "Reddit",
            "title": submission.title,
            "text": submission.selftext,
            "url": submission.url
        })
    return results

# 2. NewsAPI
def scrape_newsapi(query):
    api_key = os.getenv("NEWSAPI_KEY")
    url = f"https://newsapi.org/v2/everything?q={query}&language=en&sortBy=publishedAt&apiKey={api_key}"
    res = requests.get(url).json()
    articles = res.get("articles", [])
    return [
        {
            "source": "NewsAPI",
            "text": a["title"] + " " + a.get("description", ""),
            "url": a["url"]
        }
        for a in articles
    ]

# 3. USGS Earthquake
def scrape_usgs():
    url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/significant_hour.geojson"
    res = requests.get(url).json()
    return [
        {
            "source": "USGS",
            "text": f"{x['properties']['place']} - M{x['properties']['mag']}",
            "url": x["properties"]["url"]
        }
        for x in res.get("features", [])
    ]

# 4. GDACS RSS Feed
def scrape_gdacs():
    feed = feedparser.parse("https://www.gdacs.org/xml/rss.xml")
    return [
        {"source": "GDACS", "text": entry.title, "url": entry.link}
        for entry in feed.entries
    ]

# 5. ReliefWeb API
def scrape_reliefweb(query):
    url = "https://api.reliefweb.int/v1/reports"
    params = {
        "appname": "disasterapp",
        "query[value]": query,
        "limit": 10,
        "fields[include][]": ["title", "url"]
    }
    res = requests.get(url, params=params).json()
    return [
        {
            "source": "ReliefWeb",
            "text": x["fields"]["title"],
            "url": x["fields"]["url"]
        }
        for x in res.get("data", [])
    ]

# 6. EONET API (NASA)
def scrape_eonet():
    url = "https://eonet.gsfc.nasa.gov/api/v3/events"
    res = requests.get(url).json()
    return [
        {
            "source": "EONET",
            "text": event["title"],
            "url": event["sources"][0]["url"] if event["sources"] else "N/A"
        }
        for event in res.get("events", [])
    ]

# 7. Telegram (Public Channel)
# Windows fix: replaced bare async function with a sync wrapper using asyncio.run().
# On Windows, the default event loop policy changed in Python 3.10+.
# We explicitly set WindowsSelectorEventLoopPolicy to avoid
# "Event loop is closed" errors with Telethon.
async def _telegram_fetch(channel_username, limit):
    api_id = int(os.getenv("TELEGRAM_API_ID"))
    api_hash = os.getenv("TELEGRAM_API_HASH")
    # Windows fix: session file stored in current working directory.
    # On Mac/Linux 'anon' resolves fine; on Windows an explicit path avoids
    # permission issues if the script runs from a read-only directory.
    session_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anon")
    client = TelegramClient(session_path, api_id, api_hash)
    await client.start()
    channel = await client.get_entity(channel_username)
    history = await client(GetHistoryRequest(
        peer=channel,
        limit=limit,
        offset_date=None,
        offset_id=0,
        max_id=0,
        min_id=0,
        add_offset=0,
        hash=0
    ))
    messages = [
        {
            "source": "Telegram",
            "text": msg.message,
            "url": f"https://t.me/{channel_username}/{msg.id}"
        }
        for msg in history.messages if msg.message
    ]
    await client.disconnect()
    return messages

def scrape_telegram_channel(channel_username, limit=10):
    """Sync wrapper — safe to call from any thread on Windows."""
    import sys
    if sys.platform == "win32":
        # Prevent 'RuntimeError: Event loop is closed' on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(_telegram_fetch(channel_username, limit))

# Combined
def scrape_all_sources(query="earthquake"):
    results = []
    results += scrape_reddit(query)
    results += scrape_newsapi(query)
    results += scrape_usgs()
    results += scrape_gdacs()
    results += scrape_reliefweb(query)
    results += scrape_eonet()
    return results
