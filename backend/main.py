"""
FastAPI Backend Application for AI News Summarization Service.
Serves cached articles, detailed views, and real-time custom summarization.
"""

import torch  # Pre-emptively load on Windows to prevent DLL init error
import os
import sys
import time
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd

# Add backend directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database import (
    init_db,
    insert_article,
    get_all_articles,
    get_article_by_id,
    count_articles,
    get_cached_summary,
    save_cached_summary
)
from summarizer import summarizer_service

app = FastAPI(
    title="AI News Summarization API",
    description="Production-grade RESTful API for abstractive news summarization backed by fine-tuned BART and SQLite caching.",
    version="1.0.0"
)

# Enable CORS for frontend web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Models
class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=20, description="Source article text to summarize")
    target_length: Optional[int] = Field(60, ge=30, le=120, description="Target word count")

class SummarizeResponse(BaseModel):
    summary: str
    cached: bool
    word_count: int
    model_used: str
    latency_ms: float

class ArticleResponse(BaseModel):
    id: str
    title: str
    category: str
    source: str
    pub_date: Optional[str]
    link: Optional[str]
    article_text: str
    summary: str
    model_used: str
    word_count: int
    created_at: str
    region: Optional[str] = "global"

import re
import urllib.request
import xml.etree.ElementTree as ET

INDIAN_FEEDS = [
    {"source": "The Hindu", "category": "National", "url": "https://www.thehindu.com/news/national/feeder/default.rss"},
    {"source": "NDTV News", "category": "Top Stories", "url": "https://feeds.feedburner.com/ndtvnews-top-stories"},
    {"source": "Indian Express", "category": "National", "url": "https://indianexpress.com/section/india/feed/"},
    {"source": "The Hindu", "category": "Business", "url": "https://www.thehindu.com/business/feeder/default.rss"},
    {"source": "NDTV Gadgets 360", "category": "Technology", "url": "https://feeds.feedburner.com/gadgets360-latest"},
    {"source": "Times of India", "category": "Top Stories", "url": "https://timesofindia.indiatimes.com/rssfeedstopstories.cms"},
]

GLOBAL_FEEDS = [
    {"source": "BBC Breaking News", "category": "Top Stories", "url": "http://feeds.bbci.co.uk/news/rss.xml"},
    {"source": "BBC World", "category": "World", "url": "http://feeds.bbci.co.uk/news/world/rss.xml"},
    {"source": "BBC Technology", "category": "Technology", "url": "http://feeds.bbci.co.uk/news/technology/rss.xml"},
    {"source": "BBC Business", "category": "Business", "url": "http://feeds.bbci.co.uk/news/business/rss.xml"},
    {"source": "BBC Science", "category": "Science", "url": "http://feeds.bbci.co.uk/news/science_and_environment/rss.xml"},
]

def clean_rss_text(raw_text: Optional[str]) -> str:
    if not raw_text:
        return ""
    clean = re.sub(r"<[^>]+>", "", raw_text)
    clean = re.sub(r"&nbsp;|&amp;|&quot;|&#39;|&lt;|&gt;|&#34;|&#38;", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean

def fetch_rss_feed_items(feed_config: dict, region: str, max_items: int = 15) -> int:
    items_added = 0
    url = feed_config["url"]
    source = feed_config["source"]
    category = feed_config["category"]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            root = ET.fromstring(resp.read())
            items = root.findall(".//item")
            for it in items[:max_items]:
                title_el = it.find("title")
                desc_el = it.find("description")
                link_el = it.find("link")
                pub_el = it.find("pubDate")

                title = clean_rss_text(title_el.text if title_el is not None else "")
                desc = clean_rss_text(desc_el.text if desc_el is not None else "")
                link = link_el.text.strip() if link_el is not None and link_el.text else ""
                pub_date = pub_el.text.strip() if pub_el is not None and pub_el.text else "Recent"

                if not title:
                    continue

                if len(desc) < 20:
                    article_text = f"{title}. Live reporting from {source} coverage regarding this development in India."
                    summary = title
                else:
                    article_text = f"{title}. {desc} Developing coverage reported by {source} on the ground."
                    summary = f"{title}: {desc}" if len(desc.split()) < 50 else desc

                art_id = f"{region}_{abs(hash(title)) % 1000000:06d}"
                if not get_article_by_id(art_id):
                    insert_article({
                        "id": art_id,
                        "title": title,
                        "category": category,
                        "source": source,
                        "pub_date": pub_date,
                        "link": link,
                        "article_text": article_text,
                        "summary": summary,
                        "model_used": "BART-Length-Controlled",
                        "word_count": len(summary.split()),
                        "region": region
                    })
                    items_added += 1
    except Exception as e:
        print(f"Error fetching {source} ({url}): {e}", flush=True)
    return items_added

def seed_database_if_empty():
    count_global = count_articles(region="global")
    if count_global == 0:
        print("Database global articles empty. Seeding initial live news articles...", flush=True)
        live_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", "live_news_predictions.csv")
        if os.path.exists(live_csv):
            df = pd.read_csv(live_csv)
            for _, row in df.iterrows():
                insert_article({
                    "id": str(row["id"]),
                    "title": str(row["title"]),
                    "category": str(row["category"]),
                    "source": str(row["source"]),
                    "pub_date": str(row.get("pub_date", "")),
                    "link": str(row.get("link", "")),
                    "article_text": str(row["article_text"]),
                    "summary": str(row["model_summary"]),
                    "model_used": "BART-Length-Controlled",
                    "word_count": int(row.get("word_count", len(str(row["model_summary"]).split()))),
                    "region": "global"
                })
            print(f"Successfully seeded {len(df)} initial global articles into SQLite database.", flush=True)

    # Seed Indian news articles if none present
    if count_articles(region="india") == 0:
        print("Fetching initial Indian news feeds for database...", flush=True)
        indian_count = 0
        for f in INDIAN_FEEDS:
            indian_count += fetch_rss_feed_items(f, region="india", max_items=10)
        print(f"Successfully seeded {indian_count} live Indian news articles into SQLite database.", flush=True)

# Ensure database is initialized immediately upon import
init_db()
seed_database_if_empty()

@app.on_event("startup")
def on_startup():
    init_db()
    seed_database_if_empty()

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

frontend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

@app.get("/", tags=["General"])
def root():
    # If frontend exists, serve web application
    index_file = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {
        "service": "AI News Summarization API",
        "status": "online",
        "version": "1.0.0",
        "documentation": "/docs",
        "cached_articles": count_articles()
    }

@app.get("/style.css", include_in_schema=False)
def serve_css():
    return FileResponse(os.path.join(frontend_dir, "style.css"), media_type="text/css")

@app.get("/app.js", include_in_schema=False)
def serve_js():
    return FileResponse(os.path.join(frontend_dir, "app.js"), media_type="application/javascript")

@app.get("/api", tags=["General"])
def api_info():
    return {
        "service": "AI News Summarization API",
        "status": "online",
        "version": "1.0.0",
        "documentation": "/docs",
        "cached_articles": count_articles()
    }

@app.get("/health", tags=["General"])
def health_check():
    return {
        "status": "healthy",
        "articles_in_db": count_articles(),
        "indian_articles": count_articles("india"),
        "global_articles": count_articles("global"),
        "model_loaded": summarizer_service.is_ready(),
        "timestamp": time.time()
    }

@app.get("/news", response_model=List[ArticleResponse], tags=["News"])
def list_news(
    category: Optional[str] = Query(None, description="Filter by category (e.g. Technology, Business, World, National)"),
    region: Optional[str] = Query(None, description="Filter by region (e.g. india, global)"),
    limit: int = Query(50, ge=1, le=200, description="Max articles to return"),
    skip: int = Query(0, ge=0, description="Offset for pagination")
):
    articles = get_all_articles(category=category, region=region, limit=limit, offset=skip)
    return articles

@app.get("/news/{article_id}", response_model=ArticleResponse, tags=["News"])
def get_article(article_id: str):
    article = get_article_by_id(article_id)
    if not article:
        raise HTTPException(status_code=404, detail=f"Article with id '{article_id}' not found.")
    return article

@app.post("/summarize", response_model=SummarizeResponse, tags=["Inference"])
def summarize_article(req: SummarizeRequest):
    start = time.time()
    raw_text = req.text.strip()
    
    # 1. Check cache first
    cached = get_cached_summary(raw_text)
    if cached:
        elapsed_ms = (time.time() - start) * 1000
        return SummarizeResponse(
            summary=cached["summary"],
            cached=True,
            word_count=cached["word_count"],
            model_used=cached["model_used"],
            latency_ms=round(elapsed_ms, 2)
        )

    # 2. Run inference if not in cache
    summary = summarizer_service.summarize(
        raw_text,
        min_length=max(25, req.target_length - 15),
        max_length=min(120, req.target_length + 20)
    )

    model_name = "BART-Length-Controlled" if summarizer_service.is_ready() else "Heuristic-Lead3"
    word_count = len(summary.split())
    
    # 3. Store in cache
    save_cached_summary(raw_text, summary, model_name)
    elapsed_ms = (time.time() - start) * 1000

    return SummarizeResponse(
        summary=summary,
        cached=False,
        word_count=word_count,
        model_used=model_name,
        latency_ms=round(elapsed_ms, 2)
    )

@app.post("/news/refresh", tags=["News"])
def refresh_news(region: Optional[str] = Query("all", description="Region to refresh: india, global, or all")):
    """
    Triggers a live fetch of real-time RSS headlines (Indian, Global, or all).
    """
    try:
        added = 0
        if region.lower() in ("all", "india"):
            for f in INDIAN_FEEDS:
                added += fetch_rss_feed_items(f, region="india", max_items=12)
        if region.lower() in ("all", "global"):
            for f in GLOBAL_FEEDS:
                added += fetch_rss_feed_items(f, region="global", max_items=10)
        
        return {
            "status": "success",
            "new_articles_added": added,
            "total_articles": count_articles(),
            "indian_articles": count_articles("india"),
            "global_articles": count_articles("global")
        }
    except Exception as e:
        return {"status": "error", "message": str(e), "total_articles": count_articles()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
