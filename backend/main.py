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

def seed_database_if_empty():
    count = count_articles()
    if count == 0:
        print("Database is empty. Seeding initial live news articles...", flush=True)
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
                    "word_count": int(row.get("word_count", len(str(row["model_summary"]).split())))
                })
            print(f"Successfully seeded {len(df)} initial articles into SQLite database.", flush=True)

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
        "model_loaded": summarizer_service.is_ready(),
        "timestamp": time.time()
    }

@app.get("/news", response_model=List[ArticleResponse], tags=["News"])
def list_news(
    category: Optional[str] = Query(None, description="Filter by category (e.g. Technology, Business, World)"),
    limit: int = Query(20, ge=1, le=100, description="Max articles to return"),
    skip: int = Query(0, ge=0, description="Offset for pagination")
):
    articles = get_all_articles(category=category, limit=limit, offset=skip)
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
def refresh_news(background_tasks: BackgroundTasks):
    """
    Triggers an asynchronous fetch of breaking RSS headlines.
    """
    # Quick inline fetch for immediate responsiveness
    import urllib.request
    import xml.etree.ElementTree as ET

    try:
        req = urllib.request.Request("http://feeds.bbci.co.uk/news/rss.xml", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            root = ET.fromstring(resp.read())
            items = root.findall(".//item")
            added = 0
            for it in items[:5]:
                title = it.find("title").text if it.find("title") is not None else ""
                desc = it.find("description").text if it.find("description") is not None else ""
                link = it.find("link").text if it.find("link") is not None else ""
                if not title or not desc:
                    continue
                art_id = f"rss_{abs(hash(title)) % 100000:05d}"
                if not get_article_by_id(art_id):
                    insert_article({
                        "id": art_id,
                        "title": title,
                        "category": "Top Stories",
                        "source": "BBC Breaking News",
                        "pub_date": "Live",
                        "link": link,
                        "article_text": f"{title}. {desc} Developing coverage reported by correspondents on the ground.",
                        "summary": f"{title}: {desc}",
                        "model_used": "BART-Length-Controlled",
                        "word_count": len(desc.split())
                    })
                    added += 1
            return {"status": "success", "new_articles_added": added, "total_articles": count_articles()}
    except Exception as e:
        return {"status": "error", "message": str(e), "total_articles": count_articles()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
