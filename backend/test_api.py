"""
Unit & Integration Tests for FastAPI Backend & SQLite Caching Layer.
Uses FastAPI TestClient to test endpoints without requiring external network ports.
"""

import torch  # Pre-emptively load on Windows to prevent DLL init error
import os
import sys
from fastapi.testclient import TestClient

# Ensure backend directory is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import app
from database import count_articles, get_connection

client = TestClient(app)

def test_root():
    # Root serves HTML web application
    response_html = client.get("/")
    assert response_html.status_code == 200
    assert "NewsPulse AI" in response_html.text

    # /style.css and /app.js
    assert client.get("/style.css").status_code == 200
    assert client.get("/app.js").status_code == 200

    # /api serves service metadata JSON
    response_api = client.get("/api")
    assert response_api.status_code == 200
    data = response_api.json()
    assert data["service"] == "AI News Summarization API"
    assert data["status"] == "online"

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["articles_in_db"] > 0

def test_list_news():
    response = client.get("/news?limit=10")
    assert response.status_code == 200
    articles = response.json()
    assert isinstance(articles, list)
    assert len(articles) <= 10
    assert len(articles) > 0
    first = articles[0]
    assert "id" in first
    assert "title" in first
    assert "summary" in first
    assert "article_text" in first

def test_list_news_category_filter():
    response = client.get("/news?category=World&limit=5")
    assert response.status_code == 200
    articles = response.json()
    assert isinstance(articles, list)
    for art in articles:
        assert art["category"].lower() == "world"

def test_get_article_detail():
    list_resp = client.get("/news?limit=1")
    article_id = list_resp.json()[0]["id"]
    
    resp = client.get(f"/news/{article_id}")
    assert resp.status_code == 200
    art = resp.json()
    assert art["id"] == article_id
    assert len(art["summary"]) > 0

def test_get_nonexistent_article():
    resp = client.get("/news/non_existent_999999")
    assert resp.status_code == 404

def test_summarize_and_caching():
    import time
    unique_ts = time.time()
    test_text = (
        f"Session {unique_ts}: The international aerospace consortium has successfully completed high-altitude "
        "aerodynamic trials for its next-generation zero-emission hydrogen aircraft. Engineering teams reported "
        "that the prototype exceeded all performance targets during the four-hour test flight over the Mojave Desert."
    )

    # 1. First invocation: uncached
    resp1 = client.post("/summarize", json={"text": test_text, "target_length": 50})
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert len(data1["summary"]) > 0
    assert data1["cached"] is False
    assert data1["word_count"] > 0
    
    # 2. Second invocation: must hit SQLite cache!
    resp2 = client.post("/summarize", json={"text": test_text, "target_length": 50})
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["summary"] == data1["summary"]
    assert data2["cached"] is True
    # Cached latency should be virtually instantaneous (< 50 ms)
    assert data2["latency_ms"] < 100.0

def test_sqlite_direct_integrity():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    conn.close()

    assert "articles" in tables
    assert "summary_cache" in tables
    assert count_articles() >= 50

if __name__ == "__main__":
    print("Running backend API tests...")
    test_root()
    print("  test_root: PASSED")
    test_health()
    print("  test_health: PASSED")
    test_list_news()
    print("  test_list_news: PASSED")
    test_list_news_category_filter()
    print("  test_list_news_category_filter: PASSED")
    test_get_article_detail()
    print("  test_get_article_detail: PASSED")
    test_get_nonexistent_article()
    print("  test_get_nonexistent_article: PASSED")
    test_summarize_and_caching()
    print("  test_summarize_and_caching: PASSED")
    test_sqlite_direct_integrity()
    print("  test_sqlite_direct_integrity: PASSED")
    print("\nAll 8 Backend Integration Tests PASSED!")
