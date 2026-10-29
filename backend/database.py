"""
Database Layer: SQLite persistence and caching for News Summarization Service.
Ensures articles and custom summaries are stored and never re-computed redundantly.
"""

import sqlite3
import os
import hashlib
from typing import List, Dict, Optional, Any

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "news_cache.db")

def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    
    # 1. Main articles table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS articles (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        category TEXT NOT NULL,
        source TEXT NOT NULL,
        pub_date TEXT,
        link TEXT,
        article_text TEXT NOT NULL,
        summary TEXT NOT NULL,
        model_used TEXT NOT NULL,
        word_count INTEGER,
        region TEXT DEFAULT 'global',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Migration: add region column if table existed previously without it
    try:
        cursor.execute("ALTER TABLE articles ADD COLUMN region TEXT DEFAULT 'global';")
    except sqlite3.OperationalError:
        pass

    # 2. Custom on-the-fly summary cache
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS summary_cache (
        text_hash TEXT PRIMARY KEY,
        article_text TEXT NOT NULL,
        summary TEXT NOT NULL,
        model_used TEXT NOT NULL,
        word_count INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    conn.commit()
    conn.close()

def hash_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()

def insert_article(article_data: Dict[str, Any]) -> bool:
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
        INSERT OR REPLACE INTO articles 
        (id, title, category, source, pub_date, link, article_text, summary, model_used, word_count, region)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            article_data["id"],
            article_data["title"],
            article_data.get("category", "General"),
            article_data.get("source", "News Feed"),
            article_data.get("pub_date", ""),
            article_data.get("link", ""),
            article_data["article_text"],
            article_data["summary"],
            article_data.get("model_used", "BART-Length-Controlled"),
            article_data.get("word_count", len(article_data["summary"].split())),
            article_data.get("region", "global")
        ))
        conn.commit()
        return True
    finally:
        conn.close()

def get_all_articles(category: Optional[str] = None, region: Optional[str] = None, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    try:
        conditions = []
        params = []
        if category and category.lower() != "all":
            conditions.append("LOWER(category) = LOWER(?)")
            params.append(category)
        if region and region.lower() != "all":
            conditions.append("LOWER(region) = LOWER(?)")
            params.append(region)
        
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"SELECT * FROM articles {where_clause} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        
        cursor.execute(query, tuple(params))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()

def get_article_by_id(article_id: str) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT * FROM articles WHERE id = ?", (article_id,))
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

def count_articles(region: Optional[str] = None) -> int:
    conn = get_connection()
    cursor = conn.cursor()
    try:
        if region and region.lower() != "all":
            cursor.execute("SELECT COUNT(*) FROM articles WHERE LOWER(region) = LOWER(?)", (region,))
        else:
            cursor.execute("SELECT COUNT(*) FROM articles")
        return cursor.fetchone()[0]
    finally:
        conn.close()

def get_cached_summary(text: str) -> Optional[Dict[str, Any]]:
    h = hash_text(text)
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT * FROM summary_cache WHERE text_hash = ?", (h,))
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

def save_cached_summary(text: str, summary: str, model_used: str = "BART-Length-Controlled"):
    h = hash_text(text)
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
        INSERT OR REPLACE INTO summary_cache (text_hash, article_text, summary, model_used, word_count)
        VALUES (?, ?, ?, ?, ?)
        """, (h, text, summary, model_used, len(summary.split())))
        conn.commit()
    finally:
        conn.close()
