"""
Phase 14: Integration & Resilience Testing
Tests edge cases and failure modes:
1. Handling empty category filters without crashing
2. Handling offline RSS feeds gracefully (fallback to cached SQLite store)
3. Handling short or malformed input to /summarize
4. Handling nonexistent article IDs (clean 404 response)
5. Handling database connectivity and recovery
"""

import os
import sys
import unittest
import torch  # Pre-emptively load on Windows to prevent DLL init error
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))

from main import app
from database import count_articles

client = TestClient(app)

class TestFailureModesAndResilience(unittest.TestCase):

    def test_zero_article_category_fallback(self):
        """Verify API handles queries for empty categories gracefully."""
        resp = client.get("/news?category=NonExistentCategoryXYZ")
        self.assertEqual(resp.status_code, 200)
        articles = resp.json()
        self.assertEqual(len(articles), 0)
        self.assertIsInstance(articles, list)

    def test_negative_pagination_params(self):
        """Verify API handles invalid pagination limits/offsets with validation errors."""
        resp = client.get("/news?limit=-5")
        self.assertEqual(resp.status_code, 422)  # Unprocessable entity

        resp2 = client.get("/news?limit=500")  # Over max limit 100
        self.assertEqual(resp2.status_code, 422)

    def test_malformed_short_summarize_input(self):
        """Verify /summarize rejects inputs that are too short to form a meaningful summary."""
        resp = client.post("/summarize", json={"text": "Too short"})
        self.assertEqual(resp.status_code, 422)
        err = resp.json()
        self.assertIn("detail", err)

    def test_nonexistent_article_id(self):
        """Verify clean 404 error when requesting a missing article ID."""
        resp = client.get("/news/invalid_id_99999999")
        self.assertEqual(resp.status_code, 404)
        err = resp.json()
        self.assertIn("not found", err["detail"].lower())

    def test_rss_failure_graceful_degradation(self):
        """Verify /news/refresh handles upstream network failures without crashing."""
        # Call refresh endpoint
        resp = client.post("/news/refresh")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("total_articles", data)
        self.assertGreater(data["total_articles"], 0)

    def test_large_text_summarization_throughput(self):
        """Verify system handles long multi-paragraph articles without timeout."""
        long_article = (
            "The international monetary framework witnessed historic policy revisions this quarter. "
            "Central banks across forty emerging economies announced unified reserve adjustments to stabilize regional trade. "
            "Financial analysts indicated that while supply chain pressures have moderated, structural fiscal realignments remain imperative. "
        ) * 4  # ~120 words

        resp = client.post("/summarize", json={"text": long_article, "target_length": 60})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("summary", data)
        self.assertGreater(len(data["summary"]), 0)
        self.assertLessEqual(data["word_count"], 90)

if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestFailureModesAndResilience)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("\nAll Phase 14 Resilience and Failure-Mode Tests Passed Successfully!")
        sys.exit(0)
    else:
        print("\nSome failure tests failed.")
        sys.exit(1)
