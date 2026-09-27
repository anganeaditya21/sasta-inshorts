"""
Phase 4 - Feature-Weighted Extractive Summariser
=================================================
Implements the keyword-scoring approach from:
    Malhotra & Dixit (2013), "A Survey on Text Summarization Techniques"
    Journal of Global Research in Computer Science, 4(6), 20-23.

Five scoring features (each normalised to [0, 1] per article):
    1. Title-word overlap          - sentence shares words with the headline
    2. Named-entity density        - PERSON / ORG / GPE / proper nouns (NER via POS tagging)
    3. Noun / thematic-term score  - top-K most frequent non-stop nouns in article
    4. Temporal / numeral density  - dates, days, times and numbers/statistics
    5. Position score              - first sentence gets 1.0, remainder decay linearly

Scores are combined as a weighted average. A greedy MMR-style cosine redundancy
filter then removes near-duplicate sentences before assembling the summary.

Usage (standalone):
    python scripts/extractive_summarizer.py          # smoke-test on 5 articles
    python scripts/extractive_summarizer.py --all    # run on full test set
"""

try:
    import torch  # noqa: F401 - Must be imported before pandas/numpy on Windows to prevent DLL init error (c10.dll WinError 1114)
except ImportError:
    pass

import os
import re
import math
import time
import argparse
import warnings
from collections import Counter
from typing import List, Tuple, Optional
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

warnings.filterwarnings("ignore")

# -- NLTK data guard ---------------------------------------------------------
_NLTK_PACKAGES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ("corpora/stopwords", "stopwords"),
]
for _path, _pkg in _NLTK_PACKAGES:
    try:
        nltk.data.find(_path)
    except (LookupError, OSError):
        nltk.download(_pkg, quiet=True)

_STOPWORDS = set(stopwords.words("english"))

# Weights for the five features (must sum to 1.0)
WEIGHTS = {
    "title":    0.25,
    "ner":      0.25,
    "thematic": 0.20,
    "temporal": 0.15,
    "position": 0.15,
}

# Regex: catch plain numbers, percentages, and temporal keywords
_NUM_RE = re.compile(
    r"\b(\d+[\.,]?\d*%?|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
    r"|January|February|March|April|May|June|July|August|September|October|November"
    r"|December|today|yesterday|tomorrow|annual|weekly|monthly|daily|quarterly"
    r"|million|billion|trillion)\b",
    re.IGNORECASE,
)

# Cosine similarity threshold above which a candidate is considered redundant
_REDUNDANCY_THRESHOLD = 0.60


# -- Helpers ------------------------------------------------------------------

def _tokenize_words(text: str) -> List[str]:
    return [w.lower() for w in word_tokenize(text) if w.isalpha()]


def _content_words(text: str) -> List[str]:
    return [w for w in _tokenize_words(text) if w not in _STOPWORDS and len(w) > 2]


def _tfidf_top_nouns(article_sents: List[str], top_k: int = 15) -> set:
    """Return top-K non-stop words by TF in the whole article."""
    all_words: List[str] = []
    for s in article_sents:
        all_words.extend(_content_words(s))
    freq = Counter(all_words)
    return {w for w, _ in freq.most_common(top_k)}


def _ner_count(sentence: str) -> int:
    """
    Count named-entity / proper-noun tokens via NLTK pos_tag.
    In Malhotra & Dixit (2013), named entities in news text are represented
    by Proper Nouns (NNP, NNPS) such as people, organizations, and locations.
    """
    tokens = word_tokenize(sentence)
    pos_tagged = nltk.pos_tag(tokens)
    return sum(1 for _, t in pos_tagged if t in ("NNP", "NNPS"))


def _cosine_sim(a: str, b: str) -> float:
    """Bag-of-words cosine similarity between two strings."""
    va = Counter(_content_words(a))
    vb = Counter(_content_words(b))
    dot = sum(va[w] * vb[w] for w in va if w in vb)
    mag_a = math.sqrt(sum(v * v for v in va.values()))
    mag_b = math.sqrt(sum(v * v for v in vb.values()))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def _normalise(values: List[float]) -> List[float]:
    """Min-max normalise a list to [0, 1]."""
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


# -- Core scorer --------------------------------------------------------------

def _score_sentences(
    sentences: List[str],
    title: Optional[str] = None,
) -> List[float]:
    """
    Return a combined weighted score for each sentence.

    Parameters
    ----------
    sentences : list of sentence strings from the article
    title     : optional headline string
    """
    n = len(sentences)
    if n == 0:
        return []

    title_words = set(_content_words(title)) if title else set()

    # Pre-tokenize all sentences and batch POS tag
    sents_tokens = [word_tokenize(sent) for sent in sentences]
    batch_tags = nltk.pos_tag_sents(sents_tokens)

    # Content words and thematic terms
    sents_content = [
        [w.lower() for w in toks if w.isalpha() and w.lower() not in _STOPWORDS and len(w) > 2]
        for toks in sents_tokens
    ]
    all_content = [w for sc in sents_content for w in sc]
    thematic_terms = {w for w, _ in Counter(all_content).most_common(15)}

    raw: dict = {k: [] for k in WEIGHTS}

    for i, sent in enumerate(sentences):
        words = sents_content[i]
        word_set = set(words)
        n_words = max(len(words), 1)

        # 1. Title-word overlap (Jaccard-style fraction)
        overlap = len(word_set & title_words) / max(len(title_words), 1)
        raw["title"].append(overlap)

        # 2. Named-entity density (Proper Nouns NNP/NNPS per sentence tokens)
        ner_cnt = sum(1 for _, t in batch_tags[i] if t in ("NNP", "NNPS"))
        raw["ner"].append(ner_cnt / n_words)

        # 3. Thematic-term density (top-K article nouns / sentence tokens)
        thematic_hits = len(word_set & thematic_terms)
        raw["thematic"].append(thematic_hits / n_words)

        # 4. Temporal / numeral density
        num_hits = len(_NUM_RE.findall(sent))
        raw["temporal"].append(num_hits / n_words)

        # 5. Position score - first sentence is the most important
        pos_score = 1.0 if i == 0 else max(0.0, 1.0 - (i / n))
        raw["position"].append(pos_score)

    # Normalise each feature column independently to [0, 1]
    norm = {k: _normalise(v) for k, v in raw.items()}

    # Combine with fixed weights
    scores: List[float] = []
    for i in range(n):
        combined = sum(WEIGHTS[k] * norm[k][i] for k in WEIGHTS)
        scores.append(combined)

    return scores


# -- MMR redundancy filter ----------------------------------------------------

def _mmr_select(
    sentences: List[str],
    scores: List[float],
    max_sents: int,
) -> List[Tuple[int, str]]:
    """
    Greedy MMR-style selection: picks the highest-scoring sentence not too
    similar (cosine >= threshold) to any already chosen sentence.

    Returns list of (original_index, sentence) sorted by position.
    """
    ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    selected: List[Tuple[int, str]] = []

    for idx in ranked:
        if len(selected) >= max_sents:
            break
        candidate = sentences[idx]
        too_similar = any(
            _cosine_sim(candidate, sel_sent) >= _REDUNDANCY_THRESHOLD
            for _, sel_sent in selected
        )
        if not too_similar:
            selected.append((idx, candidate))

    # Restore original reading order
    selected.sort(key=lambda x: x[0])
    return selected


# -- Public API ---------------------------------------------------------------

def summarise(
    article: str,
    title: Optional[str] = None,
    max_sents: int = 3,
) -> str:
    """
    Extractively summarise *article* using feature-weighted sentence scoring.

    Parameters
    ----------
    article   : raw article text
    title     : article headline (optional but recommended)
    max_sents : number of sentences to include in summary

    Returns
    -------
    Summary string (selected sentences joined by a single space).
    """
    sentences = sent_tokenize(str(article))
    if len(sentences) <= max_sents:
        return " ".join(sentences)

    scores = _score_sentences(sentences, title=title)
    selected = _mmr_select(sentences, scores, max_sents=max_sents)
    return " ".join(s for _, s in selected)


# -- Multiprocessing worker ---------------------------------------------------

def _summarise_worker_chunk(chunk: List[Tuple[int, str, Optional[str], int]]) -> List[Tuple[int, str]]:
    """Worker to process a list of (index, article_text, title, max_sents)."""
    results = []
    for idx, text, title, max_sents in chunk:
        pred = summarise(text, title=title, max_sents=max_sents)
        results.append((idx, pred))
    return results


# -- Batch runner -------------------------------------------------------------

def run_phase_4(
    data_path: str = r"data\test_clean.csv",
    output_path: str = r"data\extractive_predictions.csv",
    n_demo: int = 5,
    run_all: bool = False,
    max_sents: int = 3,
    num_workers: Optional[int] = None,
):
    print("=" * 60, flush=True)
    print("PHASE 4: BASELINE EXTRACTIVE SUMMARISER", flush=True)
    print("Method: Feature-Weighted (Malhotra & Dixit, 2013)", flush=True)
    print("=" * 60, flush=True)

    df = pd.read_csv(data_path)
    print(f"\nDataset: {data_path}  ({len(df):,} rows)", flush=True)

    # -- Demo on first n_demo articles ----------------------------------------
    print(f"\n{'-'*60}", flush=True)
    print(f"DEMO: Feature-Weighted Extractive on {n_demo} Articles", flush=True)
    print(f"{'-'*60}", flush=True)

    t0_demo = time.time()
    for i, row in df.head(n_demo).iterrows():
        article = str(row["article_text"])
        pred_summary = summarise(article, title=None, max_sents=max_sents)
        ref_summary = str(row["summary"])

        print(f"\n[Article {i + 1}]")
        print(f"  ARTICLE (first 200 chars): {article[:200].strip()}...")
        print(f"  REFERENCE : {ref_summary.strip()[:300]}")
        print(f"  EXTRACTIVE: {pred_summary.strip()[:300]}")
    print(f"\nDemo completed in {time.time() - t0_demo:.2f}s", flush=True)

    # -- Optionally run on the full test set ----------------------------------
    if run_all:
        print(f"\n{'-'*60}", flush=True)
        print(f"Running on full test set ({len(df):,} rows)...", flush=True)
        print(f"{'-'*60}", flush=True)

        t0_all = time.time()
        workers = num_workers or min(8, os.cpu_count() or 4)
        print(f"Utilizing {workers} parallel worker processes...", flush=True)

        items = [
            (idx, str(row["article_text"]), None, max_sents)
            for idx, (_, row) in enumerate(df.iterrows())
        ]

        # Chunk items for efficient parallel distribution
        chunk_size = max(50, len(items) // (workers * 8))
        chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]

        preds = [None] * len(df)
        completed = 0

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_summarise_worker_chunk, chunk) for chunk in chunks]
            for future in futures:
                chunk_res = future.result()
                for idx, pred in chunk_res:
                    preds[idx] = pred
                completed += len(chunk_res)
                if completed % 1000 < len(chunk_res) or completed == len(df):
                    elapsed = time.time() - t0_all
                    rate = completed / max(elapsed, 0.01)
                    print(f"  Processed {completed:,} / {len(df):,} ({rate:.1f} articles/s, elapsed: {elapsed:.1f}s)", flush=True)

        df["extractive_pred"] = preds
        out_df = df[["id", "article_text", "summary", "extractive_pred"]]
        out_df.to_csv(output_path, index=False)
        total_time = time.time() - t0_all
        print(f"\nSaved {len(out_df):,} predictions -> {output_path} in {total_time:.1f}s", flush=True)

    print("\n" + "=" * 60, flush=True)
    print("Phase 4 complete!", flush=True)
    print("=" * 60, flush=True)


# -- CLI -----------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 4 - Extractive Summariser")
    parser.add_argument(
        "--all", action="store_true",
        help="Run on the full test set and save predictions CSV"
    )
    parser.add_argument(
        "--max-sents", type=int, default=3,
        help="Number of sentences per summary (default: 3)"
    )
    parser.add_argument(
        "--data", default=r"data\test_clean.csv",
        help="Path to the test CSV file"
    )
    parser.add_argument(
        "--output", default=r"data\extractive_predictions.csv",
        help="Output predictions CSV path"
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Number of worker processes for --all (default: auto)"
    )
    args = parser.parse_args()

    run_phase_4(
        data_path=args.data,
        output_path=args.output,
        n_demo=5,
        run_all=args.all,
        max_sents=args.max_sents,
        num_workers=args.workers,
    )
