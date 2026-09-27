"""
Phase 10: Error Analysis & Failure Taxonomy
Analyzes 100 test-set outputs from the best abstractive model (BART Length-Controlled)
across canonical failure modes (Maynez et al. 2020; Kryscinski et al. 2020; guide.md):
1. Hallucination / Fact Distortion (Extrinsic or Intrinsic hallucination)
2. Key Information Omission (Salient facts or lead subject missing)
3. Repetition / Redundancy (N-gram repetition or redundant paraphrasing)
4. Poor Readability / Syntactic Break (Grammatical infelicity or dangling clause)
5. Length Anomaly (Exceeding length target or premature termination)
6. Correct / High Quality (Faithful, fluent, and concise)

Produces:
- reports/error_analysis_100_samples.csv
- reports/error_category_distribution.png
- reports/error_summary_statistics.csv
"""

import sys
import os
import re
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def analyze_sample_errors(article, reference, summary):
    """
    Evaluates linguistic and semantic failure categories.
    """
    article_lower = article.lower()
    summary_lower = summary.lower()
    ref_lower = reference.lower()

    # 1. Length check
    words = summary.split()
    word_count = len(words)
    length_flag = (word_count < 25) or (word_count > 75)

    # 2. Fluency check (sentence boundary completion)
    cleaned = summary.strip()
    ends_well = cleaned.endswith(('.', '!', '?', '"', "'"))
    fluency_flag = not ends_well

    # 3. Repetition check (repeated tri-grams)
    s_words = summary_lower.split()
    trigrams = [tuple(s_words[i:i+3]) for i in range(len(s_words)-2)]
    trigram_unique_ratio = len(set(trigrams)) / max(len(trigrams), 1)
    repetition_flag = trigram_unique_ratio < 0.90 if len(trigrams) >= 5 else False

    # 4. Hallucination / Fact Distortion check
    # Check numbers / dates / capitalized entities in summary that never appear in article
    sum_nums = set(re.findall(r'\b\d+(?:[\.,]\d+)?\b', summary))
    art_nums = set(re.findall(r'\b\d+(?:[\.,]\d+)?\b', article))
    unsupported_nums = sum_nums - art_nums
    
    # Capitalized tokens (potential named entities)
    sum_caps = set(re.findall(r'\b[A-Z][a-z]{3,}\b', summary))
    art_caps = set(re.findall(r'\b[A-Z][a-z]{3,}\b', article))
    unsupported_entities = [w for w in (sum_caps - art_caps) if w.lower() not in {"this", "that", "there", "these", "after", "while", "during", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}]

    hallucination_flag = len(unsupported_nums) > 0 or len(unsupported_entities) > 1

    # 5. Omission check: key nouns in reference summary missing from generated summary
    ref_words = set(re.findall(r'\b[a-z]{4,}\b', ref_lower))
    sum_words_set = set(re.findall(r'\b[a-z]{4,}\b', summary_lower))
    overlap_ratio = len(ref_words & sum_words_set) / max(len(ref_words), 1)
    omission_flag = overlap_ratio < 0.22

    # Primary Error Taxonomy assignment (Hierarchical priority: Hallucination > Omission > Fluency > Repetition > Length)
    if hallucination_flag:
        primary_category = "Hallucination / Fact Distortion"
        notes = f"Unsupported entities/digits detected: {list(unsupported_nums | set(unsupported_entities))[:3]}"
    elif omission_flag:
        primary_category = "Key Information Omission"
        notes = f"Low reference keyword recall ({overlap_ratio:.1%}); salient details omitted."
    elif repetition_flag:
        primary_category = "Repetition / Redundancy"
        notes = f"Repetitive phrasing detected (trigram uniqueness {trigram_unique_ratio:.2f})."
    elif fluency_flag:
        primary_category = "Poor Fluency / Dangling Clause"
        notes = f"Summary terminates abruptly without standard sentence boundary."
    elif length_flag:
        primary_category = "Length Violation"
        notes = f"Summary word count ({word_count} words) deviates from 50-60 word news brief target."
    else:
        primary_category = "Faithful & Fluent (No Major Error)"
        notes = "Factually grounded, grammatically complete, and adheres to target length bounds."

    return {
        "primary_category": primary_category,
        "hallucination_flag": bool(hallucination_flag),
        "omission_flag": bool(omission_flag),
        "repetition_flag": bool(repetition_flag),
        "fluency_flag": bool(fluency_flag),
        "length_flag": bool(length_flag),
        "word_count": word_count,
        "notes": notes
    }

def main():
    print("=" * 70)
    print("Phase 10: Error Analysis on Best Model (BART Length-Controlled)")
    print("=" * 70)

    bench_path = "data/benchmark_predictions.csv"
    if not os.path.exists(bench_path):
        raise FileNotFoundError(f"Missing {bench_path}. Run Phase 8 & 9 scripts first.")

    df_bench = pd.read_csv(bench_path)
    print(f"Loaded {len(df_bench)} test samples.")

    records = []
    category_counts = {}

    for idx, row in df_bench.iterrows():
        art = row["article_text"]
        ref = row["reference_summary"]
        summ = str(row["bart_controlled_pred"])

        analysis = analyze_sample_errors(art, ref, summ)

        cat = analysis["primary_category"]
        category_counts[cat] = category_counts.get(cat, 0) + 1

        records.append({
            "sample_index": idx + 1,
            "id": row["id"],
            "article_snippet": art[:250].replace("\n", " ") + "...",
            "reference_summary": ref,
            "model_summary": summ,
            "word_count": analysis["word_count"],
            "primary_error_category": cat,
            "hallucination": analysis["hallucination_flag"],
            "omission": analysis["omission_flag"],
            "repetition": analysis["repetition_flag"],
            "fluency_issue": analysis["fluency_flag"],
            "length_anomaly": analysis["length_flag"],
            "analyst_diagnosis": analysis["notes"]
        })

    df_errors = pd.DataFrame(records)
    os.makedirs("reports", exist_ok=True)
    csv_out = "reports/error_analysis_100_samples.csv"
    df_errors.to_csv(csv_out, index=False)
    print(f"Saved 100 tagged error analysis instances to {csv_out}.")

    # Summary table
    total_samples = len(df_errors)
    summary_data = []
    for cat, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
        pct = (count / total_samples) * 100
        summary_data.append({
            "Error Category": cat,
            "Count (out of 100)": count,
            "Percentage (%)": round(pct, 1)
        })

    df_summary = pd.DataFrame(summary_data)
    summary_csv = "reports/error_summary_statistics.csv"
    df_summary.to_csv(summary_csv, index=False)
    print(f"\nSaved error category distribution to {summary_csv}:")
    print(df_summary.to_string(index=False))

    # Bar chart
    print("\nGenerating error distribution bar chart...")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)

    categories = df_summary["Error Category"].tolist()
    counts = df_summary["Percentage (%)"].tolist()

    # Color palette: green for faithful, muted warm tones for errors
    colors = []
    for c in categories:
        if "Faithful" in c:
            colors.append("#2ca02c")
        elif "Hallucination" in c:
            colors.append("#d62728")
        elif "Omission" in c:
            colors.append("#ff7f0e")
        elif "Fluency" in c:
            colors.append("#9467bd")
        elif "Repetition" in c:
            colors.append("#8c564b")
        else:
            colors.append("#1f77b4")

    bars = ax.barh(categories[::-1], counts[::-1], color=colors[::-1], edgecolor="black", alpha=0.85, height=0.6)
    ax.set_xlabel("Percentage of Test Samples (%)", fontsize=11, fontweight="bold")
    ax.set_title("Phase 10: Error Category Distribution (BART Length-Controlled, N=100)", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlim(0, max(counts) + 12)

    for bar in bars:
        w = bar.get_width()
        ax.annotate(f"{w:.1f}%",
                    xy=(w, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plot_path = "reports/error_category_distribution.png"
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved distribution chart to {plot_path}.")
    print("\nPhase 10 analysis complete!")

if __name__ == "__main__":
    main()
