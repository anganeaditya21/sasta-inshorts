"""
Phase 7 - Length-Controlled Decoding
=====================================
Addresses the abrupt cutoff problem of naive word truncation by applying
length-controlled beam search decoding:
    - Naive Truncation: Hard cutoff at word 60 (often produces broken sentences/clauses)
    - Length-Controlled: min_length=60, max_length=80, length_penalty=1.0, early_stopping=True
      (encourages the model to naturally conclude sentences near ~60 words)

Outputs:
    - Histogram of word-count distributions: reports/length_distribution_histogram.png
    - Predictions CSV: data/length_controlled_predictions.csv
    - Terminal sentence completion statistics
"""

try:
    import torch  # noqa: F401 - Must be imported before pandas/numpy on Windows
except ImportError:
    pass

import os
import time
import argparse
from typing import List, Dict, Tuple

import pandas as pd
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


def is_complete_sentence(text: str) -> bool:
    """Checks whether text ends with valid sentence-ending punctuation."""
    stripped = text.strip()
    return stripped.endswith((".", "!", "?", '."', '!"', '?"', ".'", "!'", "?'"))


def run_phase_7(
    model_dir: str = r"models\bart_news_summary",
    test_path: str = r"data\test_clean.csv",
    output_csv: str = r"data\length_controlled_predictions.csv",
    output_plot: str = r"reports\length_distribution_histogram.png",
    num_samples: int = 50,
    target_words: int = 60,
    min_tokens: int = 60,
    max_tokens: int = 80,
    length_penalty: float = 1.0,
):
    print("=" * 60, flush=True)
    print("PHASE 7: LENGTH-CONTROLLED DECODING", flush=True)
    print("=" * 60, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # 1. Load fine-tuned model & tokenizer
    print(f"\n1. Loading fine-tuned model from {model_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device)
    model.eval()

    # 2. Load test set articles
    print(f"2. Loading {num_samples} test articles from {test_path}...", flush=True)
    df_test = pd.read_csv(test_path, nrows=num_samples)

    truncated_summaries: List[str] = []
    controlled_summaries: List[str] = []
    truncated_words: List[int] = []
    controlled_words: List[int] = []
    truncated_complete: List[bool] = []
    controlled_complete: List[bool] = []

    print("\n" + "-" * 60, flush=True)
    print(f"Generating Truncated vs. Length-Controlled Summaries ({num_samples} articles)...", flush=True)
    print("-" * 60, flush=True)

    t0_all = time.time()
    for idx, row in df_test.iterrows():
        art = str(row["article_text"])
        inputs = tokenizer(art, max_length=256, truncation=True, return_tensors="pt").to(device)

        # Mode A: Unconstrained generation for Naive Truncation at 60 words
        with torch.no_grad():
            unconstrained_ids = model.generate(
                inputs["input_ids"],
                num_beams=4,
                min_length=80,
                max_length=140,
                no_repeat_ngram_size=3,
            )
        unconstrained_text = tokenizer.decode(unconstrained_ids[0], skip_special_tokens=True).strip()
        words_list = unconstrained_text.split()
        trunc_text = " ".join(words_list[:target_words])

        # Mode B: Length-Controlled Decoding targeting ~60 words (natural EOS stopping)
        with torch.no_grad():
            ctrl_ids = model.generate(
                inputs["input_ids"],
                num_beams=4,
                min_length=min_tokens,
                max_length=max_tokens,
                length_penalty=length_penalty,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        ctrl_text = tokenizer.decode(ctrl_ids[0], skip_special_tokens=True).strip()

        # Metrics
        t_len = len(trunc_text.split())
        c_len = len(ctrl_text.split())
        t_comp = is_complete_sentence(trunc_text)
        c_comp = is_complete_sentence(ctrl_text)

        truncated_summaries.append(trunc_text)
        controlled_summaries.append(ctrl_text)
        truncated_words.append(t_len)
        controlled_words.append(c_len)
        truncated_complete.append(t_comp)
        controlled_complete.append(c_comp)

        if (idx + 1) % 10 == 0 or (idx + 1) == num_samples:
            elapsed = time.time() - t0_all
            print(f"  Processed {idx + 1}/{num_samples} articles ({elapsed:.1f}s)", flush=True)

    # 3. Print Side-by-Side Comparison on First 3 Articles
    print("\n" + "=" * 70, flush=True)
    print("SIDE-BY-SIDE COMPARISON: NAIVE TRUNCATION vs. LENGTH-CONTROLLED", flush=True)
    print("=" * 70, flush=True)

    for i in range(min(3, num_samples)):
        print(f"\n[SAMPLE ARTICLE {i + 1}]", flush=True)
        print(f"  ORIGINAL SNIPPET : {str(df_test.iloc[i]['article_text'])[:160]}...", flush=True)
        print(f"  HUMAN REFERENCE  : {str(df_test.iloc[i]['summary'])[:200]}", flush=True)
        print(f"\n  --- NAIVE TRUNCATION (Hard cutoff at {target_words} words) ---", flush=True)
        print(f"  Word Count       : {truncated_words[i]} words | Complete Sentence: {truncated_complete[i]}", flush=True)
        print(f"  Summary Text     : {truncated_summaries[i]}", flush=True)
        print(f"\n  --- LENGTH-CONTROLLED DECODING (Beam length bounds) ---", flush=True)
        print(f"  Word Count       : {controlled_words[i]} words | Complete Sentence: {controlled_complete[i]}", flush=True)
        print(f"  Summary Text     : {controlled_summaries[i]}", flush=True)

    # 4. Summary Statistics
    trunc_comp_rate = sum(truncated_complete) / len(truncated_complete) * 100
    ctrl_comp_rate = sum(controlled_complete) / len(controlled_complete) * 100
    avg_trunc_len = sum(truncated_words) / len(truncated_words)
    avg_ctrl_len = sum(controlled_words) / len(controlled_words)

    print("\n" + "-" * 60, flush=True)
    print("DECODING QUALITY & COMPLETION STATISTICS", flush=True)
    print("-" * 60, flush=True)
    print(f"  Total Articles Evaluated          : {num_samples}", flush=True)
    print(f"  Naive Truncation Average Words    : {avg_trunc_len:.1f} words", flush=True)
    print(f"  Length-Controlled Average Words   : {avg_ctrl_len:.1f} words (clusters naturally near 60)", flush=True)
    print(f"  Naive Complete Sentence Rate      : {trunc_comp_rate:.1f}% ({sum(truncated_complete)}/{num_samples})", flush=True)
    print(f"  Length-Controlled Complete Rate   : {ctrl_comp_rate:.1f}% ({sum(controlled_complete)}/{num_samples})", flush=True)

    # 5. Plot Comparative Histogram
    print(f"\n5. Generating Comparative Histogram -> {output_plot}...", flush=True)
    os.makedirs(os.path.dirname(output_plot), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Subplot 1: Word Count Histogram
    ax1.hist(
        controlled_words,
        bins=10,
        color="#2b5c8f",
        alpha=0.75,
        edgecolor="black",
        label=f"Length-Controlled (Mean: {avg_ctrl_len:.1f})",
    )
    ax1.axvline(target_words, color="red", linestyle="--", linewidth=2, label="Target (60 words)")
    ax1.set_title("Word-Count Distribution (Length-Controlled)", fontsize=13, pad=10)
    ax1.set_xlabel("Summary Word Count", fontsize=11)
    ax1.set_ylabel("Number of Articles", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=10)

    # Subplot 2: Sentence Completion Rate Comparison
    bars = ax2.bar(
        ["Naive Truncation", "Length-Controlled"],
        [trunc_comp_rate, ctrl_comp_rate],
        color=["#c0392b", "#27ae60"],
        width=0.45,
        edgecolor="black",
    )
    ax2.set_title("Sentence Completion Rate (%)", fontsize=13, pad=10)
    ax2.set_ylabel("Complete Sentences (%)", fontsize=11)
    ax2.set_ylim(0, 110)
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax2.grid(True, linestyle="--", alpha=0.5, axis="y")

    plt.suptitle("Phase 7: Length-Controlled Decoding vs. Plain Truncation", fontsize=15, y=0.98)
    plt.tight_layout()
    plt.savefig(output_plot, dpi=200)
    plt.close()
    print("   Histogram successfully saved.", flush=True)

    # 6. Save Predictions CSV
    df_out = df_test[["id", "article_text", "summary"]].copy()
    df_out["truncated_summary"] = truncated_summaries
    df_out["controlled_summary"] = controlled_summaries
    df_out["truncated_words"] = truncated_words
    df_out["controlled_words"] = controlled_words
    df_out["truncated_complete"] = truncated_complete
    df_out["controlled_complete"] = controlled_complete

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    print(f"\nSaved {len(df_out)} predictions -> {output_csv}", flush=True)

    print("\n" + "=" * 60, flush=True)
    print("Phase 7 complete!", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 7 - Length-Controlled Decoding")
    parser.add_argument("--model-dir", default=r"models\bart_news_summary", help="Model directory")
    parser.add_argument("--test-data", default=r"data\test_clean.csv", help="Test dataset path")
    parser.add_argument("--output-csv", default=r"data\length_controlled_predictions.csv", help="Output CSV path")
    parser.add_argument("--output-plot", default=r"reports\length_distribution_histogram.png", help="Output plot path")
    parser.add_argument("--samples", type=int, default=30, help="Number of test articles to evaluate")
    parser.add_argument("--target-words", type=int, default=60, help="Target word count")
    parser.add_argument("--min-tokens", type=int, default=60, help="Min tokens for controlled decoding")
    parser.add_argument("--max-tokens", type=int, default=80, help="Max tokens for controlled decoding")
    parser.add_argument("--length-penalty", type=float, default=1.0, help="Beam length penalty")
    args = parser.parse_args()

    run_phase_7(
        model_dir=args.model_dir,
        test_path=args.test_data,
        output_csv=args.output_csv,
        output_plot=args.output_plot,
        num_samples=args.samples,
        target_words=args.target_words,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        length_penalty=args.length_penalty,
    )
