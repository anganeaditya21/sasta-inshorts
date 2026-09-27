import os
import html
import re
import pandas as pd


def clean_text_series(series: pd.Series, is_summary: bool = False) -> pd.Series:
    """
    Fast vectorized string cleaning for Pandas Series.
    """
    # 1. Unescape HTML entities
    s = series.astype(str).apply(html.unescape)

    # 2. Remove HTML tags
    s = s.str.replace(r"<[^>]+>", " ", regex=True)

    # 3. Remove web URLs
    s = s.str.replace(r"https?://\S+|www\.\S+", " ", regex=True)

    # 4. Strip news agency / location datelines (e.g., '(CNN) --')
    if not is_summary:
        s = s.str.replace(
            r"^(?:[A-Za-z0-9\s,.-]+\(CNN\)|^\(CNN\))\s*--\s*", "", regex=True
        )

    # 5. Fix floating punctuation spacing
    s = s.str.replace(r"\s+([.,!?])", r"\1", regex=True)

    # 6. Normalize extra whitespace
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()

    return s


def run_phase_2(
    min_article_words: int = 50,
    max_article_words: int = 2000,
    min_summary_words: int = 5,
    max_summary_words: int = 250,
):
    print("=" * 60, flush=True)
    print("PHASE 2: DATA CLEANING & OUTLIER FILTERING", flush=True)
    print("=" * 60, flush=True)

    data_dir = "data"
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)

    splits = ["train", "val", "test"]

    for split in splits:
        input_path = os.path.join(data_dir, f"{split}.csv")
        output_path = os.path.join(data_dir, f"{split}_clean.csv")

        print(f"\nProcessing split: {split.upper()} ({input_path})...", flush=True)
        if not os.path.exists(input_path):
            print(f"Error: {input_path} not found. Run Phase 1 first.", flush=True)
            return

        df = pd.read_csv(input_path)
        initial_count = len(df)
        print(f"  Initial row count: {initial_count:,}", flush=True)

        print("  Applying fast vectorized text cleaning...", flush=True)
        df["article_text"] = clean_text_series(df["article_text"], is_summary=False)
        df["summary"] = clean_text_series(df["summary"], is_summary=True)

        # Drop empty strings
        df = df[(df["article_text"] != "") & (df["summary"] != "")].copy()

        # Word length counts
        df["article_word_count"] = df["article_text"].apply(lambda x: len(x.split()))
        df["summary_word_count"] = df["summary"].apply(lambda x: len(x.split()))

        # Filter by word length boundaries
        filtered_df = df[
            (df["article_word_count"] >= min_article_words)
            & (df["article_word_count"] <= max_article_words)
            & (df["summary_word_count"] >= min_summary_words)
            & (df["summary_word_count"] <= max_summary_words)
        ].copy()

        final_count = len(filtered_df)
        retained_pct = (final_count / initial_count) * 100
        print(
            f"  Filtered row count: {final_count:,} ({retained_pct:.2f}% retained)",
            flush=True,
        )

        # Save cleaned split
        filtered_df.to_csv(output_path, index=False)
        print(f"  Saved clean file to: {output_path}", flush=True)

    # Display Before/After samples
    print("\n" + "=" * 60, flush=True)
    print("BEFORE / AFTER CLEANING SAMPLES (Train Split)", flush=True)
    print("=" * 60, flush=True)

    raw_train = pd.read_csv(os.path.join(data_dir, "train.csv"), nrows=3)
    clean_train = pd.read_csv(os.path.join(data_dir, "train_clean.csv"), nrows=3)

    for i in range(min(3, len(raw_train))):
        print(f"\n--- SAMPLE {i+1} ---", flush=True)
        print(
            "[BEFORE ARTICLE]:",
            repr(raw_train["article_text"].iloc[i][:180]),
            flush=True,
        )
        print(
            "[AFTER ARTICLE ]: ",
            repr(clean_train["article_text"].iloc[i][:180]),
            flush=True,
        )
        print(
            "[BEFORE SUMMARY]:",
            repr(raw_train["summary"].iloc[i][:140]),
            flush=True,
        )
        print(
            "[AFTER SUMMARY ]: ",
            repr(clean_train["summary"].iloc[i][:140]),
            flush=True,
        )

    print("\n" + "=" * 60, flush=True)
    print("Phase 2 complete!", flush=True)


if __name__ == "__main__":
    run_phase_2()
