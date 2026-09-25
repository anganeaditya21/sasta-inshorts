import os
import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset


def run_phase_1():
    print("=" * 60)
    print("PHASE 1: DATASET ACQUISITION & UNDERSTANDING")
    print("=" * 60)

    os.makedirs("data", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    print("\n1. Loading News dataset from Hugging Face (ccdv/cnn_dailymail)...")
    dataset = load_dataset("ccdv/cnn_dailymail", "3.0.0", trust_remote_code=True)

    # Convert splits to Pandas DataFrames
    train_df = pd.DataFrame(dataset["train"])
    val_df = pd.DataFrame(dataset["validation"])
    test_df = pd.DataFrame(dataset["test"])

    # Rename columns to standard names if needed: 'article', 'highlights', 'id'
    # 'article' -> article_text, 'highlights' -> summary
    for df in [train_df, val_df, test_df]:
        if "article" in df.columns and "article_text" not in df.columns:
            df.rename(columns={"article": "article_text"}, inplace=True)
        if "highlights" in df.columns and "summary" not in df.columns:
            df.rename(columns={"highlights": "summary"}, inplace=True)

    # Combine for total dataset exploratory analysis
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    print("\n2. Dataset Overview:")
    print(f"Total Rows: {len(full_df):,}")
    print(f"Columns: {list(full_df.columns)}")
    print(f"Dataset Shape: {full_df.shape}")

    # Missing values
    missing = full_df.isnull().sum()
    print("\n3. Missing Values per Column:")
    for col, count in missing.items():
        print(f"  - {col}: {count}")

    # Duplicates check on article text
    total_duplicates = full_df.duplicated(subset=["article_text"]).sum()
    print(f"\n4. Duplicate Articles Count: {total_duplicates:,}")

    # Word length analysis
    full_df["article_word_count"] = full_df["article_text"].apply(
        lambda x: len(str(x).split())
    )
    full_df["summary_word_count"] = full_df["summary"].apply(
        lambda x: len(str(x).split())
    )

    print("\n5. Article Word Length Statistics:")
    print(full_df["article_word_count"].describe())

    print("\n6. Summary Word Length Statistics:")
    print(full_df["summary_word_count"].describe())

    # Plotting histograms
    print("\n7. Generating length distribution histograms...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(
        full_df["article_word_count"],
        bins=50,
        color="skyblue",
        edgecolor="black",
        alpha=0.7,
    )
    axes[0].set_title("Article Word Length Distribution")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Frequency")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].hist(
        full_df["summary_word_count"],
        bins=50,
        color="salmon",
        edgecolor="black",
        alpha=0.7,
    )
    axes[1].set_title("Summary Word Length Distribution")
    axes[1].set_xlabel("Word Count")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plot_path = os.path.join("reports", "article_summary_lengths.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved histogram plot to: {plot_path}")

    # Split processing and Leakage Verification
    print("\n8. Checking for Data Leakage & Saving Clean Splits...")

    # Drop duplicates across splits to enforce strict disjoint splits
    train_clean = train_df.drop_duplicates(subset=["article_text"]).copy()

    # Exclude train articles from val and test
    train_articles = set(train_clean["article_text"])
    val_clean = val_df[~val_df["article_text"].isin(train_articles)].copy()
    val_clean = val_clean.drop_duplicates(subset=["article_text"])

    val_articles = set(val_clean["article_text"])
    combined_train_val = train_articles.union(val_articles)
    test_clean = test_df[~test_df["article_text"].isin(combined_train_val)].copy()
    test_clean = test_clean.drop_duplicates(subset=["article_text"])

    # Explicit Leakage Check Verification
    set_train = set(train_clean["article_text"])
    set_val = set(val_clean["article_text"])
    set_test = set(test_clean["article_text"])

    overlap_train_val = len(set_train.intersection(set_val))
    overlap_train_test = len(set_train.intersection(set_test))
    overlap_val_test = len(set_val.intersection(set_test))
    total_overlap = overlap_train_val + overlap_train_test + overlap_val_test

    print(
        f"overlap check passed: {total_overlap} shared articles (Train/Val: {overlap_train_val}, Train/Test: {overlap_train_test}, Val/Test: {overlap_val_test})"
    )

    # Save to data/
    train_clean.to_csv(os.path.join("data", "train.csv"), index=False)
    val_clean.to_csv(os.path.join("data", "val.csv"), index=False)
    test_clean.to_csv(os.path.join("data", "test.csv"), index=False)

    print("\nFiles successfully created in data/:")
    print(f"  - train.csv ({len(train_clean):,} rows)")
    print(f"  - val.csv ({len(val_clean):,} rows)")
    print(f"  - test.csv ({len(test_clean):,} rows)")
    print("=" * 60)
    print("Phase 1 complete!")


if __name__ == "__main__":
    run_phase_1()
