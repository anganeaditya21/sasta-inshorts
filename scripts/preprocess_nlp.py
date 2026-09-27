import torch  # Must be imported before pandas/numpy on Windows to prevent DLL init error (c10.dll WinError 1114)
import os
import pandas as pd
from transformers import AutoTokenizer


def run_phase_3(
    model_name: str = "facebook/bart-base",
    max_input_length: int = 512,
    max_target_length: int = 128,
):
    print("=" * 60, flush=True)
    print("PHASE 3: NLP PREPROCESSING & TOKENIZATION VERIFICATION", flush=True)
    print("=" * 60, flush=True)

    print(f"\n1. Initializing Pretrained Tokenizer ({model_name})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"   Tokenizer Type: {type(tokenizer).__name__}", flush=True)
    print(f"   Vocab Size: {tokenizer.vocab_size:,}", flush=True)

    # Round-Trip Verification on Sample
    print("\n2. Tokenizer Round-Trip Verification:", flush=True)
    sample_article = (
        "Usain Bolt rounded off the world championships Sunday by claiming his third gold in Moscow "
        "as he anchored Jamaica to victory in the men's 4x100m relay."
    )
    sample_summary = "Usain Bolt wins third gold of world championship in Moscow."

    # Encode Article
    art_inputs = tokenizer(
        sample_article,
        max_length=max_input_length,
        padding=False,
        truncation=True,
        return_tensors=None,
    )
    input_ids = art_inputs["input_ids"]
    decoded_article = tokenizer.decode(input_ids, skip_special_tokens=True)

    # Encode Summary
    sum_inputs = tokenizer(
        sample_summary,
        max_length=max_target_length,
        padding=False,
        truncation=True,
        return_tensors=None,
    )
    target_ids = sum_inputs["input_ids"]
    decoded_summary = tokenizer.decode(target_ids, skip_special_tokens=True)

    print(f"\n[ORIGINAL ARTICLE]: {sample_article}")
    print(f"[TOKEN IDs (first 15)]: {input_ids[:15]}...")
    print(f"[TOTAL TOKENS]: {len(input_ids)}")
    print(f"[DECODED ARTICLE ]: {decoded_article}")
    print(f"[MATCH VERIFIED ]: {sample_article.strip() == decoded_article.strip()}")

    print(f"\n[ORIGINAL SUMMARY]: {sample_summary}")
    print(f"[TOKEN IDs ]: {target_ids}")
    print(f"[TOTAL TOKENS]: {len(target_ids)}")
    print(f"[DECODED SUMMARY ]: {decoded_summary}")
    print(f"[MATCH VERIFIED ]: {sample_summary.strip() == decoded_summary.strip()}")

    # Truncation Statistics Inspection
    print("\n3. Inspecting Token Truncation Statistics (5,000 Cleaned Samples):", flush=True)
    data_path = os.path.join("data", "train_clean.csv")
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Run Phase 2 first.", flush=True)
        return

    df_sample = pd.read_csv(data_path, nrows=5000)

    # Token length distributions
    article_tokens = [len(toks) for toks in tokenizer(df_sample["article_text"].tolist(), truncation=False)["input_ids"]]
    summary_tokens = [len(toks) for toks in tokenizer(df_sample["summary"].tolist(), truncation=False)["input_ids"]]

    art_truncated = sum(1 for length in article_tokens if length > max_input_length)
    sum_truncated = sum(1 for length in summary_tokens if length > max_target_length)

    print(f"   Articles Inspected: {len(article_tokens):,}")
    print(f"   Articles exceeding {max_input_length} tokens: {art_truncated:,} ({art_truncated/len(article_tokens)*100:.2f}%)")
    print(f"   Summaries Inspected: {len(summary_tokens):,}")
    print(f"   Summaries exceeding {max_target_length} tokens: {sum_truncated:,} ({sum_truncated/len(summary_tokens)*100:.2f}%)")

    print("\n" + "=" * 60, flush=True)
    print("Phase 3 complete! Tokenization pipeline verified.", flush=True)


if __name__ == "__main__":
    run_phase_3()
