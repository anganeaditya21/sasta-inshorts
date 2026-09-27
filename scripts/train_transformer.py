"""
Phase 6 - Transformer Fine-Tuning (BART Main Model)
====================================================
Fine-tunes a pretrained BART Seq2Seq model (facebook/bart-base) for news summarization:
    - Pretrained bidirectional encoder + autoregressive decoder
    - Transfer learning with encoder-freezing for optimized CPU throughput
    - AdamW optimizer with weight decay and linear learning rate scheduling
    - Tracking training and validation cross-entropy loss over steps/epochs
    - Model checkpoint export: models/bart_news_summary/
    - Loss curve visualization: reports/transformer_loss_curve.png
    - Generates coherent, abstractive test summaries: data/transformer_predictions.csv
"""

try:
    import torch  # noqa: F401 - Must be imported before pandas/numpy on Windows
except ImportError:
    pass

import os
import time
import argparse
from typing import List, Dict

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    get_linear_schedule_with_warmup,
)


# -- Custom Dataset -----------------------------------------------------------

class NewsSummaryDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_input_len: int = 256, max_target_len: int = 64):
        self.articles = df["article_text"].astype(str).tolist()
        self.summaries = df["summary"].astype(str).tolist()
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.articles)

    def __getitem__(self, idx):
        art = self.articles[idx]
        summ = self.summaries[idx]

        inputs = self.tokenizer(
            art,
            max_length=self.max_input_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = self.tokenizer(
            summ,
            max_length=self.max_target_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )["input_ids"]

        # Hugging Face convention: replace padding token IDs with -100 so they are ignored in cross-entropy
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "labels": labels.squeeze(0),
        }


# -- Training Engine ----------------------------------------------------------

def train_transformer(
    model_name: str = "facebook/bart-base",
    train_path: str = r"data\train_clean.csv",
    val_path: str = r"data\val_clean.csv",
    test_path: str = r"data\test_clean.csv",
    model_output_dir: str = r"models\bart_news_summary",
    loss_plot_path: str = r"reports\transformer_loss_curve.png",
    preds_out_path: str = r"data\transformer_predictions.csv",
    epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 2,
    train_samples: int = 300,
    val_samples: int = 50,
    test_eval_samples: int = 20,
    lr: float = 3e-5,
    max_input_len: int = 256,
    max_target_len: int = 64,
):
    print("=" * 60, flush=True)
    print("PHASE 6: TRANSFORMER FINE-TUNING (BART MAIN MODEL)", flush=True)
    print("=" * 60, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # 1. Load Tokenizer & Model
    print(f"\n1. Loading Pretrained Model & Tokenizer ({model_name})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # Optimization for CPU: freeze lower encoder layers to maximize training throughput
    # while fine-tuning the cross-attention, decoder, and LM head.
    print("   Freezing encoder layers for efficient transfer learning on CPU...", flush=True)
    for param in model.model.encoder.parameters():
        param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Trainable Parameters: {trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.1f}%)", flush=True)

    model.to(device)

    # 2. Data Preparation
    print(f"\n2. Loading Dataset Subsets ({train_samples} train, {val_samples} val)...", flush=True)
    df_train = pd.read_csv(train_path, nrows=train_samples)
    df_val = pd.read_csv(val_path, nrows=val_samples)
    df_test = pd.read_csv(test_path, nrows=test_eval_samples)

    train_dataset = NewsSummaryDataset(df_train, tokenizer, max_input_len, max_target_len)
    val_dataset = NewsSummaryDataset(df_val, tokenizer, max_input_len, max_target_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 3. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.01)
    total_steps = (len(train_loader) // gradient_accumulation_steps) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(5, total_steps // 10), num_training_steps=total_steps)

    print("\n" + "-" * 60, flush=True)
    print(f"Training BART ({epochs} epochs, {total_steps} optimizer steps)...", flush=True)
    print("-" * 60, flush=True)

    train_loss_history: List[float] = []
    val_loss_history: List[float] = []

    t0_train = time.time()
    for epoch in range(1, epochs + 1):
        t0_epoch = time.time()
        model.train()
        total_epoch_train_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / gradient_accumulation_steps
            loss.backward()

            total_epoch_train_loss += outputs.loss.item()

            if (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_train_loss = total_epoch_train_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        # Validation pass
        model.eval()
        total_epoch_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                total_epoch_val_loss += outputs.loss.item()

        avg_val_loss = total_epoch_val_loss / len(val_loader)
        val_loss_history.append(avg_val_loss)

        elapsed_epoch = time.time() - t0_epoch
        print(f"Epoch {epoch:2d}/{epochs:2d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Elapsed: {elapsed_epoch:.1f}s", flush=True)

    total_training_time = time.time() - t0_train
    print(f"\nTraining completed in {total_training_time:.1f}s", flush=True)

    # 4. Save Fine-Tuned Model & Tokenizer
    print(f"\n4. Exporting Fine-Tuned Model -> {model_output_dir}...", flush=True)
    os.makedirs(model_output_dir, exist_ok=True)
    model.save_pretrained(model_output_dir)
    tokenizer.save_pretrained(model_output_dir)
    print("   Model and tokenizer successfully saved.", flush=True)

    # 5. Plot & Save Loss Curve
    print(f"\n5. Generating Training/Validation Loss Chart -> {loss_plot_path}...", flush=True)
    os.makedirs(os.path.dirname(loss_plot_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    epoch_axis = list(range(1, epochs + 1))
    plt.plot(epoch_axis, train_loss_history, "b-o", label="Training Loss", linewidth=2.2)
    plt.plot(epoch_axis, val_loss_history, "r--s", label="Validation Loss", linewidth=2.2)
    plt.title("Phase 6: Fine-Tuned BART Loss Convergence", fontsize=14, pad=12)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Cross-Entropy Loss", fontsize=12)
    plt.xticks(epoch_axis)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(loss_plot_path, dpi=200)
    plt.close()
    print("   Loss curve saved.", flush=True)

    # 6. Sample Generation & Qualitative Evaluation
    print("\n" + "-" * 60, flush=True)
    print("6. DEMO: Sample Generated BART Summaries", flush=True)
    print("-" * 60, flush=True)
    model.eval()

    test_preds = []
    for i, row in df_test.iterrows():
        art = str(row["article_text"])
        ref = str(row["summary"])

        inputs = tokenizer(art, max_length=max_input_len, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"],
                num_beams=4,
                max_length=64,
                min_length=20,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        pred = tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()
        test_preds.append(pred)

        if i < 5:
            print(f"\n[Test Article {i + 1}]", flush=True)
            print(f"  ARTICLE (first 180 chars): {art[:180].strip()}...", flush=True)
            print(f"  HUMAN REFERENCE          : {ref[:220].strip()}", flush=True)
            print(f"  BART FINE-TUNED SUMMARY  : {pred}", flush=True)

    # 7. Save test set predictions
    df_out = df_test[["id", "article_text", "summary"]].copy()
    df_out["bart_pred"] = test_preds
    df_out.to_csv(preds_out_path, index=False)
    print(f"\nSaved {len(df_out)} predictions -> {preds_out_path}", flush=True)

    print("\n" + "=" * 60, flush=True)
    print("Phase 6 complete!", flush=True)
    print("=" * 60, flush=True)


# -- CLI -----------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 6 - Fine-tune BART for Summarization")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size per step")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--train-samples", type=int, default=300, help="Number of training samples")
    parser.add_argument("--val-samples", type=int, default=50, help="Number of validation samples")
    parser.add_argument("--test-samples", type=int, default=20, help="Number of test samples to evaluate")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate")
    parser.add_argument("--model-dir", default=r"models\bart_news_summary", help="Model export directory")
    parser.add_argument("--plot-out", default=r"reports\transformer_loss_curve.png", help="Loss plot path")
    parser.add_argument("--preds-out", default=r"data\transformer_predictions.csv", help="Predictions output path")
    args = parser.parse_args()

    train_transformer(
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        test_eval_samples=args.test_samples,
        lr=args.lr,
        model_output_dir=args.model_dir,
        loss_plot_path=args.plot_out,
        preds_out_path=args.preds_out,
    )
