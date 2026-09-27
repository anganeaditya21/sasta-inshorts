"""
Phase 5 - Encoder-Decoder LSTM Baseline Summariser (Ablation)
=============================================================
Builds and trains a sequence-to-sequence LSTM with:
    - Bidirectional LSTM encoder
    - Unidirectional LSTM decoder with teacher forcing
    - Word-level vocabulary with special tokens (<pad>, <sos>, <eos>, <unk>)
    - Greedy autoregressive decoding for summary generation

Outputs:
    - Saved model checkpoint: models/lstm_summarizer.pt (includes vocab & architecture config)
    - Training loss curve plot: reports/lstm_loss_curve.png
    - Sample generated summaries for comparison against extractive & transformer models
"""

try:
    import torch  # noqa: F401 - Must be imported before pandas/numpy on Windows
except ImportError:
    pass

import os
import re
import time
import argparse
from collections import Counter
from typing import List, Dict, Tuple

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# Special token IDs
PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

SPECIAL_TOKENS = ["<pad>", "<sos>", "<eos>", "<unk>"]


# -- Tokenizer & Vocabulary ---------------------------------------------------

def _tokenize(text: str) -> List[str]:
    """Simple alphanumeric word tokenization."""
    return re.findall(r"\b\w+\b|[^\w\s]", str(text).lower())


class Vocabulary:
    def __init__(self, max_size: int = 5000):
        self.max_size = max_size
        self.w2i: Dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.i2w: Dict[int, str] = {idx: tok for idx, tok in enumerate(SPECIAL_TOKENS)}

    def build_vocab(self, texts: List[str]):
        counter = Counter()
        for t in texts:
            counter.update(_tokenize(t))
        most_common = counter.most_common(self.max_size - len(SPECIAL_TOKENS))
        for word, _ in most_common:
            idx = len(self.w2i)
            self.w2i[word] = idx
            self.i2w[idx] = word

    def encode(self, text: str, max_len: int, add_sos: bool = False, add_eos: bool = False) -> List[int]:
        tokens = _tokenize(text)
        max_tokens = max_len - int(add_sos) - int(add_eos)
        tokens = tokens[:max_tokens]
        ids = []
        if add_sos:
            ids.append(SOS_IDX)
        ids.extend(self.w2i.get(w, UNK_IDX) for w in tokens)
        if add_eos:
            ids.append(EOS_IDX)
        # Pad to max_len
        if len(ids) < max_len:
            ids.extend([PAD_IDX] * (max_len - len(ids)))
        return ids

    def decode(self, ids: List[int]) -> str:
        words = []
        for i in ids:
            if i in (PAD_IDX, SOS_IDX):
                continue
            if i == EOS_IDX:
                break
            words.append(self.i2w.get(i, "<unk>"))
        # Capitalize first letter and format spacing
        text = " ".join(words)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text.capitalize()

    def __len__(self):
        return len(self.w2i)


# -- PyTorch Dataset ----------------------------------------------------------

class SummarizationDataset(Dataset):
    def __init__(self, articles: List[str], summaries: List[str], vocab: Vocabulary,
                 max_src_len: int = 100, max_tgt_len: int = 35):
        self.articles = articles
        self.summaries = summaries
        self.vocab = vocab
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self):
        return len(self.articles)

    def __getitem__(self, idx):
        src_ids = self.vocab.encode(self.articles[idx], max_len=self.max_src_len)
        # Target with SOS for decoder input, and EOS for loss target
        tgt_in = self.vocab.encode(self.summaries[idx], max_len=self.max_tgt_len, add_sos=True, add_eos=False)
        tgt_out = self.vocab.encode(self.summaries[idx], max_len=self.max_tgt_len, add_sos=False, add_eos=True)
        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_in, dtype=torch.long),
            torch.tensor(tgt_out, dtype=torch.long),
        )


# -- Model Architecture -------------------------------------------------------

class Seq2SeqLSTM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim

        # Encoder
        self.enc_embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.enc_lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.enc_fc_h = nn.Linear(hidden_dim * 2, hidden_dim)
        self.enc_fc_c = nn.Linear(hidden_dim * 2, hidden_dim)

        # Decoder
        self.dec_embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.dec_lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.enc_embedding(src))
        _, (h, c) = self.enc_lstm(embedded)
        # Concatenate forward and backward directions
        h_cat = torch.cat((h[0], h[1]), dim=-1)
        c_cat = torch.cat((c[0], c[1]), dim=-1)
        h_dec = torch.tanh(self.enc_fc_h(h_cat)).unsqueeze(0)
        c_dec = torch.tanh(self.enc_fc_c(c_cat)).unsqueeze(0)
        return h_dec, c_dec

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        h, c = self.encode(src)
        dec_embedded = self.dropout(self.dec_embedding(tgt_in))
        dec_out, _ = self.dec_lstm(dec_embedded, (h, c))
        logits = self.fc_out(self.dropout(dec_out))
        return logits

    def generate(self, src: torch.Tensor, max_len: int = 35) -> List[int]:
        self.eval()
        with torch.no_grad():
            h, c = self.encode(src.unsqueeze(0))
            curr_token = torch.tensor([[SOS_IDX]], dtype=torch.long, device=src.device)
            gen_ids = []
            for _ in range(max_len):
                emb = self.dec_embedding(curr_token)
                dec_out, (h, c) = self.dec_lstm(emb, (h, c))
                logits = self.fc_out(dec_out.squeeze(1))[0]
                logits[PAD_IDX] = -float("inf")
                logits[SOS_IDX] = -float("inf")
                logits[UNK_IDX] = -float("inf")
                if gen_ids:
                    logits[gen_ids[-1]] = -float("inf")  # Disallow immediate word repeat
                next_token = torch.argmax(logits, dim=-1).item()
                if next_token == EOS_IDX:
                    break
                gen_ids.append(next_token)
                curr_token = torch.tensor([[next_token]], dtype=torch.long, device=src.device)
            return gen_ids


# -- Training Loop ------------------------------------------------------------

def train_lstm_model(
    train_path: str = r"data\train_clean.csv",
    val_path: str = r"data\val_clean.csv",
    test_path: str = r"data\test_clean.csv",
    model_path: str = r"models\lstm_summarizer.pt",
    loss_plot_path: str = r"reports\lstm_loss_curve.png",
    preds_out_path: str = r"data\lstm_predictions.csv",
    epochs: int = 5,
    batch_size: int = 32,
    max_train_samples: int = 3000,
    max_val_samples: int = 400,
    vocab_size: int = 5000,
    max_src_len: int = 100,
    max_tgt_len: int = 35,
    lr: float = 0.001,
    num_test_eval: int = 100,
):
    print("=" * 60)
    print("PHASE 5: DEEP LEARNING MODEL (ENCODER-DECODER LSTM)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware Device: {device}")

    # 1. Load data subsets
    print(f"\nLoading training data: {train_path}")
    df_train = pd.read_csv(train_path, nrows=max_train_samples)
    df_val = pd.read_csv(val_path, nrows=max_val_samples)
    df_test = pd.read_csv(test_path, nrows=num_test_eval)
    print(f"Loaded {len(df_train):,} train, {len(df_val):,} val, {len(df_test):,} test samples")

    # 2. Build vocabulary
    print(f"\nBuilding vocabulary (max size: {vocab_size:,})...")
    vocab = Vocabulary(max_size=vocab_size)
    all_texts = df_train["article_text"].tolist() + df_train["summary"].tolist()
    vocab.build_vocab(all_texts)
    print(f"Vocabulary built: {len(vocab):,} unique tokens")

    # 3. Create datasets & dataloaders
    train_dataset = SummarizationDataset(
        df_train["article_text"].tolist(), df_train["summary"].tolist(),
        vocab, max_src_len=max_src_len, max_tgt_len=max_tgt_len
    )
    val_dataset = SummarizationDataset(
        df_val["article_text"].tolist(), df_val["summary"].tolist(),
        vocab, max_src_len=max_src_len, max_tgt_len=max_tgt_len
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 4. Instantiate Model
    model = Seq2SeqLSTM(vocab_size=len(vocab), emb_dim=128, hidden_dim=256, dropout=0.2).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    val_losses = []

    print("\n" + "-" * 60)
    print("Training Encoder-Decoder LSTM...")
    print("-" * 60)

    t0_start = time.time()
    for epoch in range(1, epochs + 1):
        t0_epoch = time.time()
        model.train()
        total_train_loss = 0.0

        for src, tgt_in, tgt_out in train_loader:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            optimizer.zero_grad()
            logits = model(src, tgt_in)
            loss = criterion(logits.view(-1, len(vocab)), tgt_out.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for src, tgt_in, tgt_out in val_loader:
                src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
                logits = model(src, tgt_in)
                loss = criterion(logits.view(-1, len(vocab)), tgt_out.view(-1))
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        epoch_time = time.time() - t0_epoch
        print(f"Epoch {epoch:2d}/{epochs:2d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Time: {epoch_time:.1f}s")

    total_time = time.time() - t0_start
    print(f"\nTraining completed in {total_time:.1f}s")

    # 5. Save model checkpoint
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocab_w2i": vocab.w2i,
        "vocab_i2w": vocab.i2w,
        "vocab_size": len(vocab),
        "emb_dim": 128,
        "hidden_dim": 256,
        "max_src_len": max_src_len,
        "max_tgt_len": max_tgt_len,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }
    torch.save(checkpoint, model_path)
    print(f"\nModel checkpoint saved -> {model_path} ({os.path.getsize(model_path) / (1024*1024):.2f} MB)")

    # 6. Save Loss Curve Chart
    os.makedirs(os.path.dirname(loss_plot_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    epochs_range = list(range(1, epochs + 1))
    plt.plot(epochs_range, train_losses, "b-o", label="Training Loss", linewidth=2)
    plt.plot(epochs_range, val_losses, "r--s", label="Validation Loss", linewidth=2)
    plt.title("Phase 5: Encoder-Decoder LSTM Loss Curve", fontsize=14, pad=12)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Cross-Entropy Loss", fontsize=12)
    plt.xticks(epochs_range)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(loss_plot_path, dpi=200)
    plt.close()
    print(f"Loss curve chart saved -> {loss_plot_path}")

    # 7. Generate sample summaries on test articles
    print("\n" + "-" * 60)
    print("DEMO: Sample LSTM Generated Summaries")
    print("-" * 60)
    model.eval()

    sample_preds = []
    for i in range(min(5, len(df_test))):
        art = str(df_test.iloc[i]["article_text"])
        ref = str(df_test.iloc[i]["summary"])
        src_ids = vocab.encode(art, max_len=max_src_len)
        src_tensor = torch.tensor(src_ids, dtype=torch.long, device=device)
        gen_ids = model.generate(src_tensor, max_len=max_tgt_len)
        pred = vocab.decode(gen_ids)

        print(f"\n[Test Article {i + 1}]")
        print(f"  ARTICLE (first 150 chars): {art[:150].strip()}...")
        print(f"  REFERENCE SUMMARY        : {ref[:200].strip()}")
        print(f"  LSTM GENERATED SUMMARY   : {pred}")

    # Generate predictions for evaluation subset
    print(f"\nGenerating predictions on {num_test_eval} test samples for model comparison...")
    preds = []
    for _, row in df_test.iterrows():
        src_ids = vocab.encode(str(row["article_text"]), max_len=max_src_len)
        src_tensor = torch.tensor(src_ids, dtype=torch.long, device=device)
        gen_ids = model.generate(src_tensor, max_len=max_tgt_len)
        preds.append(vocab.decode(gen_ids))

    df_test_out = df_test[["id", "article_text", "summary"]].copy()
    df_test_out["lstm_pred"] = preds
    df_test_out.to_csv(preds_out_path, index=False)
    print(f"Saved {len(df_test_out)} test predictions -> {preds_out_path}")

    print("\n" + "=" * 60)
    print("Phase 5 complete!")
    print("=" * 60)


# -- CLI -----------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 5 - Encoder-Decoder LSTM Summariser")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--train-samples", type=int, default=3000, help="Number of training samples")
    parser.add_argument("--val-samples", type=int, default=400, help="Number of validation samples")
    parser.add_argument("--test-samples", type=int, default=100, help="Number of test samples to evaluate")
    parser.add_argument("--vocab-size", type=int, default=5000, help="Vocabulary size")
    parser.add_argument("--train-data", default=r"data\train_clean.csv", help="Cleaned train CSV path")
    parser.add_argument("--val-data", default=r"data\val_clean.csv", help="Cleaned val CSV path")
    parser.add_argument("--test-data", default=r"data\test_clean.csv", help="Cleaned test CSV path")
    parser.add_argument("--model-out", default=r"models\lstm_summarizer.pt", help="Saved model checkpoint path")
    parser.add_argument("--plot-out", default=r"reports\lstm_loss_curve.png", help="Loss curve plot path")
    parser.add_argument("--preds-out", default=r"data\lstm_predictions.csv", help="Output predictions path")
    args = parser.parse_args()

    train_lstm_model(
        train_path=args.train_data,
        val_path=args.val_data,
        test_path=args.test_data,
        model_path=args.model_out,
        loss_plot_path=args.plot_out,
        preds_out_path=args.preds_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train_samples=args.train_samples,
        max_val_samples=args.val_samples,
        vocab_size=args.vocab_size,
        num_test_eval=args.test_samples,
    )
