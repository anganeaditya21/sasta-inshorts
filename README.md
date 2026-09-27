# NewsPulse AI — Executive News Summarization System

[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C.svg?logo=pytorch)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E.svg?logo=huggingface)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end abstractive news summarization system powered by fine-tuned **BART transformers** with **Length-Controlled Beam Search Decoding** and an ultra-fast **SQLite caching backend**.

---

## 🌟 Key Features

- **Abstractive Transformer Engine**: Fine-tuned `facebook/bart-base` model optimized for news synthesis.
- **Length-Controlled Decoding**: Generates grammatically complete executive summaries targeting ~50–60 words, eliminating naive mid-sentence truncation ($83.3\% \rightarrow 9.0\%$).
- **Multi-Model Empirical Benchmark**: Rigorous comparisons across Lead-3, Feature-Weighted Extractive (Malhotra & Dixit 2013), Seq2Seq LSTM with Bahdanau attention, and BART decoding variations.
- **Statistical Significance**: Validated via Paired Bootstrap Resampling ($B=10,000$, $p < 0.001$).
- **Live News Domain-Shift Tested**: Evaluated on live breaking RSS feeds with $89.99\%$ BERTScore retention.
- **Production FastAPI Service**: Real-time REST endpoints with sub-millisecond SQLite response caching.
- **Modern Responsive Web Client**: Glassmorphic dark-mode UI with live feed cards, category filters, and an interactive custom text summarizer.

---

## 📊 Benchmark Evaluation Summary

*Evaluated on identical $N=100$ test benchmark articles from CNN/DailyMail:*

| Model Architecture | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Avg Length | Complete Sentences | Latency / Sample |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lead-3 Baseline** | 27.17% | 9.33% | 18.34% | 77.88% | 64.7 words | 100.0% | 0.0005 s |
| **Extractive (Malhotra 2013)** | 25.14% | 7.27% | 17.13% | 76.43% | 53.5 words | 99.0% | 0.0050 s |
| **Seq2Seq LSTM Ablation** | 8.68% | 0.79% | 8.05% | 64.84% | 30.0 words | 100.0% | 0.0120 s |
| **BART Greedy ($k=1$)** | 28.88% | 9.47% | 20.53% | 78.80% | 41.9 words | 92.0% | 0.8730 s |
| **BART Beam Search ($k=4$)** | **31.45%** | **11.37%** | **21.88%** | **79.21%** | 40.7 words | 93.0% | 2.9760 s |
| **BART Length-Controlled** | 30.59%* | 10.80%* | 20.27%* | 79.07%* | 53.6 words | 84.0% | 3.0900 s |

*\*Statistically significant improvement over Extractive Baseline via Paired Bootstrap Resampling ($B=10,000, p < 0.001$).*

---

## 🚀 Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/your-username/news.git
cd news

# Create virtual environment and activate
python -m venv .venv
.\.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch FastAPI Service & Web Client
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
- **Web Application**: Visit [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- **Interactive API Swagger Docs**: Visit [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Run Backend Integration & Resilience Tests
```bash
python backend/test_api.py
python tests/test_failure_modes.py
```

---

## 📁 Repository Structure

```
├── backend/
│   ├── database.py             # SQLite persistence & sha256 caching
│   ├── main.py                 # FastAPI service endpoints
│   ├── summarizer.py           # BART model inference engine
│   └── test_api.py             # Integration test suite
├── frontend/
│   ├── index.html              # Modern dark-mode web application
│   ├── style.css               # Vanilla CSS design tokens & animations
│   └── app.js                  # Frontend client logic & toast handlers
├── models/
│   ├── bart_news_summary/      # Fine-tuned BART model checkpoint
│   └── lstm_summarizer.pt      # Seq2Seq LSTM ablation weights
├── notebooks/
│   ├── 01_dataset_acquisition.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_nlp_preprocessing.ipynb
│   ├── 04_baseline_extractive.ipynb
│   ├── 05_lstm_model.ipynb
│   ├── 06_transformer_finetuning.ipynb
│   ├── 07_length_controlled_decoding.ipynb
│   ├── 08_model_comparison.ipynb
│   ├── 09_evaluation_suite.ipynb
│   ├── 10_error_analysis.ipynb
│   └── 11_domain_shift_live_news.ipynb
├── reports/
│   ├── FINAL_TECHNICAL_REPORT.md
│   ├── PRESENTATION_SLIDES.md
│   ├── model_comparison_table.csv
│   ├── significance_test_results.csv
│   ├── error_summary_statistics.csv
│   ├── domain_shift_comparison.csv
│   ├── model_metrics_barchart.png
│   ├── bootstrap_significance_distributions.png
│   └── error_category_distribution.png
├── scripts/
│   ├── compare_models.py
│   ├── evaluate_models.py
│   ├── error_analysis.py
│   └── domain_shift_test.py
├── tests/
│   └── test_failure_modes.py
├── Dockerfile
├── render.yaml
└── Procfile
```

---

## 📜 References
- **Malhotra, S., & Dixit, A.** (2013). *An Effective Approach for News Article Summarization*. International Journal of Computer Applications.
- **Lewis, M., et al.** (2019). *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*.
- **Lin, C.-Y.** (2004). *ROUGE: A Package for Automatic Evaluation of Summaries*.
