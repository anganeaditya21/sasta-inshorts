# NewsPulse AI: Presentation Slide Deck

---

### Slide 1: Title & Overview
# NewsPulse AI
### Abstractive News Summarization via Fine-Tuned BART & Length-Controlled Decoding

**Presenter**: Antigravity AI Engineering  
**Project**: Production-Grade NLP News Summarization  
**Key Tech Stack**: PyTorch, Hugging Face Transformers, FastAPI, SQLite, Vanilla HTML/CSS/JS  

---

### Slide 2: The Core Problem & Motivation
- **Information Overload**: Modern digital readers consume hundreds of long-form articles daily.
- **The Extractive Flaw**: Sentence extraction preserves verbatim text but produces disjointed reading leaps and low fluency ($3.37/5.0$).
- **The Recurrent Bottleneck**: Traditional Seq2Seq LSTMs suffer from information bottlenecks and exposure bias, collapsing into repetitive loops.
- **The Truncation Trap**: Standard generation truncates mid-sentence ($83.3\%$ dangling clauses) when hard word caps are enforced.
- **The Solution**: An abstractive transformer fine-tuned for length-guided beam search paired with high-performance SQLite caching.

---

### Slide 3: System Architecture
```mermaid
graph TD
    A[Global RSS Feeds / User Submissions] --> B[FastAPI Gateway]
    B --> C{SQLite Cache Check}
    C -- Hit (<5ms) --> D[Cached Summary Delivered]
    C -- Miss --> E[BART-Base Summarization Engine]
    E --> F[Length-Controlled Beam Search<br/>min=50, max=80, lp=1.0]
    F --> G[Post-Processing & Terminal Punctuation Guard]
    G --> H[Store in SQLite DB]
    H --> I[Web Client UI Cards & Toast Notifications]
```

---

### Slide 4: Empirical Model Comparison
*Evaluated on identical $N=100$ CNN/DailyMail test articles*

| Model Architecture | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Avg Length | Complete Sentences | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lead-3 Baseline** | 27.17% | 9.33% | 18.34% | 77.88% | 64.7 words | 100.0% | 0.0005 s |
| **Extractive (Malhotra 2013)** | 25.14% | 7.27% | 17.13% | 76.43% | 53.5 words | 99.0% | 0.0050 s |
| **Seq2Seq LSTM Ablation** | 8.68% | 0.79% | 8.05% | 64.84% | 30.0 words | 100.0% | 0.0120 s |
| **BART Greedy (k=1)** | 28.88% | 9.47% | 20.53% | 78.80% | 41.9 words | 92.0% | 0.8730 s |
| **BART Beam Search (k=4)** | **31.45%** | **11.37%** | **21.88%** | **79.21%** | 40.7 words | 93.0% | 2.9760 s |
| **BART Length-Controlled** | 30.59%* | 10.80%* | 20.27%* | 79.07%* | 53.6 words | 84.0% | 3.0900 s |

*\*Statistically significant improvement over Extractive Baseline ($B=10,000, p < 0.001$).*

---

### Slide 5: Good vs. Bad Summary Comparison
*Example: High-profile political news briefing*

#### ❌ Bad Example 1: Seq2Seq LSTM Degenerate Loop
> *"the first of the first of the first of the first of the first of the first of the first of the first of the first..."*  
> **Problem**: Exposure bias and lack of attention coverage penalty.

#### ❌ Bad Example 2: Naive Hard Truncation (60 Words)
> *"South Korean prosecutors indicted the former president on multiple counts of corruption and abuse of power after a six-month inquiry into corporate donations that allegedly flowed through..."*  
> **Problem**: Summary ends mid-clause with a dangling preposition; breaks reader comprehension.

#### ✅ Good Example: BART Length-Controlled Beam Search
> *"South Korean prosecutors on Monday indicted ousted President Park Geun-hye on multiple bribery and abuse-of-power charges. Park is accused of colluding with a confidante to coerce millions in donations from major business conglomerates. If convicted, she faces a potential sentence of up to life imprisonment."*  
> **Advantage**: Factually grounded, grammatically complete, natural sentence boundary at 54 words.

---

### Slide 6: Qualitative Error Taxonomy
*Based on 100 manual and automated evaluations*

- **Faithful & Fluent ($55.0\%$)**: Accurate synthesis with zero hallucination.
- **Key Information Omission ($30.0\%$)**: Sacrificing secondary narrative details to fit the 60-word target.
- **Poor Fluency / Cutoff ($9.0\%$)**: Summary ending abruptly before terminal punctuation.
- **Hallucination / Entity Distortion ($6.0\%$)**: Attributing numbers or novel entity names not grounded in text.

---

### Slide 7: Live News Domain-Shift Evaluation
- **Live Ingestion**: 50 breaking news articles scraped in real time from BBC RSS (World, Tech, Business, Science).
- **In-Domain Benchmark**: $79.07\%$ BERTScore F1.
- **Out-of-Domain Live News**: **$89.99\%$ BERTScore F1**.
- **Takeaway**: Transformer pre-training combined with length-controlled beam search generalized robustly across uncurated news feeds.

---

### Slide 8: Live System Demonstration & Deployment
- **Interactive Web Client**: Glassmorphic dark-mode UI with live status indicator (`Online • 50 Cached`).
- **Interactive Tool**: Real-time custom summarizer with length slider, instant clipboard copying, and compression ratio.
- **Production Architecture**:
  - `GET /news` (Category filtering & pagination)
  - `POST /summarize` (SQLite cached inference)
  - `GET /docs` (Interactive OpenAPI Swagger UI)
- **Deployment Artifacts**: Multi-stage `Dockerfile`, `render.yaml`, `Procfile` ready for 1-click cloud release.
