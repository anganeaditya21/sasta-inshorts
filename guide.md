# News Summarization Project — Phase Guide (Prerequisites + Expected Output)

**How to use this:** For each phase, read the "Prerequisites" so you understand what's happening before you ask your AI agent (Gemini/Sonnet/opencode inside Antigravity) to build it. Then give the agent the task description. Once it's done, check its work against "Expected Output" — if what you see doesn't match, that's your signal something's wrong before you move to the next phase.

**Your setup note:** Android is parked for now — you may swap it for a simple website later. Everything up to and including **deployment of the backend** (Phase 15) is mandatory. The frontend (Android or website) is flexible and can be whichever fits your remaining time.

---

## Phase 0 — Environment & Project Setup

**Prerequisites (simple):** Know how to open a terminal and run a command. Know what "installing a package" means (pip). Nothing else.

**What to do:** Ask your agent to set up a Python virtual environment, install PyTorch, Hugging Face Transformers, Datasets, Pandas, rouge-score, bert-score, FastAPI, and SQLAlchemy. Ask it to create a clean folder structure (`data/`, `models/`, `notebooks/`, `backend/`, `reports/`) and initialize a Git repo.

**Expected Output:**
- Running `python -c "import torch, transformers"` gives no error.
- A `requirements.txt` file exists listing all installed packages.
- Folder structure exists and is organized.
- A Git repo is initialized with an initial commit.

---

## Phase 1 — Dataset Acquisition & Understanding

**Prerequisites (simple):** Know that data usually comes in a table (rows = articles, columns = fields like "article text", "summary"). Know what "missing values" and "duplicates" mean.

**What to do:** Ask your agent to download the NewsSumm dataset, load it into a Pandas table, and show: how many rows, which columns exist, how many missing values, how many duplicate articles, and the typical length (in words) of articles vs summaries. Ask it to plot these lengths as histograms. Then ask it to split the data into train/validation/test sets — critically, make sure **no article appears in more than one split** (ask it to explicitly verify this).

**Expected Output:**
- A notebook cell showing dataset shape (e.g., "300,000 rows, 5 columns").
- Charts showing article-length and summary-length distributions.
- Three files: `train.csv`, `val.csv`, `test.csv`.
- A printed confirmation (e.g., "overlap check passed: 0 shared articles") proving no leakage between splits.

---

## Phase 2 — Data Cleaning

**Prerequisites (simple):** Understand that raw text scraped from the web often has junk in it — HTML tags, extra links, weird spacing.

**What to do:** Ask your agent to write a cleaning function that removes HTML tags, URLs, and extra whitespace from both articles and summaries, and to drop rows where the article is extremely short or extremely long (these are usually broken data, not real articles).

**Expected Output:**
- A before/after printout of 3-5 sample articles, so you can visually confirm junk is gone but real content is intact.
- New cleaned files (e.g., `train_clean.csv`) with a reasonable row count (not drastically smaller than before — if 50% of rows got dropped, something's wrong).

---

## Phase 3 — NLP Preprocessing

**Prerequisites (simple):** Know what "tokenization" means (breaking text into pieces — words or sub-words — that a model can read as numbers).

**What to do:** Ask your agent to prepare the cleaned data in the format your chosen model needs — for a Hugging Face Transformer, this means running the dataset through the model's tokenizer to turn text into number sequences, with a fixed max length for articles (e.g., 512 tokens) and summaries (e.g., 64 tokens).

**Expected Output:**
- A printed example showing one article turned into a list of numbers (token IDs), and the same numbers turned back into readable text — confirming the tokenizer round-trips correctly.
- No errors about sequences being too long (if you see truncation warnings on many rows, your max-length setting may be too small).

---

## Phase 4 — Baseline Extractive Model (Keyword-Weighted, not plain TF-IDF)

**Prerequisites (simple):** Understand the idea: "pick the most important existing sentences from the article and stitch them together" — no new sentences are created. Also know roughly what a "named entity" is (a person, place, or organization name) and what "POS tagging" means (labeling each word as a noun, verb, etc.).

**What to do:** Instead of a plain TF-IDF-only baseline, build a richer feature-weighted extractive summarizer, based on the keyword-scoring approach from Malhotra & Dixit (2013) — this makes your baseline stronger and gives you a properly citable technique rather than a generic tutorial method. Ask your agent to score each sentence using a combination of features:
- **Title-word overlap** — does the sentence share words with the headline?
- **Named entities** — people, places, and organizations mentioned (these are usually highly informative in news text).
- **Nouns / thematic terms** — the most frequent non-stopword terms in the article.
- **Temporal expressions and numeral data** — dates, days, times, and numbers/statistics tend to mark important sentences in news.
- **Position** — treat the article's first sentence as important by default, since news articles typically front-load the who/what/when/where.

Combine these into one score per sentence, rank sentences, and add a redundancy filter: if two high-scoring sentences are very similar in content, keep only the higher-scoring one so the summary doesn't repeat itself.

**Expected Output:**
- Running it on 3-5 sample articles produces a shorter version made entirely of sentences copied from the original (nothing new is written).
- Compared to a plain TF-IDF-only version, this feature-weighted version should more reliably keep the first sentence and any sentence containing names, numbers, or dates — spot-check a few examples to confirm.
- A saved file of predictions for your whole test set (e.g., `extractive_predictions.csv`) — this is your comparison baseline for later.

---

## Phase 5 — Deep Learning Model (LSTM, Optional Ablation)

**Prerequisites (simple):** Understand the idea: "read the whole article, compress it into a summary of numbers, then generate a new summary word by word from that compressed understanding." You don't need to understand the internal math.

**What to do:** Ask your agent to build and train a basic encoder-decoder LSTM model on your training data. Keep training short (a handful of epochs) — this model exists only for comparison, not as your main system.

**Expected Output:**
- A training log or chart showing loss going down over epochs (if it's flat or increasing, something's broken).
- A saved model file.
- A handful of sample generated summaries — expect these to be noticeably worse/more awkward than the Transformer's output later. That's normal and expected.

---

## Phase 6 — Transformer Fine-Tuning (Your Main Model)

**Prerequisites (simple):** Understand "fine-tuning": you're not building a model from scratch — you're taking an already-smart pretrained model (BART/PEGASUS/T5) and further training it specifically on news-summary pairs so it gets good at this exact task.

**What to do:** Ask your agent to fine-tune a pretrained BART (or T5/PEGASUS) model on your training set using Hugging Face's Trainer, tracking training/validation loss.

**Expected Output:**
- A loss curve on your tracking dashboard (W&B or similar) trending downward and validation loss stabilizing (not climbing back up, which would mean overfitting).
- A saved fine-tuned model folder.
- Sample generated summaries on a few test articles that read as coherent, mostly-accurate English sentences (not word salad).

---

## Phase 7 — Length-Controlled Decoding

**Prerequisites (simple):** Understand the problem being solved: if you just cut a generated summary off at word 60, you can end up with a broken half-sentence. This phase makes the model naturally produce shorter output instead of chopping it.

**What to do:** Ask your agent to adjust the generation settings (length penalty, min/max length in the `generate()` call) so summaries tend to land near 60 words on their own, and compare this against simple truncation.

**Expected Output:**
- A histogram showing word-count distribution of outputs — with length control, most summaries should cluster near 60 words; with plain truncation, you'd see abrupt cutoffs mid-sentence in some examples.
- A side-by-side example: one truncated summary that ends awkwardly vs one length-controlled summary that ends as a complete sentence.

---

## Phase 8 — Model Comparison & Ablations

**Prerequisites (simple):** None beyond understanding you now have several models (TF-IDF, LSTM, BART, BART+length-control) and want to compare them fairly on the same test set.

**What to do:** Ask your agent to run all models on the identical test set and compile one results table. Also ask it to try 2-3 small variations (e.g., beam search vs greedy decoding) and report the difference.

**Expected Output:**
- One clean table with a row per model and columns for each metric (filled in fully once Phase 9 is done).
- The Transformer model should outperform TF-IDF and LSTM on most metrics — if it doesn't, that's worth investigating before moving on.

---

## Phase 9 — Evaluation Suite

**Prerequisites (simple):** Know that ROUGE measures word/phrase overlap with a human-written reference summary, and BERTScore measures meaning-level similarity (it can catch good paraphrases that ROUGE would miss). Know a "p-value" roughly means "how likely is this difference to be random chance."

**What to do:** Ask your agent to compute ROUGE-1/2/L and BERTScore for every model, run a significance test (paired bootstrap) comparing your best model against the baseline, and set up a small human evaluation (get 5-10 people to rate ~50 summaries for accuracy and readability).

**Expected Output:**
- A filled-in metrics table for all models.
- A p-value showing whether your Transformer's improvement over the baseline is statistically real (typically p < 0.05 is considered significant).
- A human evaluation summary (average ratings + agreement between raters).

**Optional extra (extrinsic, task-based evaluation — from Malhotra & Dixit, 2013):** Alongside ROUGE/BERTScore, you can run a small question-answering evaluation: for a handful of test articles, write 4-5 factual questions about each. Give a few people only the generated summary (not the original article) and the questions, and score how many they can answer correctly (a "hit ratio"). This tests whether a summary actually preserves the information someone needs — a different, complementary signal to word-overlap metrics.

---

## Phase 10 — Error Analysis

**Prerequisites (simple):** None — this is manual reading and tagging, not coding.

**What to do:** Ask your agent to randomly sample ~100 of your model's test-set outputs into a spreadsheet. You then personally read each one and tag it: did it hallucinate a fact, miss something important, repeat itself, read poorly, or run too long?

**Expected Output:**
- A spreadsheet with 100 tagged rows.
- A bar chart showing what percentage of summaries fell into each error category — this becomes a key figure in your report.

---

## Phase 11 — Domain-Shift Test (Live News)

**Prerequisites (simple):** Know how to call an API (a request that fetches live data from the internet, like today's news headlines).

**What to do:** Ask your agent to pull 50-200 recent articles from a News API. You then personally write a short reference summary for each (this can't be automated without defeating the purpose). Ask your agent to run your best model on these and compute the same metrics as Phase 9.

**Expected Output:**
- A CSV of live articles + your written reference summaries.
- A comparison table: your model's score on the original test set vs its score on this live/unseen set. Expect the live-data score to be somewhat lower — that gap, and how big it is, is your actual finding here.

---

## Phase 12 — Backend Development (FastAPI + Database)

**Prerequisites (simple):** Know what an API endpoint is (a URL your app can call to get data back, usually as JSON). Know what a database table is (rows and columns, like a spreadsheet, but queryable by code).

**What to do:** Ask your agent to build a FastAPI service with endpoints like `/news` (list articles + summaries) and `/news/{id}` (one article's detail), backed by a database (SQLite is fine for a project) that stores articles and their generated summaries so the same article isn't re-summarized every time it's requested.

**Expected Output:**
- Running the server locally and visiting `http://localhost:8000/docs` shows an interactive API page (FastAPI generates this automatically) where you can test each endpoint.
- Calling `/news` returns a JSON list of articles with headlines, summaries, source, and category.
- Checking the database file/table directly shows saved rows after a few requests — confirming caching works.

---

## Phase 13 — Frontend (Website OR Android — pick based on time)

**Prerequisites (simple, Website route):** Basic HTML/CSS, and knowing that JavaScript can call your backend's API and display the result on the page.
**Prerequisites (simple, Android route):** Core Java, and knowing that Retrofit is a library that calls your API from inside the app.

**What to do:** Ask your agent to build a simple page (or app screen) that calls your `/news` endpoint and displays each article as a card: headline, AI summary, source, and a link to the full article.

**Expected Output:**
- Opening the site/app shows a live list of real news cards pulled from your backend — not fake/hardcoded placeholder text.
- Refreshing shows either the same cached data instantly, or new data if the cache expired — confirming frontend and backend are actually talking to each other.

---

## Phase 14 — Integration & Testing

**Prerequisites (simple):** None beyond what you've already learned in Phases 12-13.

**What to do:** Ask your agent to test the full chain end-to-end and handle failure cases: what happens if the News API is down, if a category has zero articles, or if the internet connection drops on the frontend.

**Expected Output:**
- The app/site doesn't crash or show a blank white screen in any of those failure cases — it shows a reasonable fallback message or cached data instead.

---

## Phase 15 — Deployment (Mandatory)

**Prerequisites (simple):** Know what an "environment variable" is (a setting, like an API key, kept outside your code so it's not hardcoded/exposed). Know basic Git push.

**What to do:** Ask your agent to help you deploy the FastAPI backend to a free host (Render or Railway are simplest), setting your News API key and database connection as environment variables there rather than in your code. If you built a website, deploy that too (Vercel/Netlify are simplest for a static/JS frontend).

**Expected Output:**
- A live public URL for your backend that responds when you visit `/docs` or `/news` from any browser, not just your own machine.
- If you built a website: a second live public URL that successfully loads data from the deployed backend (not `localhost`).
- This is your proof of a fully working, deployed system — screenshot this for your report.

---

## Phase 16 — Documentation, Report & Presentation

**Prerequisites (simple):** None — this is writing, not building.

**What to do:** Pull together everything: dataset stats (Phase 1), your models and why you built each one (Phases 4-7), your results table and significance tests (Phases 8-9), error analysis chart (Phase 10), domain-shift finding (Phase 11), and screenshots of your deployed system (Phase 15).

**Expected Output:**
- A written report covering all phases with real charts/tables from your own runs (not placeholders).
- A short slide deck with: one architecture diagram, one results table, one good-vs-bad summary example, and a screenshot/demo of the deployed system.

---

## Quick Self-Check Table

| Phase | You're done when you can show... |
|---|---|
| 0 | Environment installs cleanly, repo exists |
| 1 | Clean split dataset, zero train/test overlap |
| 2 | Before/after cleaned text samples |
| 3 | Tokenized example that round-trips correctly |
| 4 | Extractive summaries + saved predictions file |
| 5 | LSTM loss curve going down + sample outputs |
| 6 | Fine-tuned BART producing coherent summaries |
| 7 | Length histogram showing controlled output near 60 words |
| 8 | One comparison table across all models |
| 9 | Full metrics + significance test + human eval results |
| 10 | Tagged error spreadsheet + percentage chart |
| 11 | In-domain vs live-news score comparison |
| 12 | Working local API you can test at `/docs` |
| 13 | Frontend showing real, live data from your backend |
| 14 | App survives failure cases without breaking |
| 15 | Public live URL(s) working from any browser |
| 16 | Full report + slides with real results |

---

## References Used for This Guide

- Malhotra, S., & Dixit, A. (2013). *An Effective Approach for News Article Summarization*. International Journal of Computer Applications, 75(17), 5-10. — Source for the keyword-weighted extractive baseline design in Phase 4 (title-word, named-entity, thematic-term, temporal, and positional features) and the extrinsic question-answering evaluation technique added as an option in Phase 9.
- Luhn, H. P. (1958). *The Automatic Creation of Literature Abstracts*. — Foundational term-frequency sentence-weighting method underlying the "thematic terms" feature; referenced via Malhotra & Dixit (2013).
- Edmundson, H. P. (1969). *New Methods in Automatic Extracting*. — Foundational work on title-term, cue-word, and location-based sentence scoring; referenced via Malhotra & Dixit (2013).
- Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries*. — Basis for the ROUGE-1/2/L metrics used throughout Phase 9.
- Lewis, M., Liu, Y., Goyal, N., et al. (2019). *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*. — Basis for the fine-tuned Transformer model in Phase 6.
- Zhang, J., Zhao, Y., Saleh, M., & Liu, P. J. (2020). *PEGASUS: Pre-training with Extracted Gap-sentences for Abstractive Summarization*. — Alternative pretrained model option for Phase 6.
- See, A., Liu, P. J., & Manning, C. D. (2017). *Get To The Point: Summarization with Pointer-Generator Networks*. — Relevant related-work citation for the abstractive vs. extractive discussion in Phase 5-6 and for your report's related-work section.

Cite these properly in your final report's Related Work section (Phase 16) — they give your baseline and model choices a grounded academic basis rather than looking like arbitrary tutorial picks.


##.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
