# 📊 Review Rating Prediction System

A hybrid NLP system for **Amazon review star rating prediction**, combining a fine-tuned BERT model with an LLM-based fallback strategy. The system uses a **confidence-based routing mechanism** to dynamically balance accuracy, latency, and cost.

---

# 🚀 Key Features

## 🧠 Hybrid NLP Architecture
- Fine-tuned **BERT model** for fast and efficient inference
- **LLM fallback** for low-confidence or ambiguous inputs

## ⚖️ Confidence-Based Routing
- Dynamically selects between BERT and LLM
- Optimizes trade-offs between accuracy, speed, and cost

## 🧩 Few-Shot Prompt Engineering
- Carefully designed prompt templates for LLM inference
- Improves robustness on edge cases and unclear reviews

## 🌐 Full-Stack Deployment
- **FastAPI backend** for model serving
- **Streamlit frontend** for interactive UI
- Fully containerized using Docker

---

# 🏗️ System Architecture

```text
┌─────────────────────────┐
│   Streamlit Frontend     │  frontend/app.py
│   (review text input)    │
└────────────┬─────────────┘
             │ POST /predict {"text": "..."}
             ▼
┌─────────────────────────┐
│    FastAPI Backend       │  backend/app/api.py
└────────────┬─────────────┘
             │
             ▼
┌─────────────────────────┐
│   Fine-tuned BERT         │  backend/app/bert_model.py
│   bert-base-uncased       │  -> rating (1-5) + confidence
└────────────┬─────────────┘
             │
             ▼
     confidence >= 0.7 ?
      /               \
   yes                 no
    │                   │
    ▼                   ▼
┌────────────────┐  ┌──────────────────────────┐
│ Return BERT      │  │  LLM Fallback              │
│ rating directly  │  │  few-shot GPT-4o-mini      │
│ (fast path)      │  │  backend/app/llm.py        │
└────────────────┘  └──────────────────────────┘
```

## 1. Backend (FastAPI)
- Handles API requests
- Runs BERT inference pipeline
- Implements confidence-based routing logic
- Calls LLM fallback when needed

## 2. NLP Models
### BERT Model
- Primary classifier for review rating prediction
- Optimized for low latency inference

### LLM Fallback
- Activated for uncertain predictions
- Uses few-shot prompting for improved reasoning

## 3. Frontend (Streamlit)
- Simple web interface
- Accepts user review input
- Displays predicted star rating
- Shows which model was used (BERT or LLM)

---

# 📈 Evaluation Results

Baseline (TF-IDF + LogisticRegression) vs fine-tuned BERT, measured on a held-out **test set** (`backend/evaluate.py`) that neither model ever saw during training, BERT checkpoint selection, or hyperparameter search — see `backend/training/data.py` for the 80/10/10 train/val/test split:

| Model                                  | Accuracy | Macro-F1 | QWK   |
|-----------------------------------------|----------|----------|-------|
| Baseline (TF-IDF + LogisticRegression)  | 0.540    | 0.537    | 0.750 |
| Fine-tuned BERT                         | 0.644    | 0.643    | 0.861 |

QWK (quadratic weighted kappa) is reported alongside accuracy because star ratings are ordinal — predicting 4 instead of 5 is a smaller error than predicting 1 instead of 5, and QWK (unlike plain accuracy) penalizes those two mistakes differently.

BERT's hyperparameters (`lr`, `batch_size`) were chosen by a small grid search (`backend/training/search_hparams.py`, 8 configs: `lr ∈ {1e-5, 2e-5, 3e-5, 5e-5} × batch_size ∈ {32, 64}`, selected on val accuracy only) — full results in `reports/hparam_search_results.json`. The winning config (`lr=5e-5, batch_size=64`) was close to a wash against the untuned default on val accuracy, but did generalize to a real, if modest, improvement on the held-out test set (0.635 → 0.644) — a reminder that val-set ranking and test-set ranking aren't guaranteed to agree, which is exactly why test is only read once, at the end.

LLM fallback vs BERT, sampled on the subset of test-set reviews where BERT's confidence was below the 0.7 routing threshold (n=150 real OpenAI calls, `gpt-4o-mini`):

| | BERT accuracy | LLM accuracy | Avg LLM latency |
|---|---|---|---|
| Low-confidence subset | 0.500 | 0.500 | 1.12s |

On this genuinely-held-out low-confidence subset, BERT's accuracy drops well below its overall test accuracy (0.644) — confirming the confidence threshold is actually selecting the reviews BERT struggles with.

**LLM prompt iteration.** The fallback prompt (`backend/app/llm.py::generate_with_few_shot`) originally passed BERT's own predicted rating into the LLM's prompt as context. Inspecting the raw per-example LLM outputs showed this was anchoring the LLM: it copied BERT's rating 86% of the time, and on the subset where BERT was wrong, it copied BERT's wrong answer 81% of the time. Removing that rating from the prompt dropped the copy rate to ~57% and raised the correction rate on BERT's mistakes from 12% to 41% - a real behavioral fix (the LLM is now judging independently rather than rubber-stamping BERT), even though raw accuracy on this subset hovers around 0.50-0.52 run to run. Two follow-up attempts to improve accuracy further - a richer few-shot set (both hand-written and pulled from real labeled training reviews) and swapping to `gpt-4o` - were tried and reverted after evaluation showed no improvement or a regression, suggesting the remaining gap is closer to the task's inherent difficulty (ambiguous boundary ratings) than to a fixable prompt/model issue. `reports/threshold_sweep.png` gives the fuller picture of how the BERT/LLM split changes across confidence thresholds.

Full sweep of the confidence threshold (accuracy vs. % of traffic routed to the LLM) is in `reports/threshold_sweep.png`; confusion matrices are in `reports/*_confusion_matrix.png`.

---

# 📁 Project Structure

```text
project1/
│
├── backend/
│   ├── app/                 # FastAPI service (api.py, bert_model.py, generation.py, llm.py)
│   ├── training/            # data.py (shared train/val/test split), train_baseline.py (TF-IDF+LogReg), train_bert.py
│   ├── models/              # baseline_model.pkl, best.pt (generated, not committed)
│   ├── evaluate.py          # baseline vs BERT vs LLM fallback, on the held-out test split
│   └── Dockerfile
│
├── frontend/                # Streamlit UI (app.py)
├── notebook/                # data cleaning (review_processing.ipynb)
├── data/                    # Reviews.csv, cleaned_reviews.csv (generated, not committed)
├── reports/                 # evaluation_results.json, confusion matrices, threshold sweep plot
├── docker-compose.yml
└── README.md
```

---

# ▶️ Getting Started (reproduce from scratch)

Model weights and datasets are not committed to the repo (see `.gitignore`).
To go from a fresh clone to a running system:

```bash
# 1. Get the raw dataset: download "Reviews.csv" from
#    https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
#    and place it at data/Reviews.csv

# 2. Clean it into data/cleaned_reviews.csv
#    run notebook/review_processing.ipynb (or export it to a script)

# 3. Train the models
pip install -r backend/training/requirements.txt
python -m backend.training.train_baseline   # -> backend/models/baseline_model.pkl
python -m backend.training.train_bert        # -> backend/models/best.pt

# 4. Set your OpenAI key for the LLM fallback
echo "OPENAI_API_KEY=sk-..." > .env

# 5. Serve it (docker-compose mounts backend/models/ into the container)
docker-compose up --build
# backend: http://localhost:8000  |  frontend: http://localhost:8501
```
