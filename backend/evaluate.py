"""
Evaluates baseline vs BERT on the held-out test split, sweeps the LLM
routing threshold, and sample-tests the LLM fallback (real OpenAI calls).

Usage (from project root): python -m backend.evaluate
"""
import os

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)


def _load_dotenv():
    """Load .env before app.llm constructs the OpenAI client."""
    env_path = os.path.join(PROJECT_ROOT, ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

import json
import time

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from transformers import BertTokenizer

from backend.app.bert_model import BertRatingClassifier
from backend.app.llm import generate_with_few_shot
from backend.training.data import load_splits
from backend.training.train_bert import MODEL_NAME as BERT_MODEL_NAME

BASELINE_PATH = os.path.join(BACKEND_DIR, "models", "baseline_model.pkl")
BERT_PATH = os.path.join(BACKEND_DIR, "models", "best.pt")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LLM_SAMPLE_SIZE = 150  # cap real LLM calls to control cost/time
ROUTING_THRESHOLD = 0.7  # matches app/generation.py


def eval_baseline(test_df):
    bundle = joblib.load(BASELINE_PATH)
    clf, vectorizer = bundle["model"], bundle["vectorizer"]
    X_test = vectorizer.transform(test_df["text"])
    return clf.predict(X_test)


def eval_bert(test_df):
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
    model = BertRatingClassifier(num_type_labels=5)
    model.load_state_dict(torch.load(BERT_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    preds, confidences = [], []
    batch_size = 32
    texts = test_df["text"].tolist()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            enc = tokenizer(
                batch_texts, padding="max_length", truncation=True,
                max_length=128, return_tensors="pt"
            )
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            logits = model(enc["input_ids"], enc["attention_mask"])
            probs = F.softmax(logits, dim=-1)
            batch_conf, batch_pred = torch.max(probs, dim=-1)
            preds.extend(batch_pred.cpu().tolist())
            confidences.extend(batch_conf.cpu().tolist())
    return np.array(preds), np.array(confidences)


def report_metrics(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"QWK:      {qwk:.4f}")
    return {"accuracy": acc, "macro_f1": macro_f1, "qwk": qwk}


def plot_confusion_matrix(y_true, y_pred, title, path):
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_xticklabels([1, 2, 3, 4, 5])
    ax.set_yticks(range(5))
    ax.set_yticklabels([1, 2, 3, 4, 5])
    ax.set_xlabel("Predicted rating")
    ax.set_ylabel("True rating")
    ax.set_title(title)
    for i in range(5):
        for j in range(5):
            ax.text(
                j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def threshold_sweep(y_true, bert_preds, confidences):
    thresholds = np.arange(0.3, 1.0, 0.05)
    rows = []
    for t in thresholds:
        confident_mask = confidences >= t
        n_llm = int((~confident_mask).sum())
        acc_confident = (
            accuracy_score(y_true[confident_mask], bert_preds[confident_mask])
            if confident_mask.sum() > 0 else float("nan")
        )
        rows.append({
            "threshold": round(float(t), 2),
            "llm_call_pct": round(100 * n_llm / len(y_true), 2),
            "bert_only_acc_on_confident_subset": round(float(acc_confident), 4),
        })
    return rows


def plot_threshold_sweep(rows, path):
    import matplotlib.pyplot as plt

    thresholds = [r["threshold"] for r in rows]
    llm_pct = [r["llm_call_pct"] for r in rows]
    acc = [r["bert_only_acc_on_confident_subset"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(thresholds, llm_pct, marker="o", color="tab:red", label="% routed to LLM")
    ax1.set_xlabel("Confidence threshold")
    ax1.set_ylabel("% samples routed to LLM", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    ax2 = ax1.twinx()
    ax2.plot(thresholds, acc, marker="s", color="tab:blue", label="BERT acc on confident subset")
    ax2.set_ylabel("BERT accuracy on confident subset", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    ax1.axvline(ROUTING_THRESHOLD, color="gray", linestyle="--", linewidth=1)
    fig.suptitle("Confidence threshold sweep (dashed line = current 0.7 threshold)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sample_llm_vs_bert(test_df, bert_preds, confidences, y_true, threshold=ROUTING_THRESHOLD):
    low_conf_idx = np.where(confidences < threshold)[0]
    if len(low_conf_idx) == 0:
        print("No low-confidence samples at this threshold; skipping LLM sample test.")
        return None

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(
        low_conf_idx, size=min(LLM_SAMPLE_SIZE, len(low_conf_idx)), replace=False
    )

    bert_correct = 0
    llm_correct = 0
    llm_latencies = []
    errors = []
    all_records = []
    agreed_with_seed = 0

    for idx in sample_idx:
        text = test_df.iloc[idx]["text"]
        true_rating = int(y_true[idx]) + 1
        bert_rating = int(bert_preds[idx]) + 1
        bert_correct += int(bert_rating == true_rating)

        start = time.time()
        try:
            result = generate_with_few_shot(text)
            llm_rating = int(result.get("rating", bert_rating))
        except Exception as e:
            llm_rating = None
            result = {"error": str(e)}
        llm_latencies.append(time.time() - start)

        llm_hit = llm_rating == true_rating
        llm_correct += int(bool(llm_hit))
        if llm_rating == bert_rating:
            agreed_with_seed += 1

        record = {
            "text": text[:200],
            "true_rating": true_rating,
            "bert_rating": bert_rating,
            "bert_confidence": round(float(confidences[idx]), 3),
            "llm_rating": llm_rating,
            "llm_sentiment": result.get("sentiment"),
        }
        all_records.append(record)
        if bert_rating != true_rating or not llm_hit:
            errors.append(record)

    n = len(sample_idx)
    summary = {
        "n_samples": n,
        "bert_accuracy_on_hard_subset": round(bert_correct / n, 4),
        "llm_accuracy_on_hard_subset": round(llm_correct / n, 4),
        "avg_llm_latency_sec": round(float(np.mean(llm_latencies)), 3),
        "llm_rating_equals_bert_seed_pct": round(100 * agreed_with_seed / n, 2),
    }
    print("\n=== LLM fallback vs BERT on low-confidence subset ===")
    print(json.dumps(summary, indent=2))
    return summary, errors, all_records


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    _train_df, _val_df, test_df = load_splits()
    y_true = test_df["label"].to_numpy()
    print(f"Test set size: {len(test_df)}")

    baseline_preds = eval_baseline(test_df)
    bert_preds, confidences = eval_bert(test_df)

    results = {
        "baseline": report_metrics("Baseline (TF-IDF + LogisticRegression)", y_true, baseline_preds),
        "bert": report_metrics("BERT (fine-tuned)", y_true, bert_preds),
    }

    plot_confusion_matrix(
        y_true, bert_preds, "BERT confusion matrix",
        os.path.join(REPORTS_DIR, "bert_confusion_matrix.png"),
    )
    plot_confusion_matrix(
        y_true, baseline_preds, "Baseline confusion matrix",
        os.path.join(REPORTS_DIR, "baseline_confusion_matrix.png"),
    )

    sweep_rows = threshold_sweep(y_true, bert_preds, confidences)
    results["threshold_sweep"] = sweep_rows
    plot_threshold_sweep(sweep_rows, os.path.join(REPORTS_DIR, "threshold_sweep.png"))

    llm_result = sample_llm_vs_bert(test_df, bert_preds, confidences, y_true)
    if llm_result:
        summary, errors, all_records = llm_result
        results["llm_vs_bert_hard_subset"] = summary
        results["error_examples"] = errors[:15]
        with open(os.path.join(REPORTS_DIR, "llm_vs_bert_raw.json"), "w", encoding="utf-8") as f:
            json.dump(all_records, f, indent=2, ensure_ascii=False)

    with open(os.path.join(REPORTS_DIR, "evaluation_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved report artifacts to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
