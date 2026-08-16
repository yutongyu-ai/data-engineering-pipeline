"""Grid search over learning rate x batch size for train_bert.py.

Trials are compared on val accuracy only; only the winning checkpoint is
kept as backend/models/best.pt.

Usage (from project root): python -m backend.training.search_hparams
"""
import itertools
import json
import os
import shutil

from backend.training.train_bert import BACKEND_DIR, MODEL_PATH, load_config, run_trial

PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
RESULTS_PATH = os.path.join(REPORTS_DIR, "hparam_search_results.json")
SEARCH_DIR = os.path.join(BACKEND_DIR, "models", "search")

LR_GRID = [1e-5, 2e-5, 3e-5, 5e-5]
BATCH_SIZE_GRID = [32, 64]
SEARCH_EPOCHS = 4


def main():
    os.makedirs(SEARCH_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    base_config = load_config()
    grid = list(itertools.product(LR_GRID, BATCH_SIZE_GRID))
    results = []

    for i, (lr, batch_size) in enumerate(grid):
        config = {**base_config, "lr": lr, "batch_size": batch_size, "epochs": SEARCH_EPOCHS}
        trial_path = os.path.join(SEARCH_DIR, f"trial_{i}.pt")

        print(f"\n=== Trial {i + 1}/{len(grid)}: lr={lr}, batch_size={batch_size} ===")
        val_acc, val_f1 = run_trial(config, save_path=trial_path)

        results.append({
            "trial": i,
            "config": config,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "checkpoint": trial_path,
        })

    results.sort(key=lambda r: r["val_acc"], reverse=True)

    print("\n=== Search results (best val_acc first) ===")
    for r in results:
        c = r["config"]
        print(f"lr={c['lr']:.0e}  batch_size={c['batch_size']}  "
              f"val_acc={r['val_acc']:.4f}  val_f1={r['val_f1']:.4f}")

    best = results[0]
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    shutil.copy(best["checkpoint"], MODEL_PATH)
    print(f"\nBest config: lr={best['config']['lr']:.0e}, batch_size={best['config']['batch_size']} "
          f"(val_acc={best['val_acc']:.4f})")
    print(f"Copied winning checkpoint to {MODEL_PATH}")
    print(f"Update backend/training/config.yaml's lr/batch_size to match "
          f"to make this the default for future single-run training.")

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved full results to {RESULTS_PATH}")

    shutil.rmtree(SEARCH_DIR)


if __name__ == "__main__":
    main()
