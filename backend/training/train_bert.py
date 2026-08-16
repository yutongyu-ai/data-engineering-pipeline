import os
import torch
import torch.nn as nn
import yaml

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from transformers import BertTokenizer, get_linear_schedule_with_warmup

from backend.app.bert_model import BertRatingClassifier
from backend.training.data import load_splits


BASE_DIR = os.path.dirname(os.path.abspath(__file__))    # -> backend/training/
BACKEND_DIR = os.path.dirname(BASE_DIR)                  # -> backend/
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")
MODEL_PATH = os.path.join(BACKEND_DIR, "models", "best.pt")
MODEL_NAME = "bert-base-uncased"
NUM_LABELS = 5  # 1-5 stars

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)


def load_config(path=CONFIG_PATH):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def train(model, dataloader, optimizer, scheduler, loss_fn, scaler):
    model.train()
    total_loss = 0

    for input_ids, attention_mask, rating_labels in dataloader:
        input_ids = input_ids.to(DEVICE, non_blocking=True)
        attention_mask = attention_mask.to(DEVICE, non_blocking=True)
        rating_labels = rating_labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            rating_logits = model(input_ids, attention_mask)
            loss = loss_fn(rating_logits, rating_labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate(model, dataloader):
    model.eval()

    rating_preds_list = []
    rating_labels_list = []

    with torch.no_grad():
        for input_ids, attention_mask, rating_labels in dataloader:
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            rating_labels = rating_labels.to(DEVICE)

            rating_logits = model(input_ids, attention_mask)
            rating_preds_list.append(rating_logits.argmax(1).cpu())
            rating_labels_list.append(rating_labels.cpu())

    rating_preds = torch.cat(rating_preds_list).numpy()
    rating_labels = torch.cat(rating_labels_list).numpy()

    return rating_preds, rating_labels


def run_trial(config, save_path=MODEL_PATH):
    """Train one BERT model for this config, checkpointing to save_path
    whenever val accuracy improves. Returns (best_val_acc, best_val_f1)."""
    print(f"Config: {config}")

    # test_df is intentionally unused - reserved for evaluate.py
    train_df, val_df, _test_df = load_splits(samples_per_class=config["samples_per_class"])

    # labels are already 0-4; app/generation.py relies on predicted_class + 1 == rating
    train_rating = train_df["label"].to_numpy()
    val_rating = val_df["label"].to_numpy()

    train_encodings = tokenizer(
        train_df["text"].tolist(),
        padding='max_length',
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    val_encodings = tokenizer(
        val_df["text"].tolist(),
        padding='max_length',
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    train_dataset = TensorDataset(
        train_encodings["input_ids"],
        train_encodings["attention_mask"],
        torch.tensor(train_rating),
    )

    val_dataset = TensorDataset(
        val_encodings["input_ids"],
        val_encodings["attention_mask"],
        torch.tensor(val_rating),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=config["batch_size"], shuffle=True, pin_memory=USE_AMP
    )
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], pin_memory=USE_AMP)

    model = BertRatingClassifier(
        num_type_labels=NUM_LABELS
    )
    model.to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=config["lr"])
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    best_acc = 0
    best_f1 = 0
    torch.cuda.empty_cache()

    total_steps = len(train_loader) * config["epochs"]

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    for epoch in range(config["epochs"]):
        train_loss = train(model, train_loader, optimizer, scheduler, loss_fn, scaler)
        print(f"Epoch {epoch + 1} | Train Loss: {train_loss:.4f}")

        preds, labels = evaluate(model, val_loader)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='weighted')

        if acc > best_acc:
            best_acc = acc
            best_f1 = f1
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)

        print(f"Epoch {epoch + 1} | Val Acc: {acc:.4f} | F1: {f1:.4f}")

    print(f"\nBest Val Acc: {best_acc:.4f}")

    # release GPU memory for repeated calls from search_hparams.py
    del model
    torch.cuda.empty_cache()

    return best_acc, best_f1


def main(config):
    run_trial(config)


if __name__ == "__main__":
    main(load_config())
