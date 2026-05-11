import os
import torch
import pandas as pd
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from transformers import BertTokenizer, get_linear_schedule_with_warmup

from backend.app.bert_model import BertRatingClassifier


BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # -> src/
PROJECT_ROOT = os.path.dirname(BASE_DIR)  # -> project1/
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best.pt")
MODEL_NAME = "bert-base-uncased"
NUM_LABELS = 5  # 1-5 stars

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. 加载 tokenizer
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

# 2. 重建模型结构
model = BertRatingClassifier(
        num_type_labels=NUM_LABELS
)

# Train
def train(model, dataloader, optimizer, scheduler, loss_fn):
    model.train()
    total_loss = 0

    for input_ids, attention_mask, rating_labels in dataloader:
        input_ids = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        rating_labels = rating_labels.to(DEVICE)
        rating_logits = model(input_ids, attention_mask)
        loss = loss_fn(rating_logits, rating_labels)

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += loss.item()
    return total_loss / len(dataloader)

# Evaluate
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



def main():
    # -----------------------------
    # load data
    # -----------------------------
    df = pd.read_csv("../data/cleaned_reviews.csv")

    # -----------------------------
    # train / val split
    # -----------------------------
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

    # -----------------------------
    # transform train and val
    # -----------------------------
    rating_encoder = LabelEncoder()

    train_rating = rating_encoder.fit_transform(train_df["label"])
    val_rating = rating_encoder.transform(val_df["label"])

    # -----------------------------
    # Tokenize reviews
    # -----------------------------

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

    # -----------------------------
    # Prepare dataset & dataloader
    # -----------------------------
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

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)
    # -----------------------------
    # Model
    # -----------------------------
    model = BertRatingClassifier(
        num_type_labels=len(rating_encoder.classes_)
    )
    model.to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=2e-5)
    loss_fn = nn.CrossEntropyLoss()

    # -----------------------------
    # Train
    # -----------------------------
    epochs = 3
    best_acc = 0
    torch.cuda.empty_cache()

    total_steps = len(train_loader) * epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    for epoch in range(epochs):
        train_loss = train(model, train_loader, optimizer, scheduler, loss_fn)
        print(f"Epoch {epoch + 1} | Train Loss: {train_loss:.4f}")

        preds, labels = evaluate(model, val_loader)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='weighted')

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "../models/best.pt")

        print(f"Epoch {epoch + 1} | Val Acc: {acc:.4f} | F1: {f1:.4f}")

    # # =====================
    # # Evaluate
    # # =====================
    # rating_preds, rating_labels = evaluate(model, val_loader)
    #
    # print("\n===== Ticket Type F1 =====")
    # print(f1_score(rating_labels, rating_preds, average='weighted'))
    #
    #
    # print("\n===== Ticket Type Accuracy =====")
    # print(accuracy_score(rating_labels, rating_preds))


if __name__ == "__main__":
    main()

