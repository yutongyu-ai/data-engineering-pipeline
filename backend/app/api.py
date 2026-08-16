import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel

from app.generation import run_pipeline
from app.bert_model import BertRatingClassifier

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "best.pt")
MODEL_PATH = os.path.abspath(MODEL_PATH)
MODEL_NAME = "bert-base-uncased"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_LABELS = 5  # 1-5 stars


def load_model():
    model = BertRatingClassifier(num_type_labels=NUM_LABELS)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

class ReviewRequest(BaseModel):
    text: str

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/predict")
def predict(review: ReviewRequest):
    result = run_pipeline(review.text, model)
    return result

