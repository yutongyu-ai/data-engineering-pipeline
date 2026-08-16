import torch
import torch.nn.functional as F
from transformers import BertTokenizer

from app.llm import generate_explanation_structured, generate_with_few_shot

MODEL_NAME = "bert-base-uncased"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

def get_prediction_and_confidence(text, model):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding='max_length',
        truncation=True,
        max_length=128
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs)

    probs = F.softmax(logits, dim=-1)
    pred_class = torch.argmax(probs, dim=-1).item()

    confidence = torch.max(probs, dim=-1).values.item()

    rating = pred_class + 1

    return rating, confidence

def run_pipeline(review, model):
    rating, confidence = get_prediction_and_confidence(review, model=model)

    if confidence > 0.7:
        explanation = generate_explanation_structured(review, rating)

        return {
            "rating": rating,
            "confidence": confidence,
            "strategy": "BERT",
            "details": explanation
        }
    else:
        result = generate_with_few_shot(review)

        return {
            "rating": result.get("rating", rating),  # fallback only if the LLM response is malformed
            "confidence": confidence,
            "strategy": "LLM",
            "details": result
        }