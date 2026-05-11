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

# 📁 Project Structure

```text
project/
│
├── backend/                 # FastAPI backend service
│   ├── app/
│   ├── models/
│   └── main.py
│
├── frontend/               # Streamlit UI
│   ├── app.py
│
├── prompts/                # Few-shot prompt templates
├── docker-compose.yml
├── requirements.txt
└── README.md
