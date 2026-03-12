from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import json
import os
import uvicorn


app = FastAPI()

# ─────────────────────────────────────────
# 1. Load model ONCE when server starts
# ─────────────────────────────────────────
MODEL_PATH = "D:/Avesh_Practice/practise_Finetuning/result/final_model"
MAX_LEN    = 64

print("\n🤖 Loading model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

with open(os.path.join(MODEL_PATH, "label_map.json")) as f:
    maps     = json.load(f)
    id2label = {int(k): v for k, v in maps["id2label"].items()}

print(f"✅ Model ready! Labels: {list(id2label.values())}\n")

# ─────────────────────────────────────────
# 2. Validation
# ─────────────────────────────────────────
class TextRequest(BaseModel):
    text: str

    @field_validator("text")
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("❌ Text cannot be empty!")
        if len(value.strip()) < 2:
            raise ValueError("❌ Text too short! At least 2 characters.")
        if len(value.strip()) > 500:
            raise ValueError("❌ Text too long! Max 500 characters.")
        if value.strip().isdigit():
            raise ValueError("❌ Only numbers! Please enter proper text.")
        if not any(c.isalpha() for c in value):
            raise ValueError("❌ No real words found! Please enter proper text.")
        return value.strip()

# ─────────────────────────────────────────
# 3. Predict endpoint
# ─────────────────────────────────────────
@app.post("/predict")
def predict(request: TextRequest):

    # Step A — Tokenize
    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
        padding=True,
    )

    # Step B — Run model
    with torch.no_grad():
        logits = model(**inputs).logits

    # Step C — Get prediction
    probs      = torch.softmax(logits, dim=-1).squeeze().tolist()
    pred_id    = int(torch.argmax(logits, dim=-1).item())
    sentiment  = id2label[pred_id]
    scores     = {id2label[i]: round(p * 100, 2) for i, p in enumerate(probs)}

    # Step D — Return result
    return {
        "text"      : request.text,
        "sentiment" : sentiment,
        "confidence": scores[sentiment],
        "scores"    : scores
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)