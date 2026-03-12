# ──────────────────────────────────────────
#  main.py  —  FastAPI + MongoDB
#
#  RUN:
#      uvicorn main:app --host 0.0.0.0 --port 8000 --reload
# ──────────────────────────────────────────

import json
import os
from datetime import datetime

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from bson import ObjectId

from database import predictions_collection

app = FastAPI(
    title="Sentiment Analysis API — MongoDB",
    version="3.0.0"
)

# ─────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────
MODEL_PATH = r"D:\Avesh_Practice\practise_Finetuning\result\final_model"
MAX_LEN    = 64

print("\n🤖 Loading model ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

with open(os.path.join(MODEL_PATH, "label_map.json")) as f:
    maps     = json.load(f)
    id2label = {int(k): v for k, v in maps["id2label"].items()}

print(f"✅ Model ready! Labels: {list(id2label.values())}\n")

# ─────────────────────────────────────────
# Helper — convert MongoDB doc to dict
# MongoDB uses _id (ObjectId) — we convert
# it to a normal string for JSON response
# ─────────────────────────────────────────
def doc_to_dict(doc):
    doc["id"] = str(doc["_id"])   # ObjectId → string
    del doc["_id"]                # remove original _id
    return doc

# ─────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────
class TextRequest(BaseModel):
    text: str

    @field_validator("text")
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("❌ Text cannot be empty!")
        if len(value.strip()) < 2:
            raise ValueError("❌ Too short! At least 2 characters.")
        if len(value.strip()) > 500:
            raise ValueError("❌ Too long! Max 500 characters.")
        if value.strip().isdigit():
            raise ValueError("❌ Only numbers! Enter real text.")
        if not any(c.isalpha() for c in value):
            raise ValueError("❌ No real words found!")
        return value.strip()

class UpdateRequest(BaseModel):
    text: str

    @field_validator("text")
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("❌ Text cannot be empty!")
        if len(value.strip()) < 2:
            raise ValueError("❌ Too short!")
        if not any(c.isalpha() for c in value):
            raise ValueError("❌ No real words found!")
        return value.strip()

# ─────────────────────────────────────────
# Inference
# ─────────────────────────────────────────
def run_model(text: str):
    inputs = tokenizer(
        text, return_tensors="pt",
        truncation=True, max_length=MAX_LEN, padding=True,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    probs     = torch.softmax(logits, dim=-1).squeeze().tolist()
    pred_id   = int(torch.argmax(logits, dim=-1).item())
    sentiment = id2label[pred_id]
    scores    = {id2label[i]: round(p * 100, 2) for i, p in enumerate(probs)}
    return sentiment, scores


# ═════════════════════════════════════════
# C — CREATE  →  POST /predict
# ═════════════════════════════════════════
@app.post("/predict", status_code=201)
def create_prediction(request: TextRequest):
    """Predict sentiment and save to MongoDB"""
    sentiment, scores = run_model(request.text)

    # Build the document to save
    doc = {
        "text"       : request.text,
        "sentiment"  : sentiment,
        "confidence" : scores[sentiment],
        "scores"     : scores,
        "created_at" : datetime.utcnow()
    }

    # Insert into MongoDB collection
    result = predictions_collection.insert_one(doc)

    return {
        "id"         : str(result.inserted_id),
        "text"       : request.text,
        "sentiment"  : sentiment,
        "confidence" : scores[sentiment],
        "scores"     : scores,
        "message"    : "✅ Saved to MongoDB!"
    }


# ═════════════════════════════════════════
# R — READ ALL  →  GET /predictions
# ═════════════════════════════════════════
@app.get("/predictions")
def get_all_predictions():
    """Get all predictions from MongoDB"""
    docs = list(predictions_collection.find().sort("created_at", -1))

    if not docs:
        return {"message": "No predictions yet!", "data": []}

    return {
        "total": len(docs),
        "data" : [doc_to_dict(doc) for doc in docs]
    }


# ═════════════════════════════════════════
# R — READ ONE  →  GET /predictions/{id}
# ═════════════════════════════════════════
@app.get("/predictions/{prediction_id}")
def get_one_prediction(prediction_id: str):
    """Get one prediction by its MongoDB ID"""
    try:
        doc = predictions_collection.find_one({"_id": ObjectId(prediction_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="❌ Invalid ID format!")

    if not doc:
        raise HTTPException(status_code=404, detail=f"❌ No prediction with id={prediction_id}")

    return doc_to_dict(doc)


# ═════════════════════════════════════════
# U — UPDATE  →  PUT /predictions/{id}
# ═════════════════════════════════════════
@app.put("/predictions/{prediction_id}")
def update_prediction(prediction_id: str, request: UpdateRequest):
    """Update text — model re-runs on new text"""
    try:
        obj_id = ObjectId(prediction_id)
    except Exception:
        raise HTTPException(status_code=400, detail="❌ Invalid ID format!")

    doc = predictions_collection.find_one({"_id": obj_id})
    if not doc:
        raise HTTPException(status_code=404, detail=f"❌ No prediction with id={prediction_id}")

    sentiment, scores = run_model(request.text)

    predictions_collection.update_one(
        {"_id": obj_id},
        {"$set": {
            "text"       : request.text,
            "sentiment"  : sentiment,
            "confidence" : scores[sentiment],
            "scores"     : scores,
        }}
    )

    return {
        "message"   : f"✅ Updated successfully!",
        "id"        : prediction_id,
        "text"      : request.text,
        "sentiment" : sentiment,
        "confidence": scores[sentiment],
        "scores"    : scores,
    }


# ═════════════════════════════════════════
# D — DELETE ONE  →  DELETE /predictions/{id}
# ═════════════════════════════════════════
@app.delete("/predictions/{prediction_id}")
def delete_prediction(prediction_id: str):
    """Delete one prediction by ID"""
    try:
        obj_id = ObjectId(prediction_id)
    except Exception:
        raise HTTPException(status_code=400, detail="❌ Invalid ID format!")

    doc = predictions_collection.find_one({"_id": obj_id})
    if not doc:
        raise HTTPException(status_code=404, detail=f"❌ No prediction with id={prediction_id}")

    predictions_collection.delete_one({"_id": obj_id})
    return {
        "message"  : f"✅ Deleted successfully!",
        "deleted"  : {"id": prediction_id, "text": doc["text"]}
    }


# ═════════════════════════════════════════
# D — DELETE ALL  →  DELETE /predictions
# ═════════════════════════════════════════
@app.delete("/predictions")
def delete_all():
    """Delete ALL predictions"""
    count = predictions_collection.count_documents({})
    predictions_collection.delete_many({})
    return {"message": f"✅ Deleted all {count} predictions!"}


if __name__ == "__main__":
    print("🚀 Starting server ...")
    print("   Docs : http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)