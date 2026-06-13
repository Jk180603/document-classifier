from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import json
from transformers import DistilBertTokenizer

# Import model class
import sys
sys.path.insert(0, ".")
from src.model import DocumentClassifier

app = FastAPI(
    title="Document Classifier API",
    description="Classify documents using fine-tuned DistilBERT",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Load model ───────────────────────────────────────────────────────────────
DEVICE = torch.device("cpu")
checkpoint = torch.load("models/best_model.pt", map_location=DEVICE)
config = checkpoint["config"]
label_map = checkpoint["label_map"]
inv_label_map = {v: k for k, v in label_map.items()}

model = DocumentClassifier(num_classes=config["num_classes"]).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

tokenizer = DistilBertTokenizer.from_pretrained(config["model_name"])

with open("models/config.json") as f:
    metrics = json.load(f)

print(f"Model loaded. Classes: {list(label_map.keys())}")
print(f"Test accuracy: {metrics['test_accuracy']:.4f}")


class ClassifyRequest(BaseModel):
    text: str

class ClassifyResponse(BaseModel):
    category: str
    confidence: float
    all_scores: dict

@app.get("/")
def root():
    return {
        "message": "Document Classifier API",
        "model": config["model_name"],
        "categories": list(label_map.keys()),
        "accuracy": metrics["test_accuracy"]
    }

@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    encoding = tokenizer(
        req.text,
        truncation=True,
        padding="max_length",
        max_length=config["max_len"],
        return_tensors="pt"
    )

    with torch.no_grad():
        logits = model(
            encoding["input_ids"].to(DEVICE),
            encoding["attention_mask"].to(DEVICE)
        )
        probs = torch.softmax(logits, dim=1).squeeze()

    pred_idx = torch.argmax(probs).item()
    category = inv_label_map[pred_idx]
    confidence = probs[pred_idx].item()

    all_scores = {
        inv_label_map[i]: round(probs[i].item(), 4)
        for i in range(len(inv_label_map))
    }

    return ClassifyResponse(
        category=category,
        confidence=round(confidence, 4),
        all_scores=all_scores
    )

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}