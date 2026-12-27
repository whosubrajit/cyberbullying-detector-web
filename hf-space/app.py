import html
import os
import re
import time
from typing import Dict

import emoji
import joblib
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_CLASSES = [
    "age",
    "ethnicity",
    "gender",
    "not_cyberbullying",
    "other_cyberbullying",
    "religion",
]


def normalize_tweet(text: str) -> str:
    """Exact 10-step tweet normalizer from Cell 25 of merged_cyberbullying_2.ipynb."""
    if not isinstance(text, str):
        return ""

    # 1. Decode HTML entities (&amp; -> &, &#128514; -> 😂)
    text = html.unescape(text)

    # 2. Convert Unicode emojis to readable tokens (😂 -> " emoji_face_with_tears_of_joy ")
    text = emoji.demojize(text, delimiters=(" emoji_", " "))

    # 3. Remove retweet markers ("RT @user:" or standalone "RT")
    text = re.sub(r"\bRT\s+@\w+:?\s*", "", text)
    text = re.sub(r"\bRT\b", "", text)

    # 4. Replace URLs with <url>
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)

    # 5. Replace @mentions with <user>
    text = re.sub(r"@\w+", " <user> ", text)

    # 6. Split camelCase hashtags and strip '#'
    text = re.sub(
        r"#(\w+)",
        lambda m: " " + re.sub(r"([a-z])([A-Z])", r"\1 \2", m.group(1)) + " ",
        text,
    )

    # 7. Lowercase (after camelCase hashtag splitting)
    text = text.lower()

    # 8. Replace common text emoticons
    emoticon_map = {
        ":)": "emoticon_smile",
        ":-)": "emoticon_smile",
        ":d": "emoticon_laugh",
        ":-d": "emoticon_laugh",
        ":(": "emoticon_sad",
        ":-(": "emoticon_sad",
        ":p": "emoticon_tongue",
        ":-p": "emoticon_tongue",
        ";)": "emoticon_wink",
        ";-)": "emoticon_wink",
        ":/": "emoticon_skeptical",
        ":\\": "emoticon_skeptical",
        ":|": "emoticon_neutral",
        "<3": "emoticon_heart",
    }
    for em, token in emoticon_map.items():
        text = re.sub(rf"(?<!\w){re.escape(em)}(?!\w)", f" {token} ", text)

    # 9. Collapse elongated characters (3+ repeats -> 2 repeats)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    # 10. Collapse whitespace & trim
    return re.sub(r"\s+", " ", text).strip()


MODEL_SOURCE = os.environ.get("HF_MODEL_ID") or os.environ.get("MODEL_DIR", "./best_model")
HF_TOKEN = os.environ.get("HF_TOKEN") or None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(
    title="Cyberbullying BERT-base Inference API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
tokenizer = None
classes = DEFAULT_CLASSES


@app.on_event("startup")
def load_artifacts():
    global model, tokenizer, classes

    token_kwargs = {"token": HF_TOKEN} if HF_TOKEN else {}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_SOURCE, **token_kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_SOURCE, **token_kwargs
    ).to(DEVICE)
    model.eval()

    # Prefer label_encoder.joblib if present locally; else config.id2label; else default sorted classes
    le_path = os.path.join(MODEL_SOURCE, "label_encoder.joblib")
    if os.path.isfile(le_path):
        le = joblib.load(le_path)
        classes = list(le.classes_)
    elif hasattr(model.config, "id2label") and len(model.config.id2label) == 6:
        ordered = [model.config.id2label[i] for i in range(6)]
        if not ordered[0].startswith("LABEL_"):
            classes = ordered


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class PredictResponse(BaseModel):
    input_text: str
    normalized_text: str
    prediction: str
    confidence: float
    probabilities: Dict[str, float]
    latency_ms: int


@app.get("/")
@app.get("/health")
def health():
    return {
        "ok": True,
        "model_source": MODEL_SOURCE,
        "device": str(DEVICE),
        "classes": classes,
        "loaded": model is not None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    t0 = time.perf_counter()
    cleaned = normalize_tweet(req.text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Input text is empty after normalization.")

    inputs = tokenizer(
        cleaned,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        pred_id = int(torch.argmax(probs).item())
        confidence = round(float(probs[pred_id].item()), 4)

    all_probs = {
        cls: round(float(probs[i].item()), 4)
        for i, cls in enumerate(classes)
    }

    return PredictResponse(
        input_text=req.text,
        normalized_text=cleaned,
        prediction=classes[pred_id],
        confidence=confidence,
        probabilities=all_probs,
        latency_ms=int((time.perf_counter() - t0) * 1000),
    )
