import os
import pickle
import logging
from contextlib import asynccontextmanager
from typing import List

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# These imports will now work because the files exist!
from .config import OptimizedInferenceConfig
from .model import OptimizedInferenceMultimodalCharacterRecognizer
from .processor import OptimizedInferenceDataProcessor
from .recognition import SimplifiedRecognitionSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("handwriting")

MODEL_DIR = os.getenv("MODEL_DIR", "models")
state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading model...")
    config = OptimizedInferenceConfig()

    with open(os.path.join(MODEL_DIR, "vocabulary.pkl"), "rb") as f:
        vocab = pickle.load(f)
    idx_to_char = vocab["idx_to_char"]

    char_model = OptimizedInferenceMultimodalCharacterRecognizer(
        config, len(vocab["char_to_idx"])
    )
    char_model.load_state_dict(
        torch.load(os.path.join(MODEL_DIR, "model.pth"), map_location=config.DEVICE),
        strict=False,
    )
    char_model.eval()

    processor = OptimizedInferenceDataProcessor(config)
    state["recognition"] = SimplifiedRecognitionSystem(
        char_model, processor, idx_to_char, config
    )
    
    # Warmup
    dummy = {
        "temporal": torch.zeros(1, len(config.STROKE_FEATURES), config.MAX_LEN),
        "spatial_hog": torch.zeros(1, config.EXPECTED_HOG_SIZE),
        "image": torch.zeros(1, 3, config.IMG_SIZE, config.IMG_SIZE),
    }
    with torch.no_grad():
        char_model(dummy)
    
    logger.info("Warmup complete. Ready.")
    yield
    state.clear()

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class Point(BaseModel):
    x: float
    y: float
    timestamp: float

class StrokeRequest(BaseModel):
    strokes: List[List[Point]]

@app.get("/health")
def health():
    return {"status": "ok", "ready": "recognition" in state}

@app.post("/recognize")
def recognize(payload: StrokeRequest):
    if "recognition" not in state:
        raise HTTPException(503, "Model not loaded")
    strokes = [
        [{"x": p.x, "y": p.y, "timestamp": p.timestamp} for p in s]
        for s in payload.strokes if s
    ]
    if not strokes:
        raise HTTPException(400, "No strokes")
    
    word, chars, metrics = state["recognition"].recognize_word(strokes)
    return {"word": word, "characters": chars, "metrics": metrics}

STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))