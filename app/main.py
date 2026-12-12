import os
import pickle
import logging
from contextlib import asynccontextmanager
from typing import List, Dict, Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .config import OptimizedInferenceConfig
from .model import OptimizedInferenceMultimodalCharacterRecognizer
from .processor import OptimizedInferenceDataProcessor
from .recognition import SimplifiedRecognitionSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("handwriting")

MODEL_DIR = os.getenv("MODEL_DIR", "models")
state: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading model...")
    config = OptimizedInferenceConfig()

    # 1. Load Vocabulary
    vocab_path = os.path.join(MODEL_DIR, "vocabulary.pkl")
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    idx_to_char = vocab["idx_to_char"]

    # 2. Load Custom Model (No T5)
    model_path = os.path.join(MODEL_DIR, "model.pth")
    char_model = OptimizedInferenceMultimodalCharacterRecognizer(
        config, len(vocab["char_to_idx"])
    )
    
    # Load weights (strict=False handles minor non-breaking architecture differences)
    char_model.load_state_dict(
        torch.load(model_path, map_location=config.DEVICE), 
        strict=False
    )
    char_model.eval()

    # 3. Initialize Processor and Recognition System
    processor = OptimizedInferenceDataProcessor(config)
    state["recognition"] = SimplifiedRecognitionSystem(
        char_model, processor, idx_to_char, config
    )

    # 4. Warmup with all 6 features (prevents slow first request)
    logger.info("Running warmup...")
    dummy = {
        "temporal": torch.zeros(1, len(config.STROKE_FEATURES), config.MAX_LEN),
        "spatial_hog": torch.zeros(1, config.EXPECTED_HOG_SIZE),
        "spatial_zoning": torch.zeros(1, 64),
        "spatial_moments": torch.zeros(1, 6),
        "aggregate": torch.zeros(1, len(config.AGGREGATE_FEATURES)),
        "image": torch.zeros(1, 3, config.IMG_SIZE, config.IMG_SIZE),
    }
    with torch.no_grad():
        char_model(dummy)
    
    logger.info("Warmup complete. Ready.")
    yield
    state.clear()

app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# --- Pydantic Schemas ---
class Point(BaseModel):
    x: float
    y: float
    timestamp: float

class StrokeRequest(BaseModel):
    strokes: List[List[Point]]

class CharacterResult(BaseModel):
    character: str
    confidence: float
    position: int
    stroke_count: int

class RecognitionResponse(BaseModel):
    word: str
    characters: List[CharacterResult]
    metrics: Dict[str, Any]

# --- Endpoints ---
@app.get("/health")
def health():
    return {"status": "ok", "ready": "recognition" in state}

@app.post("/recognize", response_model=RecognitionResponse)
def recognize(payload: StrokeRequest):
    if "recognition" not in state:
        raise HTTPException(503, "Model not loaded")
    
    # Convert Pydantic objects to standard dictionaries
    strokes = [
        [{"x": p.x, "y": p.y, "timestamp": p.timestamp} for p in s]
        for s in payload.strokes if s
    ]
    if not strokes:
        raise HTTPException(400, "No strokes provided")
    
    try:
        word, chars, metrics = state["recognition"].recognize_word(strokes)
    except Exception as e:
        logger.exception("Recognition failed")
        raise HTTPException(500, str(e))
        
    return {"word": word, "characters": chars, "metrics": metrics}

# --- Serve Frontend ---
STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))