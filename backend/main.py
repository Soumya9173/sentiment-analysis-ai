from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import string
import os
import sentry_sdk
from dotenv import load_dotenv

import os
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

sentry_sdk.init(
    dsn=os.getenv("SENTRY_DSN", ""),
    traces_sample_rate=1.0,
    environment=os.getenv("ENV", "development"),
)

app = FastAPI(title="Sentiment Analysis API")

@app.get("/sentry-debug")
async def trigger_error():
    division_by_zero = 1 / 0

# Setup CORS to allow requests from local frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all origins for dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Text Preprocessing functions matching training
def remove_punctuation(text: str) -> str:
    return text.translate(str.maketrans('', '', string.punctuation))

def remove_numbers(txt: str) -> str:
    return "".join([i for i in txt if not i.isdigit()])

def remove_emojis(txt: str) -> str:
    return "".join([i for i in txt if i.isascii()])

def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = remove_punctuation(text)
    text = remove_numbers(text)
    text = remove_emojis(text)
    return text

# Load models at startup
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
try:
    classifier = joblib.load(os.path.join(MODEL_DIR, 'sgd_model.joblib'))
    vectorizer = joblib.load(os.path.join(MODEL_DIR, 'tfidf_vectorizer.joblib'))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.joblib'))
    print("Models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    sentiment: str

@app.post("/predict", response_model=PredictResponse)
def predict_sentiment(request: PredictRequest):
    # 1. Preprocess
    clean_text = preprocess_text(request.text)
    
    # 2. Vectorize
    features = vectorizer.transform([clean_text])
    
    # 3. Predict
    pred_encoded = classifier.predict(features)
    
    # 4. Decode
    pred_label = label_encoder.inverse_transform(pred_encoded)[0]
    
    return PredictResponse(sentiment=pred_label)

# Mount the frontend directory as static files
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'frontend')
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

templates = Jinja2Templates(directory=frontend_dir)

@app.get("/")
def read_root(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request, "frontend_dsn": os.getenv("FRONTEND_SENTRY_DSN", "")}
    )
