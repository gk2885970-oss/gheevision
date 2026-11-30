from io import BytesIO
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from .model import model_status, predict

app = FastAPI(title="GheeVision AI API", version="1.0.0", description="Visible ghee appearance classification API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in __import__('os').getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if x.strip()],
    allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"]
)
MAX_BYTES = 10 * 1024 * 1024

@app.get("/")
def root():
    return {"service": "GheeVision AI", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok", "service": "gheevision-api"}

@app.get("/api/v1/model/status")
def status():
    return model_status()

@app.post("/api/v1/predict")
async def classify(file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG or WEBP image.")
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")
    try:
        image = Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    state = model_status()
    if not state["ready"]:
        raise HTTPException(status_code=503, detail="The trained classifier is not installed yet. Add verified labelled data and train it first.")
    try:
        return predict(image)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
