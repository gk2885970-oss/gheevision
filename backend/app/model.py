from pathlib import Path
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

CLASSES = ["heavy", "light", "moderate", "no_ghee"]
DISPLAY = {"no_ghee": "No Ghee", "light": "Light Ghee", "moderate": "Moderate Ghee", "heavy": "Heavy Ghee"}
WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "ghee_resnet18.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

_model = None
_model_error = None

def load_model():
    global _model, _model_error
    if _model is not None:
        return _model
    if not WEIGHTS.exists():
        _model_error = f"Trained weights not found at {WEIGHTS}. Train the model before enabling predictions."
        return None
    try:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        checkpoint = torch.load(WEIGHTS, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval().to(DEVICE)
        _model = model
        _model_error = None
        return _model
    except Exception as exc:
        _model_error = f"Could not load trained model: {exc}"
        return None

def model_status():
    ready = load_model() is not None
    return {"ready": ready, "weights_present": WEIGHTS.exists(), "device": str(DEVICE), "classes": [DISPLAY[x] for x in CLASSES], "message": "Model ready" if ready else (_model_error or "Model not trained")}

def predict(image: Image.Image):
    model = load_model()
    if model is None:
        raise RuntimeError(_model_error or "Model is not ready")
    x = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()
    best = max(range(len(probs)), key=probs.__getitem__)
    return {
        "class_id": best,
        "class_key": CLASSES[best],
        "label": DISPLAY[CLASSES[best]],
        "confidence": round(probs[best], 4),
        "probabilities": {DISPLAY[CLASSES[i]]: round(float(probs[i]), 4) for i in range(len(CLASSES))},
        "disclaimer": "This estimates visible surface appearance only; it does not measure the actual mass of ghee absorbed by the chapati."
    }
