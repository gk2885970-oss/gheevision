# GheeVision AI — Professional Web Application

A professional React + FastAPI rebuild of the existing GheeVision AI project. The interface and API scaffold are implemented. **The model is intentionally not enabled yet** because the source archive contains only five actual image files, while its CSV lists 15 original photographs and 1,462 total records (most are augmentation metadata rows). The missing images cannot be reconstructed from CSV rows.

## Architecture

```text
Browser / Mobile
      |
      v
React + Vite frontend  --------------------> Vercel (static hosting)
      |
      | HTTPS multipart/form-data
      v
FastAPI backend  --------------------------> Render (Docker web service)
      |
      +-- Image validation / RGB conversion
      +-- ResNet-18 inference service
      +-- Model status + prediction endpoints
      |
      v
PyTorch checkpoint: backend/models/ghee_resnet18.pth

Offline model development:
Verified labelled original chapati photos -> stratified original-image split ->
ResNet-18 transfer learning -> held-out evaluation -> checkpoint
```

### Current implementation boundary
- React professional dark/gold UI: implemented.
- FastAPI health, model-status and prediction endpoints: implemented.
- ResNet-18 inference loader: implemented; returns a clear not-ready response if weights are absent.
- Training script: implemented for manually verified labelled image folders.
- Chapati detector for full mixed-thali images: **not trained or implemented in this first milestone**. The current classifier expects a close-up chapati image. A detector needs its own annotated bounding-box dataset and evaluation.
- No random-weight predictions, fabricated accuracy, or synthetic labels are used.

## Run locally

### 1. Backend
Use Python 3.11. On an Apple Silicon Mac, PyTorch can use MPS when available; on NVIDIA systems it uses CUDA, otherwise CPU. In a terminal:

```bash
cd backend
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs
Health: http://localhost:8000/health

### 2. Frontend
Open a second terminal:

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Open the local Vite URL printed in the terminal (normally http://localhost:5173).

The UI can be explored before model training. Prediction stays disabled until a valid checkpoint exists.

## Dataset and training

1. Place **original, manually verified close-up chapati photos** into:
   - `data/labeled_images/no_ghee/`
   - `data/labeled_images/light/`
   - `data/labeled_images/moderate/`
   - `data/labeled_images/heavy/`
2. Use consistent label definitions. Ideally record applied ghee mass in grams during controlled capture. The labels represent visible surface appearance, not absorbed fat mass.
3. Aim for at least 100 distinct original photos per class as an initial dataset; 300–500+ per class is a stronger target. Diversity of chapatis, cameras, lighting and backgrounds matters more than creating many copies of a few photos.
4. Install training dependencies (backend requirements plus scikit-learn):

```bash
pip install scikit-learn
```

5. Run from project root:

```bash
python backend/training/train_classifier.py
```

The script uses ImageFolder classes in this exact order: `no_ghee`, `light`, `moderate`, `heavy`. It splits original files into train/validation/test before augmentation. Random augmentation is applied on-the-fly to training only. The held-out test report is written to `backend/test_report.json`; best validation checkpoint is saved to `backend/models/ghee_resnet18.pth`.

**Do not put augmented copies in the source folders.** The training script's minimum 20-per-class check is a technical guardrail, not a recommendation for a scientifically strong model. For a credible evaluation, collect many more independent originals and ideally split by capture session/person/chapati batch to prevent near-duplicate leakage.

## Deployment

### Backend — Render
- Create a new Web Service from this repository.
- Set root directory to `backend`.
- Choose Docker runtime (uses `backend/Dockerfile`).
- Health check path: `/health`.
- Set `CORS_ORIGINS` to the exact deployed Vercel origin, e.g. `https://your-app.vercel.app`.
- Ensure the trained checkpoint is present in `backend/models/` at build time, or use durable model-artifact storage and download it at startup. Do not commit large weights to Git if avoidable.
- A PyTorch CPU service needs sufficient RAM; choose an instance that can load the model comfortably. Free services may sleep and cold-start.

### Frontend — Vercel
- Import the repository into Vercel.
- Set root directory to `frontend`.
- Framework preset: Vite.
- Build command: `npm run build`.
- Output directory: `dist`.
- Environment variable: `VITE_API_URL=https://YOUR-RENDER-SERVICE.onrender.com`.
- Redeploy after changing environment variables.

## API

- `GET /health` — service liveness.
- `GET /api/v1/model/status` — checkpoint/model readiness and class names.
- `POST /api/v1/predict` — multipart field `file`; JPG/PNG/WEBP up to 10 MB. Returns class label, confidence, and class probabilities when a trained model is available. Returns HTTP 503 before that.

## Source dataset audit (from supplied GheeVision_AI.zip)

- `full_metadata.csv`: 1,462 rows.
- Metadata marks 15 rows as original, with class counts: no_ghee 2, light 3, moderate 5, heavy 5.
- The archive contains only five actual JPEGs in the relevant image folders: `img_0000_orig.jpg`, `img_0100_orig.jpg`, `img_0400_orig.jpg`, `img_0900_orig.jpg`, `img_1400_orig.jpg`.
- The other metadata-referenced original files and augmented image files are absent.
- The five files are retained in `data/raw_unverified/`; they are not automatically assigned to training folders because a reliable visual label verification has not been completed in this rebuild.

## Scientific limitation
An RGB photo can provide visual evidence such as sheen, highlights and visible surface deposits. It cannot directly measure the actual mass of ghee absorbed by the chapati. Report outputs as **estimated visible ghee-application class**, not grams or nutritional fat content.


## Hybrid dataset rebuild (added)
See `docs/HYBRID_DATASET_REBUILD.md` for the two-stream data design: public,
license-documented chapati/roti images for generic localization, and GheeVision-owned
controlled photos for verified ghee-application classes. The rebuild scripts are in
`scripts/`. Legacy metadata is not treated as verified ground truth. Five legacy JPGs
remain in `data/raw_unverified/`; they are not automatically assigned to training.
The classifier reads fixed capture-group-separated train/validation/test folders
prepared by `scripts/prepare_hybrid_classifier.py`. Augmentation is online and
training-only.

**Important:** this archive contains the rebuild pipeline and templates, not a newly
collected/downloaded public dataset or trained model. No data or accuracy is fabricated.

Public detector source selected: SOHL Multi-Dish Indian Food Detection Dataset (377 images; MIT license shown on its dataset card; class 0 combines chapati/naan/roti/paratha). See `data/hybrid/public_chapati/PUBLIC_DATASET.md`. Download on a networked machine with `pip install -r scripts/requirements-data.txt && python scripts/download_public_detector_dataset.py`.

Optional generic detector training: `pip install -r scripts/requirements-detector.txt && python scripts/train_public_chapati_detector.py` after the public dataset download. This checkpoint is not yet connected to the FastAPI prediction endpoint.


## User-owned 64-photo visual dataset (imported)

The 64 user photographs and their existing four-class visual labels are now included in `data/hybrid/own_ghee_images/` and `data/hybrid/labels/verified_ghee_labels.csv`. Distribution: no_ghee 37, light 4, moderate 15, heavy 8. See `docs/OWN_PHOTO_IMPORT.md` and `reports/own_photo_import_audit.json`.

**Training gate:** three visually related pairs have shared capture groups to reduce leakage. This leaves only three independent-looking light-class groups, below the preparation script's minimum of four groups per class. Add at least one more independent light-class photograph and review capture groups before running the split/training scripts. The dataset is highly imbalanced and should initially be treated as a pilot.
