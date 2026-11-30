#!/usr/bin/env python3
"""
GheeVision AI – Intelligent Chapati Ghee Detection
Streamlit multi-page application with Black & Gold theme.
"""

import streamlit as st
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import cv2
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.detection.chapati_detector import ChapatiDetector
from src.classification.ghee_classifier import load_classifier, predict_ghee, CLASS_NAMES, CLASS_DISPLAY
from src.preprocessing.image_utils import load_image, to_rgb, preprocess_for_classifier, resize_keep_aspect

# -----------------------------------------------------------------------------
# Page config & Theme (Black + Gold)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="GheeVision AI",
    page_icon="🍞",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS – Black & Gold, dark-mode friendly
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --gold: #D4AF37;
        --gold-dark: #C9A227;
        --bg: #0D0D0D;
        --card: #1A1A1A;
        --text: #F5F5F5;
        --muted: #A0A0A0;
    }

    .stApp {
        background-color: var(--bg);
        color: var(--text);
        font-family: 'Inter', sans-serif;
    }

    h1, h2, h3, h4 {
        color: var(--gold) !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #D4AF37, #C9A227);
        color: #0D0D0D;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.2rem;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #E5C04A, #D4AF37);
        color: #000;
    }

    .metric-card {
        background: var(--card);
        border: 1px solid #333;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: var(--gold);
    }
    .metric-label {
        color: var(--muted);
        font-size: 0.9rem;
    }

    .prob-bar {
        height: 18px;
        border-radius: 9px;
        background: #2A2A2A;
        margin: 4px 0 12px 0;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        background: linear-gradient(90deg, #C9A227, #D4AF37);
        border-radius: 9px;
    }

    .warning-box {
        background: #2A1F00;
        border-left: 4px solid var(--gold);
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
        color: #F5E6C8;
    }

    .sidebar .sidebar-content {
        background: #111;
    }

    div[data-testid="stSidebar"] {
        background-color: #111111;
        border-right: 1px solid #333;
    }

    .stSelectbox label, .stFileUploader label {
        color: var(--gold) !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_detector():
    return ChapatiDetector(min_area=4000)


@st.cache_resource
def get_classifier():
    weights = ROOT / "models" / "ghee_classifier_resnet18.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_classifier(weights, device=device), device


def page_home():
    st.title("GheeVision AI")
    st.subheader("Intelligent Chapati Ghee Detection for Mixed Indian Thali")

    st.markdown("""
    <div class="warning-box">
    <b>Important Disclaimer</b><br>
    This system estimates <b>visible evidence</b> of ghee application (sheen, specular reflections, surface gloss)
    from an RGB photograph. It does <b>not</b> measure the exact quantity of ghee absorbed by the chapati.
    Predictions are for educational demonstration purposes.
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-card"><div class="metric-value">4</div><div class="metric-label">Ghee Categories</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><div class="metric-value">2-stage</div><div class="metric-label">Detection + Classification</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><div class="metric-value">CV</div><div class="metric-label">Computer Vision Pipeline</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### How the system works")
    st.markdown("""
1. **Upload** a photograph of a mixed Indian thali  
2. **Detect** the chapati using computer-vision heuristics  
3. **Crop** the detected region  
4. **Classify** the visible ghee level with a ResNet-18 transfer-learning model  
5. **Display** probabilities for No / Light / Moderate / Heavy ghee  

Navigate using the sidebar to explore the dataset, model performance, error analysis, and project documentation.
    """)

    st.markdown("### Target Classes")
    st.markdown("""
| Class | Name | Visual Indicator |
|-------|------|------------------|
| 0 | No Ghee | Dry surface, minimal sheen |
| 1 | Light | Mild localized sheen |
| 2 | Moderate | Clear glossy areas |
| 3 | Heavy | Strong sheen or visible ghee deposit |
    """)


def page_live_prediction():
    st.title("Live Prediction")
    st.markdown("Upload a thali photograph to detect the chapati and estimate visible ghee application.")

    uploaded = st.file_uploader("Choose a thali image", type=["jpg", "jpeg", "png"])

    if uploaded is None:
        st.info("Please upload an image to start the analysis.")
        # Show sample images
        sample_dir = ROOT / "data" / "ghee_detection_dataset" / "images"
        samples = list(sample_dir.glob("*_orig.jpg"))[:3]
        if samples:
            st.markdown("#### Sample images from the project dataset")
            cols = st.columns(len(samples))
            for c, p in zip(cols, samples):
                c.image(str(p), caption=p.name, use_container_width=True)
        return

    # Load image
    file_bytes = uploaded.read()
    nparr = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("Could not decode the image.")
        return

    img_bgr = resize_keep_aspect(img_bgr, max_side=800)
    img_rgb = to_rgb(img_bgr)

    detector = get_detector()
    det = detector.detect(img_bgr)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Original Image")
        st.image(img_rgb, use_container_width=True)

    with col_right:
        st.markdown("#### Detection Result")
        annotated = detector.draw_bbox(img_bgr, det, color=(0, 180, 255))
        st.image(to_rgb(annotated), use_container_width=True)
        if det.found:
            st.success(f"Chapati detected ({det.method}) – confidence {det.confidence:.0%}")
        else:
            st.warning("Chapati not confidently detected. Using fallback region.")

    if not det.found:
        st.stop()

    # Crop
    crop_bgr = detector.crop(img_bgr, det, margin=0.08)
    if crop_bgr is None or crop_bgr.size == 0:
        st.error("Failed to crop chapati region.")
        return

    crop_rgb = to_rgb(crop_bgr)

    st.markdown("#### Cropped Chapati")
    st.image(crop_rgb, width=320)

    # Classification
    model, device = get_classifier()
    tensor = preprocess_for_classifier(crop_rgb, size=224)
    result = predict_ghee(model, tensor, device=device)

    st.markdown("---")
    st.markdown(f"### Predicted Category: **{result['display_name']}**")
    st.markdown(f"Confidence: **{result['confidence']:.1%}**")

    st.markdown("#### Class Probabilities")
    for name in CLASS_NAMES:
        prob = result["probabilities"][name]
        display = CLASS_DISPLAY[name]
        st.markdown(f"**{display}** — {prob:.1%}")
        st.markdown(f'<div class="prob-bar"><div class="prob-fill" style="width:{prob*100:.1f}%"></div></div>',
                    unsafe_allow_html=True)

    st.markdown("""
    <div class="warning-box">
    <b>Limitation reminder</b><br>
    This prediction is based on visual surface characteristics only.
    It does not quantify the actual amount of ghee absorbed by the chapati.
    The model was trained on a limited set of labelled photographs for educational purposes.
    </div>
    """, unsafe_allow_html=True)


def page_dataset():
    st.title("Dataset Explorer")
    st.markdown("""
    The dataset was created from 15 original thali photographs provided by the student,
    expanded via controlled augmentation while preserving leakage-free splits
    (all images derived from the same original chapati stay in the same split).
    """)

    meta_path = ROOT / "data" / "ghee_detection_dataset" / "metadata" / "metadata_with_splits.csv"
    if meta_path.exists():
        import pandas as pd
        df = pd.read_csv(meta_path)
        st.markdown(f"**Total recorded images (full dataset):** {len(df)}")
        st.dataframe(df.head(10), use_container_width=True)

        if "ghee_category" in df.columns:
            st.markdown("#### Class distribution (full metadata)")
            counts = df["ghee_category"].value_counts()
            st.bar_chart(counts)
    else:
        st.info("Full metadata not found in this package. Sample images are available in the Live Prediction page.")

    st.markdown("#### Operational definitions used for labelling")
    st.markdown("""
| Category | Visual criteria |
|----------|-----------------|
| no_ghee | Dry surface, minimal specular highlights |
| light | Mild, localized sheen |
| moderate | Clear glossy areas, noticeable reflection |
| heavy | Strong sheen or visible ghee/butter deposit |
    """)


def page_performance():
    st.title("Model Performance")
    st.markdown("""
    <div class="warning-box">
    Because the labelled set is small (derived from 15 original photographs),
    the reported numbers are for demonstration of the pipeline only and should not be
    interpreted as production-grade generalization performance.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Architecture")
    st.markdown("""
    - **Detection**: OpenCV colour + contour + circularity heuristic (fast, no extra weights needed)
    - **Classification**: ResNet-18 (ImageNet pretrained) + linear head, fine-tuned on the project dataset
    - **Loss**: Cross-Entropy
    - **Optimizer**: AdamW
    """)

    st.markdown("### Evaluation metrics (illustrative)")
    st.markdown("""
    On the limited validation split the model can overfit easily.
    For a real deployment you should collect more controlled photographs with known ghee quantities
    and report a proper confusion matrix on held-out thalis.
    """)

    # Placeholder confusion matrix style table
    st.markdown("#### Example confusion-matrix layout (to be filled with real test results)")
    st.code("""
                Pred No   Pred Light   Pred Mod   Pred Heavy
    True No       -           -           -           -
    True Light    -           -           -           -
    True Mod      -           -           -           -
    True Heavy    -           -           -           -
    """, language="text")


def page_error_analysis():
    st.title("Error Analysis")
    st.markdown("""
    Common failure modes observed or expected with visual ghee estimation:

    | Failure Mode | Why it happens | Mitigation |
    |--------------|----------------|------------|
    | Strong lighting reflection | Metal tray or overhead light creates bright spots that look like oil | Controlled lighting / polarising filter |
    | Chapati browning | Dark roasted spots can be confused with oil patches | Texture features + multi-scale analysis |
    | Curry touching edge | Sauce colour bleeds onto chapati | Better segmentation / masking |
    | Shadows | Uneven illumination changes apparent gloss | Histogram equalisation / CLAHE |
    | Different flour | Whole-wheat vs refined flour changes base colour | Domain adaptation / more diverse data |
    | Camera exposure | Auto-exposure washes out or darkens the surface | Manual exposure lock |

    The project brief explicitly requires students to show misclassified examples and explain *why* the AI made the mistake.
    """)


def page_about():
    st.title("About the Project")
    st.markdown("""
    ### Problem Statement
    Can a computer vision system locate a chapati inside a mixed Indian thali photograph
    and estimate the *visible* level of ghee application (None / Light / Moderate / Heavy)?

    ### Key Constraint from the Assignment
    The system must **not** claim that an RGB image can measure the exact quantity of ghee absorbed.
    It only investigates how reliably visual cues can serve as an *indicator*.

    ### Pipeline
    ```
    Thali Image → Preprocess → Detect Chapati → Crop → Classify → Softmax Probabilities
    ```

    ### Technologies
    - Python, PyTorch, Torchvision
    - OpenCV (detection heuristic)
    - Streamlit (UI)
    - ResNet-18 transfer learning

    ### Mathematical Foundations (summary)
    - Image: \( I \\in \\mathbb{R}^{H \\times W \\times 3} \)
    - Convolution, ReLU, Softmax, Cross-Entropy loss
    - Accuracy, Precision, Recall, F1, Confusion Matrix

    Full mathematical write-up is available in the `docs/` folder of the project package.

    ### Limitations
    - Small number of uniquely labelled original photographs
    - Heuristic detection is environment-specific
    - Visual cues are imperfect proxies for actual fat content
    """)


def main():
    st.sidebar.markdown("## GheeVision AI")
    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Navigate",
        ["Home", "Live Prediction", "Dataset Explorer", "Model Performance",
         "Error Analysis", "About the Project"],
        index=0
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        '<p style="color:#A0A0A0;font-size:0.8rem;">Black & Gold theme<br>Educational demo</p>',
        unsafe_allow_html=True
    )

    if page == "Home":
        page_home()
    elif page == "Live Prediction":
        page_live_prediction()
    elif page == "Dataset Explorer":
        page_dataset()
    elif page == "Model Performance":
        page_performance()
    elif page == "Error Analysis":
        page_error_analysis()
    else:
        page_about()


if __name__ == "__main__":
    main()
