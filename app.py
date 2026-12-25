import hashlib
import io
import time
import gc
import torch

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from utils.yolox_loader import load_yolox_model
from utils.yolox_predict import predict_yolox, draw_yolox_predictions
from utils.yolox_gradcam import generate_yolox_gradcam


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Tea Leaf Disease Detection",
    page_icon="🍃",
    layout="wide"
)

# ============================================================
# PREMIUM UI STYLING
# ============================================================

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #f7faf8 0%, #eef6f1 45%, #f8fbf9 100%);
    }

    [data-testid="stHeader"] {
        background: rgba(255,255,255,0);
    }

    .hero {
        padding: 2.2rem 2.4rem;
        border-radius: 28px;
        background: linear-gradient(135deg, #0b3d2e 0%, #145a42 55%, #1d6b4f 100%);
        color: white;
        box-shadow: 0 18px 45px rgba(11,61,46,.18);
        margin-bottom: 1.5rem;
    }

    .hero h1 {
        font-size: 2.7rem;
        margin: 0 0 .45rem 0;
        font-weight: 800;
        letter-spacing: -1px;
    }

    .hero p {
        margin: 0;
        font-size: 1.05rem;
        opacity: .9;
    }

    .badge {
        display: inline-block;
        padding: .35rem .75rem;
        border-radius: 999px;
        background: rgba(255,255,255,.14);
        border: 1px solid rgba(255,255,255,.22);
        margin: .8rem .35rem 0 0;
        font-size: .82rem;
        font-weight: 600;
    }

    .section-title {
        font-size: 1.45rem;
        font-weight: 800;
        color: #123b2e;
        margin: 1.1rem 0 .65rem 0;
    }

    .model-card {
        padding: 1.15rem 1.3rem;
        border-radius: 20px;
        background: rgba(255,255,255,.88);
        border: 1px solid #dce9e1;
        box-shadow: 0 8px 25px rgba(20,70,50,.07);
        min-height: 155px;
    }

    .model-name {
        font-size: 1.05rem;
        font-weight: 800;
        color: #123b2e;
        margin-bottom: .7rem;
    }

    .prediction {
        font-size: 1.35rem;
        font-weight: 800;
        color: #176347;
        margin-bottom: .7rem;
    }

    .metric-label {
        color: #6b7c73;
        font-size: .78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: .6px;
    }

    .metric-value {
        font-size: 1.1rem;
        font-weight: 800;
        color: #18382d;
    }

    .upload-card {
        padding: 1rem 1.25rem;
        border: 1px dashed #91b5a4;
        border-radius: 20px;
        background: rgba(255,255,255,.72);
        margin-bottom: 1rem;
    }

    .info-card {
        padding: 1.15rem;
        border-radius: 18px;
        background: white;
        border: 1px solid #e0ebe5;
        height: 100%;
        box-shadow: 0 7px 20px rgba(20,70,50,.05);
    }

    .footer {
        text-align: center;
        color: #718078;
        padding: 1.5rem 0 .5rem 0;
        font-size: .82rem;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f1f7f3 0%, #e8f2ec 100%);
        border-right: 1px solid #d9e7df;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e0ebe5;
        padding: .8rem;
        border-radius: 15px;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 12px;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)



# ============================================================
# MODEL PATHS
# ============================================================

YOLO11_PATH = "models/YOLO11_best.pt"


# ============================================================
# CLASS NAMES
# ============================================================

YOLO11_CLASSES = {
    0: "Anthracnose",
    1: "Brown Blight",
    2: "White Spot",
    3: "Algal Leaf Spot",
}

YOLOX_CLASSES = {
    0: "Algal Leaf Spot",
    1: "Anthracnose",
    2: "Brown Spot Disease",
    3: "White Spot Disease",
}


# ============================================================
# DISEASE INFORMATION
# ============================================================

DISEASE_INFO = {

    "Anthracnose": {
        "description":
            "A fungal leaf disease associated with dark, "
            "necrotic lesions on tea leaves.",
        "symptoms":
            "Dark brown to black lesions, necrotic patches, "
            "and progressive tissue damage.",
        "impact":
            "Severe infection can reduce healthy leaf area "
            "and affect leaf quality.",
    },

    "Brown Blight": {
        "description":
            "A tea-leaf disease category represented by "
            "brown blight-type lesions in the dataset.",
        "symptoms":
            "Brown or dark necrotic patches appearing on "
            "the leaf surface.",
        "impact":
            "Extensive blighting can reduce functional "
            "leaf area.",
    },

    "Brown Spot Disease": {
        "description":
            "A brown spot disease category represented "
            "in the YOLOX training classes.",
        "symptoms":
            "Localized brown or dark spots and lesions "
            "on the leaf.",
        "impact":
            "Multiple spots may reduce healthy leaf "
            "surface area.",
    },

    "White Spot": {
        "description":
            "A tea-leaf disease category represented by "
            "light or white spot-like lesions.",
        "symptoms":
            "Small pale or white areas that contrast "
            "with the surrounding green tissue.",
        "impact":
            "Multiple lesions can affect visible leaf "
            "quality and healthy surface area.",
    },

    "White Spot Disease": {
        "description":
            "The YOLOX class corresponding to the white "
            "spot disease category.",
        "symptoms":
            "Pale or white spot-like lesions on the leaf.",
        "impact":
            "Extensive spotting may affect healthy leaf "
            "surface area.",
    },

    "Algal Leaf Spot": {
        "description":
            "A tea-leaf disease category associated with "
            "localized algal leaf spotting.",
        "symptoms":
            "Localized circular or irregular spots that "
            "can become brownish or reddish.",
        "impact":
            "Extensive spotting can reduce healthy "
            "photosynthetic leaf area.",
    },
}


# ============================================================
# LOAD AI Detection
# ============================================================

@st.cache_resource
def load_yolo11():

    model = YOLO(
        YOLO11_PATH
    )

    return model


# ============================================================
# LOAD AI Analysis
# ============================================================

@st.cache_resource
def load_yolox():

    model, exp, device = load_yolox_model()

    return model, exp, device


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <h1>🍃 Tea Leaf Disease Detection</h1>
    <p>AI-powered tea leaf disease detection with visual explanations.</p>
    <span class="badge">AI Detection</span>
    <span class="badge">AI Analysis</span>
    <span class="badge">Visual Explanation</span>
    <span class="badge">Image Analysis</span>
</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🍃 Tea Leaf AI")

st.sidebar.success("Detection engine ready")

st.sidebar.markdown("### Model Configuration")
st.sidebar.markdown(
    "**AI Detection**  \n"
    "Fixed confidence: **39%**"
)
st.sidebar.markdown(
    "**AI Analysis**  \n"
    "Fixed confidence: **25%**"
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Predictions are generated independently by both trained models. "
    "YOLOX Visual Explanation provides an additional visual explanation."
)


# ============================================================
# LOAD MODELS
# ============================================================

try:

    yolo11_model = load_yolo11()

except Exception as e:

    st.error(
        f"AI Detection model loading failed:\n\n{e}"
    )

    st.stop()


try:

    yolox_model, yolox_exp, yolox_device = load_yolox()

except Exception as e:

    st.error(
        f"AI Analysis model loading failed:\n\n{e}"
    )

    st.stop()


# ============================================================
# MODEL STATUS
# ============================================================

with st.sidebar:

    st.success(
        "AI Detection loaded"
    )

    st.success(
        f"AI Analysis loaded ({yolox_device})"
    )


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.markdown("### 📤 Upload a Tea-Leaf Image")
uploaded_file = st.file_uploader(
    "Choose a JPG, JPEG or PNG image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)

if uploaded_file is None:

    st.info(
        "Upload a tea-leaf image to begin detection."
    )

    st.stop()


# ============================================================
# READ IMAGE
# ============================================================

image_bytes = uploaded_file.getvalue()

pil_image = Image.open(
    io.BytesIO(image_bytes)
).convert("RGB")

image_rgb = np.array(
    pil_image
)

image_bgr = cv2.cvtColor(
    image_rgb,
    cv2.COLOR_RGB2BGR
)


# ============================================================
# ORIGINAL IMAGE
# ============================================================

st.markdown('<div class="section-title">📷 Input Image</div>', unsafe_allow_html=True)
st.image(pil_image, caption=uploaded_file.name, width="stretch")


# ============================================================
# RUN AI Detection
# ============================================================

with st.spinner(
    "Running AI Detection detection..."
):

    start_time = time.perf_counter()

    yolo11_results = yolo11_model.predict(
        source=image_bgr,
        imgsz=640,
        conf=0.39,
        iou=0.45,
        verbose=False
    )

    yolo11_time = (
        time.perf_counter()
        -
        start_time
    )


yolo11_result = yolo11_results[0]

yolo11_boxes = yolo11_result.boxes

gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ============================================================
# RUN AI Analysis
# ============================================================

with st.spinner(
    "Running AI Analysis detection..."
):

    start_time = time.perf_counter()

    yolox_result = predict_yolox(
        model=yolox_model,
        exp=yolox_exp,
        device=yolox_device,
        image=image_bgr,
        confidence_threshold=0.25
    )

    yolox_time = (
        time.perf_counter()
        -
        start_time
    )


yolox_detections = yolox_result[
    "detections"
]

del yolox_result
gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ============================================================
# AI Detection RESULTS
# ============================================================

yolo11_rows = []

if yolo11_boxes is not None:

    for i in range(
        len(yolo11_boxes)
    ):

        class_id = int(
            yolo11_boxes.cls[i].item()
        )

        confidence = float(
            yolo11_boxes.conf[i].item()
        )

        bbox = [
            float(v)
            for v in yolo11_boxes.xyxy[i].tolist()
        ]

        disease = YOLO11_CLASSES.get(
            class_id,
            f"Class {class_id}"
        )

        yolo11_rows.append({

            "Detection": i + 1,

            "Disease": disease,

            "Confidence": confidence,

            "x1": bbox[0],

            "y1": bbox[1],

            "x2": bbox[2],

            "y2": bbox[3],

        })


yolo11_df = pd.DataFrame(
    yolo11_rows
)


# ============================================================
# YOLOX RESULTS
# ============================================================

yolox_rows = []

for i, detection in enumerate(
    yolox_detections
):

    bbox = detection[
        "bbox"
    ]

    yolox_rows.append({

        "Detection": i + 1,

        "Disease": detection[
            "class_name"
        ],

        "Confidence": detection[
            "confidence"
        ],

        "Objectness": detection[
            "objectness"
        ],

        "Class Confidence":
            detection[
                "class_confidence"
            ],

        "x1": bbox[0],

        "y1": bbox[1],

        "x2": bbox[2],

        "y2": bbox[3],

    })


yolox_df = pd.DataFrame(
    yolox_rows
)


# ============================================================
# TOP PREDICTION
# ============================================================

yolo11_top = None

if len(yolo11_df) > 0:

    yolo11_top = yolo11_df.iloc[
        yolo11_df["Confidence"].idxmax()
    ]


yolox_top = None

if len(yolox_df) > 0:

    yolox_top = yolox_df.iloc[
        yolox_df["Confidence"].idxmax()
    ]


# ============================================================
# TWO MODEL SUMMARY
# ============================================================

# ============================================================
# OVERALL RESULT
# ============================================================

# The two models name some classes differently.
COMMON_NAME = {
    "Brown Blight": "Brown Blight / Brown Spot",
    "Brown Spot Disease": "Brown Blight / Brown Spot",
    "White Spot Disease": "White Spot",
}


def common_name(name):
    return COMMON_NAME.get(name, name)


def box_overlap(a, b):
    """Intersection over union of two predicted boxes."""
    width = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    height = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    both = width * height
    total = (
        (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
        + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
        - both
    )
    return both / total if total > 0 else 0


st.markdown("---")
st.markdown('<div class="section-title">✅ Overall Result</div>', unsafe_allow_html=True)

if yolo11_top is None and yolox_top is None:

    st.info(
        "**Neither model found a disease.** This does not prove the leaf "
        "is healthy. Try a closer, sharper photo."
    )

elif yolo11_top is None or yolox_top is None:

    name, top = (
        ("AI Detection", yolo11_top)
        if yolo11_top is not None
        else ("AI Analysis", yolox_top)
    )

    st.warning(
        f"**Only {name} found something: {top['Disease']}.** "
        "Treat this as uncertain."
    )

elif common_name(yolo11_top["Disease"]) != common_name(yolox_top["Disease"]):

    st.warning(
        f"**The models disagree.** AI Detection says {yolo11_top['Disease']}. "
        f"AI Analysis says {yolox_top['Disease']}."
    )

elif box_overlap(yolo11_top, yolox_top) >= 0.5:

    st.success(
        f"**Both models agree: {common_name(yolo11_top['Disease'])}**, "
        "on the same spot."
    )

else:

    st.info(
        f"**Both models say {common_name(yolo11_top['Disease'])}**, "
        "but their strongest boxes are on different spots."
    )

st.markdown("---")

st.markdown('<div class="section-title">🔎 Detection Results</div>', unsafe_allow_html=True)


col1, col2 = st.columns(2)


# ============================================================
# AI Detection CARD
# ============================================================

with col1:

    st.markdown('<div class="model-name">🟦 AI Detection · Primary Detector</div>', unsafe_allow_html=True)

    if yolo11_top is not None:

        st.success(
            f"Prediction: {yolo11_top['Disease']}"
        )

        st.metric(
            "Confidence",
            f"{yolo11_top['Confidence'] * 100:.2f}%"
        )

        st.metric(
            "Total Detections",
            len(yolo11_df)
        )

        st.metric(
            "Inference Time",
            f"{yolo11_time * 1000:.1f} ms"
        )

    else:

        st.warning(
            "AI Detection found no detections."
        )


# ============================================================
# YOLOX CARD
# ============================================================

with col2:

    st.markdown('<div class="model-name">🟥 AI Analysis · Independent Detector</div>', unsafe_allow_html=True)

    if yolox_top is not None:

        st.success(
            f"Prediction: {yolox_top['Disease']}"
        )

        st.metric(
            "Confidence",
            f"{yolox_top['Confidence'] * 100:.2f}%"
        )

        st.metric(
            "Total Detections",
            len(yolox_df)
        )

        st.metric(
            "Inference Time",
            f"{yolox_time * 1000:.1f} ms"
        )

    else:

        st.warning(
            "AI Analysis found no detections."
        )


# ============================================================
# DETECTION IMAGES
# ============================================================

st.markdown("---")

st.markdown('<div class="section-title">📦 Bounding Box Predictions</div>', unsafe_allow_html=True)


col1, col2 = st.columns(2)


# YOLO11 image

with col1:

    st.subheader(
        "AI Detection Prediction"
    )

    if yolo11_boxes is not None and len(
        yolo11_boxes
    ) > 0:

        yolo11_annotated = (
            yolo11_result.plot(
                conf=True,
                labels=True
            )
        )

        yolo11_annotated = cv2.cvtColor(
            yolo11_annotated,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            yolo11_annotated,
            width="stretch"
        )

    else:

        st.info(
            "No AI Detection prediction image."
        )


# YOLOX image

with col2:

    st.subheader(
        "AI Analysis Prediction"
    )

    if len(yolox_detections) > 0:

        yolox_annotated = (
            draw_yolox_predictions(
                image_bgr,
                yolox_detections
            )
        )

        yolox_annotated = cv2.cvtColor(
            yolox_annotated,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            yolox_annotated,
            width="stretch"
        )

    else:

        st.info(
            "No AI Analysis prediction image."
        )



# ============================================================
# MODEL COMPARISON
# ============================================================

st.markdown("---")
st.markdown('<div class="section-title">⚖️ Model Comparison</div>', unsafe_allow_html=True)


def summarize(top, count, seconds):
    return [
        top["Disease"] if top is not None else "Nothing found",
        f"{top['Confidence'] * 100:.2f}%" if top is not None else "-",
        str(count),
        f"{seconds * 1000:.1f} ms",
    ]


st.table(pd.DataFrame(
    {
        "AI Detection (YOLO11)": summarize(yolo11_top, len(yolo11_df), yolo11_time),
        "AI Analysis (YOLOX)": summarize(yolox_top, len(yolox_df), yolox_time),
    },
    index=["Top disease", "Confidence", "Spots found", "Time taken"],
))

st.caption(
    "Confidence is each model's own score. A higher number does not "
    "mean that model is more accurate."
)

# ============================================================
# ALL DETECTIONS
# ============================================================

st.markdown("---")

st.markdown('<div class="section-title">📋 Detailed Predictions</div>', unsafe_allow_html=True)


col1, col2 = st.columns(2)


with col1:

    st.subheader(
        "AI Detection"
    )

    if len(yolo11_df) > 0:

        display_df = yolo11_df.copy()

        display_df[
            "Confidence"
        ] = (
            display_df[
                "Confidence"
            ] * 100
        ).round(2)

        display_df.rename(
            columns={
                "Confidence":
                    "Confidence (%)"
            },
            inplace=True
        )

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True
        )

    else:

        st.write(
            "No detections."
        )


with col2:

    st.subheader(
        "AI Analysis"
    )

    if len(yolox_df) > 0:

        display_df = yolox_df.copy()

        display_df[
            "Confidence"
        ] = (
            display_df[
                "Confidence"
            ] * 100
        ).round(2)

        display_df[
            "Objectness"
        ] = (
            display_df[
                "Objectness"
            ] * 100
        ).round(2)

        display_df[
            "Class Confidence"
        ] = (
            display_df[
                "Class Confidence"
            ] * 100
        ).round(2)

        display_df.rename(
            columns={
                "Confidence":
                    "Confidence (%)",

                "Objectness":
                    "Objectness (%)",

                "Class Confidence":
                    "Class Confidence (%)",
            },
            inplace=True
        )

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True
        )

    else:

        st.write(
            "No detections."
        )


# ============================================================
# DISEASE DETAILS
# ============================================================

st.markdown("---")
st.markdown('<div class="section-title">🦠 Disease Intelligence</div>', unsafe_allow_html=True)

found = [
    top["Disease"] for top in (yolo11_top, yolox_top) if top is not None
]

# One entry per disease, even when the two models name it differently.
unique = {common_name(name): name for name in found}

if not unique:
    st.write("No disease was detected, so there are no details to show.")

for title, name in unique.items():

    info = DISEASE_INFO.get(name, {})
    st.markdown(f"#### {title}")

    for column, heading, key in zip(
        st.columns(3),
        ("Description", "Visual Symptoms", "Potential Impact"),
        ("description", "symptoms", "impact"),
    ):
        with column:
            st.markdown(f"**{heading}**")
            st.write(info.get(key, "Not available."))

# ============================================================
# YOLOX GRAD-CAM
# ============================================================

st.markdown("---")

st.markdown('<div class="section-title">🔥 Explainable AI · AI Analysis Visual Explanation</div>', unsafe_allow_html=True)

st.caption(
    "The heatmap highlights image regions contributing "
    "to the selected AI Analysis detection. It is shown only inside "
    "the predicted box and a small margin around it."
)


def render_cam(image, cam_result, detection):
    """Heatmap inside the predicted box only, with a white box and label."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in detection["bbox"])

    # Small margin around the box so edge activations are not cut off.
    pad_x, pad_y = int((x2 - x1) * 0.1) + 4, int((y2 - y1) * 0.1) + 4

    mask = np.zeros((height, width), dtype=np.float32)
    mask[max(0, y1 - pad_y):y2 + pad_y, max(0, x1 - pad_x):x2 + pad_x] = 1

    cam = cam_result["grayscale_cam"] * mask
    if cam.max() > 0:
        cam = cam / cam.max()

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 0.55, heatmap, 0.45, 0)

    scale = max(0.5, min(height, width) / 1000)
    thickness = max(1, round(2 * scale))
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), thickness)
    cv2.putText(
        overlay,
        f"{detection['class_name']} {detection['confidence']:.2f}",
        (x1, max(int(25 * scale), y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75 * scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    return heatmap, overlay


# If nothing passes 25%, explain the best weak guess instead.
cam_detections = yolox_detections

if not cam_detections:

    cam_detections = predict_yolox(
        model=yolox_model,
        exp=yolox_exp,
        device=yolox_device,
        image=image_bgr,
        confidence_threshold=0.01
    )["detections"][:1]

    if cam_detections:
        st.warning(
            "AI Analysis has no detection above 25%. The heatmap below is for "
            f"its best weak guess ({cam_detections[0]['class_name']}, "
            f"{cam_detections[0]['confidence'] * 100:.2f}%). "
            "Do not treat it as a diagnosis."
        )


if cam_detections:

    selected_index = st.selectbox(
        "Detection to explain",
        range(len(cam_detections)),
        format_func=lambda i: (
            f"{i + 1}. {cam_detections[i]['class_name']} "
            f"({cam_detections[i]['confidence'] * 100:.2f}%)"
        ),
    )

    # Computed once per image and detection, then reused on reruns.
    cam_key = (hashlib.md5(image_bytes).hexdigest(), selected_index)

    with st.spinner(
        "Generating AI Analysis Visual Explanation..."
    ):

            try:

                if st.session_state.get("cam_key") != cam_key:

                    st.session_state["cam_result"] = (
                        generate_yolox_gradcam(
                            model=yolox_model,
                            exp=yolox_exp,
                            device=yolox_device,
                            image=image_bgr,
                            detection=cam_detections[selected_index]
                        )
                    )
                    st.session_state["cam_key"] = cam_key
                    yolox_model.zero_grad(set_to_none=True)

                cam_result = st.session_state["cam_result"]

                heatmap_bgr, overlay_bgr = render_cam(
                    image_bgr,
                    cam_result,
                    cam_detections[selected_index]
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.subheader(
                        "YOLOX Heatmap"
                    )

                    st.image(
                        cv2.cvtColor(
                            heatmap_bgr,
                            cv2.COLOR_BGR2RGB
                        ),
                        width="stretch"
                    )

                with col2:

                    st.subheader(
                        "YOLOX Heatmap + Prediction"
                    )

                    st.image(
                        cv2.cvtColor(
                            overlay_bgr,
                            cv2.COLOR_BGR2RGB
                        ),
                        width="stretch"
                    )


                # ------------------------------------------------
                # Download heatmap
                # ------------------------------------------------

                ok, encoded_heatmap = cv2.imencode(
                    ".jpg",
                    heatmap_bgr,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        95
                    ]
                )

                if ok:

                    st.download_button(
                        "⬇️ Download YOLOX Visual Explanation",
                        encoded_heatmap.tobytes(),
                        "YOLOX_GradCAM.jpg",
                        "image/jpeg"
                    )


                # ------------------------------------------------
                # Download overlay
                # ------------------------------------------------

                ok, encoded_overlay = cv2.imencode(
                    ".jpg",
                    overlay_bgr,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        95
                    ]
                )

                if ok:

                    st.download_button(
                        "⬇️ Download YOLOX Heatmap + Box",
                        encoded_overlay.tobytes(),
                        "YOLOX_GradCAM_Prediction.jpg",
                        "image/jpeg"
                    )


                st.write(
                    f"**CAM target:** "
                    f"{cam_result['class_name']}"
                )

                st.write(
                    f"**Confidence:** "
                    f"{cam_result['confidence'] * 100:.2f}%"
                )

                st.write(
                    f"**Matched raw prediction locations:** "
                    f"{cam_result['matched_anchor_count']}"
                )


            except Exception as e:

                st.error(
                    f"YOLOX Visual Explanation failed: {e}"
                )

            finally:

                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

else:

    st.info(
        "AI Analysis found no candidate box at all, even at 1%, "
        "so there is nothing to explain for this image."
    )


# ============================================================
# DOWNLOAD PREDICTION CSV
# ============================================================

st.markdown("---")

st.markdown('<div class="section-title">📥 Research Outputs</div>', unsafe_allow_html=True)


all_download_rows = []


for row in yolo11_rows:

    row_copy = row.copy()

    row_copy["Model"] = "AI Detection"

    all_download_rows.append(
        row_copy
    )


for row in yolox_rows:

    row_copy = row.copy()

    row_copy["Model"] = "AI Analysis"

    all_download_rows.append(
        row_copy
    )


if all_download_rows:

    download_df = pd.DataFrame(
        all_download_rows
    )

    csv_data = download_df.to_csv(
        index=False
    ).encode(
        "utf-8"
    )

    st.download_button(
        "⬇️ Download All Predictions CSV",
        csv_data,
        "tea_leaf_predictions.csv",
        "text/csv"
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <b>Tea Leaf Disease Intelligence</b><br>
    AI Detection + AI Analysis · Explainable AI
</div>
""", unsafe_allow_html=True)
