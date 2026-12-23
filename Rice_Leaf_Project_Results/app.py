import streamlit as st
import tensorflow as tf
import numpy as np
import json
import hashlib
import base64

from pathlib import Path
from PIL import Image
from io import BytesIO
from html import escape


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Rice Leaf Disease Detection & Classification System",
    layout="wide",
)

# ==================================================
# 2. PROJECT FILE LOCATIONS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "rice_leaf_disease_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"


# ==================================================
# 3. COLORFUL RICE-FIELD UI DESIGN
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Lora:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
}

.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(235, 196, 78, 0.28), transparent 36%),
        radial-gradient(circle at 88% 14%, rgba(46, 125, 75, 0.22), transparent 40%),
        linear-gradient(160deg, #FBF6DC 0%, #EEF5E2 52%, #E5EBC9 100%);
    color: #1E2A1F;
}

.block-container {
    max-width: 1200px;
    padding: 2.25rem 2.25rem 3rem;
}

#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
}

/* Header */
.hero-header {
    background: linear-gradient(125deg, #FFFDF2 0%, #F1F7E4 62%, #E7E5BD 100%);
    border: 1px solid #C6C289;
    border-top: 4px solid #246B3E;
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 24px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 24px;
    flex-wrap: wrap;
    box-shadow: 0 10px 28px rgba(36, 107, 62, 0.08);
}

.hero-eyebrow {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #9A5B13;
    margin-bottom: 8px;
}

.hero-title {
    font-family: 'Lora', Georgia, serif;
    color: #164228;
    font-size: 2.2rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    line-height: 1.15;
    margin: 0 0 8px 0;
}

.hero-subtitle {
    font-family: 'DM Sans', sans-serif;
    color: #465743;
    font-size: 1.05rem;
    margin: 0;
    max-width: 660px;
    line-height: 1.5;
}

.hero-meta {
    font-family: 'DM Sans', sans-serif;
    background: #246B3E;
    color: #FFF9DF;
    font-size: 0.8rem;
    font-weight: 700;
    padding: 7px 14px;
    border-radius: 999px;
    white-space: nowrap;
}

/* Panel Headers */
.panel-title {
    font-family: 'Lora', Georgia, serif;
    color: #164228;
    font-size: 1.3rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin: 0 0 12px 0;
}

[data-testid="stHorizontalBlock"] {
    align-items: stretch;
}

/* Uploader Card */
[data-testid="stFileUploader"] {
    background: linear-gradient(180deg, #FFFDF4 0%, #F4F6E1 100%);
    border: 2px dashed #4E8A47;
    border-radius: 18px;
    padding: 14px;
    box-shadow: 0 8px 24px rgba(36, 107, 62, 0.07);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: #C77D18;
    box-shadow: 0 12px 28px rgba(154, 91, 19, 0.14);
}

[data-testid="stFileUploader"] section {
    position: relative;
    background: linear-gradient(160deg, #EBF4DC 0%, #FBF0C4 100%);
    border: 1px solid #C8C48B;
    border-radius: 14px;
    height: 360px;
    min-height: 360px;
    width: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 32px 24px;
    gap: 18px;
}

/* Hide Streamlit's default upload text & 200MB limit note */
[data-testid="stFileUploader"] section > div:first-child,
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section span[class*="limit"],
[data-testid="stFileUploader"] section div[class*="instructions"] > span:last-child {
    display: none !important;
}

[data-testid="stFileUploader"] section::before {
    content: "Select or Drop Rice Leaf Image";
    font-family: 'Lora', Georgia, serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #164228;
    letter-spacing: -0.01em;
}

/* Hide default upload SVG inside button and replace with camera icon */
[data-testid="stFileUploader"] section button svg {
    display: none;
}

[data-testid="stFileUploader"] section button {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    background: linear-gradient(135deg, #246B3E 0%, #3E8E41 55%, #B87714 140%);
    color: #FFFDF4;
    border: 1px solid #1B522F;
    border-radius: 14px;
    font-family: 'DM Sans', sans-serif;
    font-weight: 700;
    font-size: 1.15rem;
    padding: 18px 44px;
    min-height: 68px;
    min-width: 280px;
    cursor: pointer;
    box-shadow: 0 8px 20px rgba(36, 107, 62, 0.25);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    z-index: 2;
}

[data-testid="stFileUploader"] section button::before {
    content: "";
    width: 24px;
    height: 24px;
    flex-shrink: 0;
    background-color: #FFFDF4;
    -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z'/%3E%3Ccircle cx='12' cy='13' r='4'/%3E%3C/svg%3E") center / contain no-repeat;
    mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z'/%3E%3Ccircle cx='12' cy='13' r='4'/%3E%3C/svg%3E") center / contain no-repeat;
}

[data-testid="stFileUploader"] section button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 24px rgba(154, 91, 19, 0.28);
    color: #FFFFFF;
}

/* Image Inside Upload Box */
.upload-box-preview {
    position: relative;
    background: linear-gradient(160deg, #EBF4DC 0%, #FBF0C4 100%);
    border: 2px solid #4E8A47;
    border-radius: 18px;
    padding: 14px;
    height: 388px;
    min-height: 388px;
    box-shadow: 0 8px 24px rgba(36, 107, 62, 0.10);
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}

.upload-box-preview img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    border-radius: 12px;
    border: 1px solid #C8C48B;
}

.upload-box-badge {
    position: absolute;
    bottom: 24px;
    left: 24px;
    background: rgba(22, 66, 40, 0.88);
    color: #FFF9DF;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 6px 12px;
    border-radius: 999px;
    max-width: 75%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* Result Card */
.result-card {
    background: linear-gradient(165deg, #FFFDF4 0%, #F1F7E4 100%);
    border: 1px solid #C6C289;
    border-radius: 18px;
    padding: 24px 26px;
    margin-bottom: 18px;
    box-shadow: 0 8px 24px rgba(36, 107, 62, 0.08);
}

.status-row {
    font-family: 'DM Sans', sans-serif;
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.status-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
}

.status-healthy {
    color: #1E6B3B;
}

.status-healthy .status-dot {
    background-color: #2E9E56;
}

.status-issue {
    color: #9A5B13;
}

.status-issue .status-dot {
    background-color: #D97706;
}

.result-disease {
    font-family: 'Lora', Georgia, serif;
    color: #164228;
    font-size: 1.9rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin: 0 0 18px 0;
}

.metric-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFF6D6;
    border: 1px solid #D9C478;
    border-radius: 12px;
    padding: 13px 18px;
}

.metric-label {
    font-family: 'DM Sans', sans-serif;
    color: #6E4F22;
    font-size: 0.9rem;
    font-weight: 700;
}

.metric-value {
    font-family: 'DM Sans', sans-serif;
    color: #164228;
    font-size: 1.4rem;
    font-weight: 700;
}

.notes-block {
    margin-top: 18px;
    padding-top: 16px;
    border-top: 1px solid #D8D2A8;
}

.notes-heading {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #8F5414;
    margin-bottom: 6px;
}

.notes-copy {
    font-family: 'DM Sans', sans-serif;
    color: #263628;
    font-size: 1.02rem;
    line-height: 1.55;
    margin: 0;
}

/* Breakdown Box */
.breakdown-card {
    background: #FFFDF4;
    border: 1px solid #C6C289;
    border-radius: 18px;
    padding: 20px 24px;
    margin-bottom: 14px;
    box-shadow: 0 6px 18px rgba(36, 107, 62, 0.06);
}

/* Matched Empty State Box */
.empty-panel {
    background: linear-gradient(160deg, #FFFDF4 0%, #F5EFC9 100%);
    border: 2px solid #C6C289;
    border-radius: 18px;
    height: 388px;
    min-height: 388px;
    padding: 36px 28px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    box-shadow: 0 8px 24px rgba(138, 92, 24, 0.08);
}

.empty-eyebrow {
    font-family: 'Lora', Georgia, serif;
    font-size: 0.9rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8F5414;
    background: #FFF3C4;
    border: 1px solid #D9BE6C;
    padding: 8px 18px;
    border-radius: 999px;
}

/* Progress Bars */
[data-testid="stProgress"] > div > div > div > div {
    background: linear-gradient(90deg, #246B3E 0%, #7BA82E 70%, #D4941A 100%);
    border-radius: 999px;
}

[data-testid="stProgress"] > div > div > div {
    background-color: #E4DFBE;
    border-radius: 999px;
    height: 10px;
}

/* Footer */
.site-footer {
    font-family: 'DM Sans', sans-serif;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    color: #5E4A27;
    font-size: 0.88rem;
    font-weight: 600;
    margin-top: 3rem;
    padding-top: 1.25rem;
    border-top: 1px solid #C6C289;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. LOAD TRAINED MODEL AND CLASS NAMES
# ==================================================

@st.cache_resource
def load_model_and_classes():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    loaded_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(
        CLASS_NAMES_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        loaded_classes = json.load(file)

    if loaded_model.output_shape[-1] != len(loaded_classes):
        raise ValueError(
            "Model output count does not match "
            "the saved disease categories."
        )

    return loaded_model, loaded_classes


# ==================================================
# 5. DISEASE EXPLANATIONS
# ==================================================

DISEASE_INFO = {
    "bacterial_leaf_blight":
        "Bacterial Leaf Blight may cause yellow or orange "
        "water-soaked stripes along leaf edges. These lesions "
        "can extend towards the leaf tip.",

    "brown_spot":
        "Brown Spot commonly produces circular or oval brown "
        "spots on rice leaves. Mature spots may have lighter "
        "centres and darker brown margins.",

    "Healthy":
        "The model has classified this image as Healthy. "
        "This prediction does not guarantee that the entire "
        "plant or crop is free from disease.",

    "leaf_blast":
        "Leaf Blast may produce spindle-shaped or diamond-shaped "
        "lesions with pale centres and darker brown margins.",

    "leaf_scald":
        "Leaf Scald can cause elongated or banded lesions, "
        "often beginning near the leaf tip or edges.",

    "narrow_brown_spot":
        "Narrow Brown Spot is associated with thin, linear "
        "brown lesions that commonly run parallel to leaf veins.",

    "neck_blast":
        "Neck Blast affects the neck region of the rice panicle. "
        "A leaf image alone cannot confirm this condition.",

    "rice_hispa":
        "Rice Hispa is an insect pest rather than a disease. "
        "Its feeding damage can produce white streaks and "
        "pale patches on rice leaves.",

    "sheath_blight":
        "Sheath Blight commonly produces oval or elliptical "
        "greenish-grey lesions on the leaf sheath, sometimes "
        "with brown margins.",

    "tungro":
        "Rice Tungro is a viral disease complex. Common signs "
        "include yellow or orange leaf discolouration, "
        "stunting and reduced tillering."
}


# ==================================================
# 6. APPLICATION HEADER
# ==================================================

st.markdown("""
<div class="hero-header">
    <div>
        <div class="hero-eyebrow">Crop Diagnosing</div>
        <h1 class="hero-title">Rice Leaf Disease Detection</h1>
        <p class="hero-subtitle">
            Upload a rice leaf photo and easily identify possible diseases with AI.
        </p>
    </div>
   

""", unsafe_allow_html=True)


# ==================================================
# 7. LOAD MODEL
# ==================================================

try:
    model, class_names = load_model_and_classes()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==================================================
# 8. SESSION STATE
# ==================================================

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "image_signature" not in st.session_state:
    st.session_state.image_signature = None

if "uploader_nonce" not in st.session_state:
    st.session_state.uploader_nonce = 0


# ==================================================
# 9. TWO-COLUMN LAYOUT
# ==================================================

left_col, right_col = st.columns([1, 1], gap="large")


# ==================================================
# 10. LEFT SIDE - IMAGE UPLOAD / IN-BOX PREVIEW
# ==================================================

image = None
uploader_key = f"rice_leaf_uploader_{st.session_state.uploader_nonce}"

with left_col:
    st.markdown("""
    <div class="panel-title">Upload Leaf Image</div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a rice leaf image",
        type=["jpg", "jpeg", "png"],
        key=uploader_key,
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        current_signature = hashlib.sha256(image_bytes).hexdigest()

        if st.session_state.image_signature != current_signature:
            st.session_state.prediction_result = None
            st.session_state.image_signature = current_signature

        try:
            image = Image.open(BytesIO(image_bytes)).convert("RGB")

            # Hide the uploader widget so the photo sits inside the upload box
            st.markdown("""
            <style>
            [data-testid="stFileUploader"] {
                display: none !important;
            }
            </style>
            """, unsafe_allow_html=True)

            b64_img = base64.b64encode(image_bytes).decode("utf-8")
            mime_type = uploaded_file.type or "image/jpeg"
            safe_name = escape(uploaded_file.name)

            st.markdown(f"""
            <div class="upload-box-preview">
                <img src="data:{mime_type};base64,{b64_img}" alt="{safe_name}" />
                <div class="upload-box-badge">{safe_name}</div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("Upload Another Image", use_container_width=True):
                st.session_state.prediction_result = None
                st.session_state.image_signature = None
                st.session_state.uploader_nonce += 1
                st.rerun()

        except Exception:
            st.error(
                "Unable to read this image. "
                "Please upload a valid JPG or PNG image."
            )
            image = None
    else:
        st.session_state.prediction_result = None
        st.session_state.image_signature = None


# ==================================================
# 11. AUTOMATIC IMAGE PREDICTION
# ==================================================

if image is not None and st.session_state.prediction_result is None:
    with st.spinner("Running inference..."):
        try:
            resized_image = image.resize((224, 224))
            image_array = np.array(resized_image, dtype=np.float32)
            image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)
            image_array = np.expand_dims(image_array, axis=0)

            predictions = model.predict(image_array, verbose=0)[0]
            predicted_index = int(np.argmax(predictions))
            predicted_disease = class_names[predicted_index]
            confidence = float(predictions[predicted_index] * 100)

            top_indices = np.argsort(predictions)[::-1][:3]
            top_predictions = [
                {
                    "name": class_names[int(index)],
                    "score": float(predictions[index] * 100)
                }
                for index in top_indices
            ]

            explanation = DISEASE_INFO.get(
                predicted_disease,
                "The model has classified this image into "
                "this category. Please consult an agricultural "
                "expert for confirmation."
            )

            st.session_state.prediction_result = {
                "raw_name": predicted_disease,
                "disease": predicted_disease,
                "confidence": confidence,
                "explanation": explanation,
                "top_predictions": top_predictions
            }

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ==================================================
# 12. RIGHT SIDE - PREDICTION RESULTS
# ==================================================

with right_col:
    st.markdown("""
    <div class="panel-title">What we Diagnose</div>
    """, unsafe_allow_html=True)

    result = st.session_state.prediction_result

    if result is not None:
        raw_name = result["raw_name"].lower()
        is_healthy = "healthy" in raw_name

        status_class = "status-healthy" if is_healthy else "status-issue"
        status_label = "No Disease Signature" if is_healthy else "Flagged for Review"

        disease = escape(result["disease"].replace("_", " ").title())
        confidence = result["confidence"]
        explanation = escape(result["explanation"])

        st.markdown(f"""
        <div class="result-card">
            <div class="status-row {status_class}">
                <span class="status-dot"></span>
                <span>{status_label}</span>
            </div>
            <div class="result-disease">{disease}</div>
            <div class="metric-bar">
                <span class="metric-label">Softmax Confidence</span>
                <span class="metric-value">{confidence:.2f}%</span>
            </div>
            <div class="notes-block">
                <div class="notes-heading">Agronomic Notes</div>
                <p class="notes-copy">{explanation}</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="breakdown-card">
            <div class="notes-heading" style="margin-bottom: 12px;">Top 3 Candidates</div>
        """, unsafe_allow_html=True)

        for item in result["top_predictions"]:
            name = item["name"].replace("_", " ").title()
            score = item["score"]
            st.progress(
                min(score / 100, 1.0),
                text=f"{name} — {score:.2f}%"
            )

        st.markdown("</div>", unsafe_allow_html=True)

        st.caption(
            "Screening disclaimer: Model output is uncalibrated softmax probability "
            "and does not substitute for field scouting or laboratory confirmation."
        )

    else:
        st.markdown("""
        <div class="empty-panel">
            <div class="empty-eyebrow">Awaiting Specimen</div>
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# 13. FOOTER
# ==================================================

st.markdown("""
<div class="site-footer">
    <span>Rice Leaf Disease Detection System</span>
    <span>TensorFlow / Keras &middot; Streamlit</span>
    <span>by Ashariha</span>
</div>
""", unsafe_allow_html=True)