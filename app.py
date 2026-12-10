import json
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="KrishiCare AI", page_icon="🌿", layout="centered")

with open("class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)

def format_label(raw_name):
    parts = raw_name.split("___")
    crop = parts[0].replace("_", " ").replace(",", " /")
    condition = parts[1].replace("_", " ") if len(parts) > 1 else ""
    return f"{crop} — {condition}".strip(" —")

def get_advice(raw_name):
    lower = raw_name.lower()
    if "healthy" in lower:
        return "Your plant looks healthy! Keep up regular watering at the base, ensure good sunlight, and monitor leaves weekly."
    if "mite" in lower:
        return "Pest/mite damage detected. Rinse the undersides of leaves with water, isolate affected plants, and consider neem oil or an insecticidal soap."
    if "virus" in lower or "greening" in lower:
        return "Viral or bacterial-vascular disease suspected. Remove heavily infected leaves/plants to prevent spread via insects (like whiteflies or aphids), and sanitize tools."
    if "bacterial" in lower:
        return "Bacterial infection detected. Avoid overhead watering, remove affected leaves, keep tools sanitized, and consider a copper-based bactericide."
    return "Fungal/leaf disease detected. Remove affected leaves, improve airflow around the plant, water only at the soil level, and consider an appropriate fungicide."

def looks_like_leaf(pil_img):
    arr = np.array(pil_img, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    leaf_pixels = (g > b + 10) & (g >= r - 15) & (g > 35)
    return float(np.mean(leaf_pixels)) >= 0.05

@st.cache_resource
def load_krishicare_model():
    return tf.keras.models.load_model("krishicare_model.keras")

model = load_krishicare_model()

st.title("🌿 KrishiCare AI — Multi-Crop Disease Detector")
st.write("Upload or take a photo of a plant leaf across **14 crops & 38 conditions** (Tomato, Potato, Corn, Apple, Grape, Pepper, and more).")

tab1, tab2 = st.tabs(["Upload Photo", "Use Camera"])

with tab1:
    uploaded_file = st.file_uploader("Choose a leaf photo", type=["jpg", "jpeg", "png", "webp"])

with tab2:
    camera_file = st.camera_input("Take a photo of a plant leaf")

image_source = camera_file if camera_file is not None else uploaded_file

if image_source is not None:
    image = Image.open(image_source).convert("RGB")
    st.image(image, caption="Uploaded Photo", use_container_width=True)

    img_resized = image.resize((160, 160))

    if not looks_like_leaf(img_resized):
        st.error("This doesn't look like a plant leaf. Please upload a clear photo of a plant leaf.")
    else:
        with st.spinner("Analyzing leaf..."):
            img_array = np.expand_dims(np.array(img_resized), axis=0)
            preds = model.predict(img_array, verbose=0)[0]

            top_idx = int(np.argmax(preds))
            top_class = CLASS_NAMES[top_idx]
            confidence = float(preds[top_idx]) * 100

        if confidence < 70.0:
            st.warning(f"Not sure this is a supported plant leaf (best match: {format_label(top_class)} at {confidence:.1f}%). Please upload a clearer, close-up photo of a plant leaf.")
        else:
            st.subheader(f"Diagnosis: {format_label(top_class)} ({confidence:.1f}%)")
            if "healthy" in top_class.lower():
                st.success(get_advice(top_class))
            else:
                st.warning(get_advice(top_class))

            st.write("### Top 3 Matches")
            top3_indices = np.argsort(preds)[::-1][:3]
            for i in top3_indices:
                st.progress(float(preds[i]), text=f"{format_label(CLASS_NAMES[i])}: {preds[i]*100:.1f}%")
