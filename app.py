import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="KrishiCare AI", page_icon="🌿", layout="centered")

CLASS_NAMES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
]

FRIENDLY_NAMES = {
    "Tomato___Early_blight": "Tomato — Early Blight",
    "Tomato___Late_blight": "Tomato — Late Blight",
    "Tomato___healthy": "Tomato — Healthy",
}

ADVICE = {
    "Tomato___healthy": "Your tomato plant looks healthy! Keep up regular watering at the base of the plant and ensure good airflow.",
    "Tomato___Early_blight": "Early Blight detected. Remove affected lower leaves, avoid overhead watering, and consider a copper-based or chlorothalonil fungicide.",
    "Tomato___Late_blight": "Late Blight detected. Remove or isolate infected plants immediately to prevent rapid spread, avoid wet foliage, and apply a targeted fungicide.",
}

@st.cache_resource
def load_krishicare_model():
    return tf.keras.models.load_model("krishicare_model.keras")

model = load_krishicare_model()

st.title("🌿 KrishiCare AI — Crop Disease Detector")
st.write("Upload or take a photo of a tomato leaf to check if it is **Healthy**, **Early Blight**, or **Late Blight**.")

uploaded_file = st.file_uploader("Upload a tomato leaf photo", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf", use_container_width=True)

    with st.spinner("Analyzing leaf..."):
        img_resized = image.resize((160, 160))
        img_array = np.expand_dims(np.array(img_resized), axis=0)
        preds = model.predict(img_array, verbose=0)[0]

        top_idx = int(np.argmax(preds))
        top_class = CLASS_NAMES[top_idx]
        confidence = float(preds[top_idx]) * 100

    st.subheader(f"Diagnosis: {FRIENDLY_NAMES[top_class]} ({confidence:.1f}%)")
    if top_class == "Tomato___healthy":
        st.success(ADVICE[top_class])
    else:
        st.warning(ADVICE[top_class])

    st.write("### Confidence Breakdown")
    for i, name in enumerate(CLASS_NAMES):
        st.progress(float(preds[i]), text=f"{FRIENDLY_NAMES[name]}: {preds[i]*100:.1f}%")
