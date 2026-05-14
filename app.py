import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("🩺 Diabetic Retinopathy Detector")

# ✅ Load model safely
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("dr_model.h5")
    return model

model = load_model()

uploaded_file = st.file_uploader("Upload retina image", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    # ✅ Open image properly
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # ✅ IMPORTANT preprocessing
    image = image.resize((224, 224))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ✅ Prediction
    prediction = model.predict(img_array)
    st.write("Prediction:", prediction)