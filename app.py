import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# ---------------------------
# Load trained model
# ---------------------------
model = tf.keras.models.load_model("potato_disease_model.keras")

# Class labels (must match training folders)
CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___Healthy"
]

IMG_SIZE = 128

# ---------------------------
# Function to preprocess image
# ---------------------------
def preprocess_image(image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Potato Disease Detection", layout="centered")

st.title("🥔 Potato Leaf Disease Detection")
st.write("Upload a potato leaf image to predict disease")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_array = preprocess_image(image)

    # Prediction
    prediction = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = np.max(prediction)

    st.subheader("🔍 Prediction Result")
    st.write(f"**Disease:** {predicted_class}")
    st.write(f"**Confidence:** {confidence:.2f}")