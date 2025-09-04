import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from huggingface_hub import hf_hub_download

# --- Judul ---
st.title("🐶🐱 Prediksi Anjing atau Kucing")
st.write("Upload gambar anjing atau kucing untuk diprediksi menggunakan model CNN yang telah dilatih.")

# --- Download & Load Model dari Hugging Face ---
@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="Oviorlanda/PrediksiDogCat",
        filename="cnn_scratch_best.h5"
    )
    model = tf.keras.models.load_model(model_path)
    return model

model = load_model()

# --- Upload Gambar ---
uploaded_file = st.file_uploader("Upload gambar (JPG/PNG):", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Tampilkan gambar
    image = Image.open(uploaded_file)
    st.image(image, caption="Gambar yang diupload", use_container_width=True)  # <-- Sudah diganti dari use_column_width

    # Preprocessing
    img = image.resize((150, 150))   # sesuaikan dengan input model kamu
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediksi
    prediction = model.predict(img_array)
    label = "Anjing 🐶" if prediction[0][0] > 0.5 else "Kucing 🐱"

    st.success(f"Hasil prediksi: **{label}** (nilai prediksi: {prediction[0][0]:.4f})")
