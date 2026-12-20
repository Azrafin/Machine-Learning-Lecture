import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageOps

API_URL = "https://azrafin--fashion-mnist-classifier-web.us-east.modal.run/predict"

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

st.set_page_config(
    page_title="Fashion-MNIST Classifier",
    page_icon="👕",
    layout="centered",
)

st.title("👕 Fashion-MNIST Classifier")
st.caption("Model TensorFlow/Keras berjalan di **Modal Cloud**")


def predict_via_modal(pixels_28x28: np.ndarray) -> dict:
    response = requests.post(
        API_URL,
        json={"pixels": pixels_28x28.tolist()},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


@st.cache_data
def load_fashion_mnist_test():
    import tensorflow as tf
    (_, _), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    return X_test, y_test


tab_upload, tab_sample = st.tabs(["📤 Upload Gambar", "🎲 Sampel X_test"])

# --- TAB 1: UPLOAD GAMBAR ---
with tab_upload:
    uploaded = st.file_uploader(
        "Upload gambar pakaian (PNG/JPG)", type=["png", "jpg", "jpeg"]
    )
    invert_color = st.checkbox(
        "Invert warna (centang jika background gambar putih)",
        value=True,
    )

    if uploaded is not None:
        raw_img = Image.open(uploaded).convert("L")
        if invert_color:
            raw_img = ImageOps.invert(raw_img)

        resized_img = raw_img.resize((28, 28), Image.Resampling.LANCZOS)
        pixels = np.array(resized_img, dtype=np.float32)

        col1, col2 = st.columns(2)
        with col1:
            st.image(uploaded, caption="Gambar Asli", use_container_width=True)
        with col2:
            st.image(
                resized_img,
                caption="Input Model (28×28 Grayscale)",
                use_container_width=True,
            )

        if st.button("Prediksi Gambar", type="primary"):
            with st.spinner("Mengirim ke Modal..."):
                try:
                    result = predict_via_modal(pixels)
                    st.success(f"**Prediksi:** {result['class']}")
                    st.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
                except requests.exceptions.RequestException as e:
                    st.error(f"Gagal memanggil API Modal: {e}")

# --- TAB 2: SAMPEL FASHION-MNIST ---
with tab_sample:
    try:
        X_test, y_test = load_fashion_mnist_test()
        idx = st.slider("Pilih index data X_test", 0, len(X_test) - 1, 0)
        sample_pixels = X_test[idx]
        actual_label = CLASS_NAMES[int(y_test[idx])]

        st.image(
            sample_pixels,
            caption=f"Label Asli: {actual_label} (index {idx})",
            width=220,
        )

        if st.button("Prediksi Sampel", type="primary"):
            with st.spinner("Mengirim ke Modal..."):
                try:
                    result = predict_via_modal(sample_pixels)
                    pred_label = result["class"]
                    conf = result["confidence"] * 100

                    col1, col2 = st.columns(2)
                    col1.metric("Prediksi", pred_label)
                    col2.metric("Confidence", f"{conf:.2f}%")

                    if pred_label == actual_label:
                        st.success("Prediksi sesuai dengan label asli!")
                    else:
                        st.warning(
                            f"Prediksi berbeda (seharusnya **{actual_label}**)."
                        )
                except requests.exceptions.RequestException as e:
                    st.error(f"Gagal memanggil API Modal: {e}")
    except ImportError:
        st.info("Install `tensorflow-cpu` jika ingin mencoba tab sampel `X_test`.")