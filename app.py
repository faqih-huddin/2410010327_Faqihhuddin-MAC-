
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download


DIR = Path(__file__).parent

st.set_page_config(
    page_title="Deteksi Penyakit Daun Pisang",
    page_icon="🍌",
    layout="centered"
)


# Konfigurasi repository Hugging Face
REPO_ID = "faqihhud/deteksi-penyakit-daun-pisang"
MODEL_NAME = "best_model.keras"


# Memuat model AI dari Hugging Face
@st.cache_resource
def load():

    info_path = DIR / "model_info.json"

    if not info_path.exists():
        raise FileNotFoundError(
            "File model_info.json tidak ditemukan di repository GitHub."
        )

    if "USERNAME" in REPO_ID:
        raise ValueError(
            "Ganti USERNAME pada REPO_ID dengan username Hugging Face kamu."
        )

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_NAME
    )

    model = keras.models.load_model(
        model_path,
        compile=False
    )

    return model, info


# Tampilan utama
st.title("🍌 Deteksi Penyakit Daun Pisang")

st.write(
    "Aplikasi ini menggunakan kecerdasan buatan "
    "untuk mendeteksi penyakit pada daun pisang "
    "berdasarkan gambar yang diunggah."
)


# Memuat model
try:
    with st.spinner("Memuat model AI dari Hugging Face..."):
        model, info = load()

except Exception as e:
    st.error("Gagal memuat model AI.")
    st.exception(e)
    st.stop()


# Informasi model
st.success("Model AI berhasil dimuat.")

st.caption(
    f"Model: {info['model_name']} | "
    f"Akurasi uji: {info['test_accuracy']:.1%}"
)

st.divider()


# Upload gambar
st.subheader("📷 Unggah Gambar Daun Pisang")

file = st.file_uploader(
    "Pilih gambar daun pisang",
    type=["jpg", "jpeg", "png"],
    help="Format gambar yang didukung: JPG, JPEG, dan PNG."
)


if file is not None:

    try:
        # Membaca ukuran gambar dari model_info.json
        size = info["img_size"]

        if isinstance(size, list):
            size = tuple(size)
        else:
            size = (int(size), int(size))

        if len(size) != 2:
            raise ValueError("Ukuran gambar pada model_info.json tidak valid.")

        # Membaca gambar
        image = Image.open(file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        # Menampilkan gambar
        st.image(
            image,
            caption="Gambar daun pisang yang diunggah",
            width=350
        )

        # Preprocessing gambar
        processed_image = ImageOps.fit(
            image,
            size,
            Image.Resampling.BILINEAR
        )

        # Normalisasi tidak dilakukan lagi karena sudah ada di dalam model
        x = np.asarray(
            processed_image,
            dtype="float32"
        )[None, ...]

        # Prediksi
        with st.spinner("Sedang mendeteksi penyakit daun pisang..."):
            prediction = model.predict(x, verbose=0)

        prob = np.asarray(prediction).reshape(-1)

        # Memeriksa jumlah kelas
        classes = info["classes"]

        if len(prob) != len(classes):
            raise ValueError(
                "Jumlah output model tidak sesuai dengan jumlah kelas."
            )

        # Mengambil hasil prediksi tertinggi
        i = int(np.argmax(prob))
        hasil = classes[i]
        confidence = float(prob[i])

        st.divider()

        # Menampilkan hasil
        st.subheader("🔍 Hasil Deteksi")

        st.success(
            f"Hasil deteksi: {hasil}"
        )

        st.metric(
            label="Tingkat Keyakinan",
            value=f"{confidence:.2%}"
        )

        # Peringatan jika keyakinan rendah
        if confidence < 0.7:
            st.warning(
                "Keyakinan model rendah. "
                "Silakan gunakan foto daun pisang yang lebih jelas."
            )

        # Grafik probabilitas
        st.subheader("📊 Probabilitas Setiap Kelas")

        hasil_df = pd.DataFrame(
            {
                "Probabilitas": prob
            },
            index=classes
        )

        st.bar_chart(
            hasil_df,
            horizontal=True
        )

        # Tabel hasil
        st.subheader("📋 Detail Hasil Prediksi")

        tabel = pd.DataFrame(
            {
                "Kelas Penyakit": classes,
                "Probabilitas": [
                    f"{float(p):.2%}" for p in prob
                ]
            }
        )

        st.dataframe(
            tabel,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Hasil prediksi merupakan keluaran model AI "
            "dan bukan diagnosis pertanian yang pasti."
        )

    except Exception as e:
        st.error("Terjadi kesalahan saat memproses gambar.")
        st.exception(e)


st.divider()

st.info(
    "Model ini hanya mengenali 4 kelas daun pisang "
    "sesuai kelas yang digunakan saat pelatihan. "
    "Gambar di luar kelas tersebut tetap dapat "
    "diklasifikasikan ke salah satu kelas."
)

st.caption(
    "Aplikasi Deteksi Penyakit Daun Pisang"
)
