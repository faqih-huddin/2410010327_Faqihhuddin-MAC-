
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

DIR = Path(__file__).parent

st.set_page_config(
    page_title="Deteksi Penyakit Daun Pisang",
    page_icon="🍌"
)


@st.cache_resource
def load():
    model_path = DIR / "best_model.keras"
    info_path = DIR / "model_info.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {model_path.name}"
        )

    if not info_path.exists():
        raise FileNotFoundError(
            f"File informasi model tidak ditemukan: {info_path.name}"
        )

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    model = keras.models.load_model(
        model_path,
        compile=False
    )

    return model, info


try:
    model, info = load()

except Exception as e:
    st.error("Gagal memuat model AI.")
    st.exception(e)
    st.stop()


st.title("🍌 Deteksi Penyakit Daun Pisang")

st.caption(
    f"Model: {info['model_name']} · "
    f"Akurasi uji: {info['test_accuracy']:.1%}"
)

file = st.file_uploader(
    "Unggah foto daun pisang",
    type=["jpg", "jpeg", "png"]
)

if file is not None:
    try:
        size = info["img_size"]

        image = ImageOps.exif_transpose(
            Image.open(file)
        ).convert("RGB")

        st.image(
            image,
            caption="Gambar daun pisang yang diunggah",
            width=350
        )

        x = ImageOps.fit(
            image,
            (size, size),
            Image.Resampling.BILINEAR
        )

        x = np.asarray(
            x,
            dtype="float32"
        )[None, ...]

        prob = model.predict(x, verbose=0)[0]

        if len(prob) != len(info["classes"]):
            raise ValueError(
                "Jumlah output model tidak sesuai dengan jumlah kelas."
            )

        i = int(np.argmax(prob))

        st.subheader(
            f"Hasil: {info['classes'][i]} ({prob[i]:.1%})"
        )

        if prob[i] < 0.7:
            st.warning(
                "Keyakinan model rendah. "
                "Coba unggah foto daun yang lebih jelas."
            )

        st.subheader("Probabilitas Setiap Kelas")

        st.bar_chart(
            pd.DataFrame(
                {"Probabilitas": prob},
                index=info["classes"]
            )
        )

    except Exception as e:
        st.error("Terjadi kesalahan saat memproses gambar.")
        st.exception(e)


st.info(
    "Model hanya mengenali 4 kelas daun pisang. "
    "Gambar lain tetap akan diklasifikasikan ke salah satu kelas."
)
