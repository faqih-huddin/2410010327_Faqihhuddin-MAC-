import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

DIR = Path(__file__).parent
st.set_page_config(page_title="Deteksi Penyakit Daun Pisang", page_icon="🍌")


@st.cache_resource
def load():
    model = keras.models.load_model(DIR / "best_model.keras")
    info = json.loads((DIR / "model_info.json").read_text())
    return model, info


model, info = load()
st.title("🍌 Deteksi Penyakit Daun Pisang")
st.caption(f"Model: {info['model_name']} · Akurasi uji: {info['test_accuracy']:.1%}")

file = st.file_uploader("Unggah foto daun pisang", type=["jpg", "jpeg", "png"])
if file:
    size = info["img_size"]
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(image, width=350)
    # sama dengan preprocessing di notebook; normalisasi sudah ada di dalam model
    x = ImageOps.fit(image, (size, size), Image.Resampling.BILINEAR)
    prob = model.predict(np.asarray(x, dtype="float32")[None], verbose=0)[0]
    i = int(prob.argmax())

    st.subheader(f"Hasil: {info['classes'][i]} ({prob[i]:.1%})")
    if prob[i] < 0.7:
        st.warning("Keyakinan model rendah. Coba foto yang lebih jelas.")
    st.bar_chart(pd.DataFrame({"probabilitas": prob}, index=info["classes"]))

st.info("Model hanya mengenali 4 kelas daun pisang. Gambar lain tetap akan dimasukkan ke salah satunya.")
