# app.py
import os
from pathlib import Path
import io

import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from metrics import (
    to_gray_u8,
    laplacian_variance,
    tenengrad,
    local_entropy_map,
    canny_edges,
    minmax_0_100,
    combine_score,
)

st.set_page_config(page_title="Fingerprint Quality Scorer", layout="wide")

# -------- Calibration on sample_data --------
@st.cache_data(show_spinner=False)
def calibrate_from_folder(folder: str | Path):
    folder = Path(folder)
    lap_vals, ten_vals = [], []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    for p in folder.iterdir():
        if p.suffix.lower() in exts and p.is_file():
            data = p.read_bytes()
            arr = np.frombuffer(data, np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            gray = to_gray_u8(im)
            lap_vals.append(laplacian_variance(gray))
            ten_vals.append(tenengrad(gray))
    if not lap_vals:
        lap_vals = [0.0, 1.0]
    if not ten_vals:
        ten_vals = [0.0, 1.0]
    return dict(
        lap_min=float(np.min(lap_vals)),
        lap_max=float(np.max(lap_vals)),
        ten_min=float(np.min(ten_vals)),
        ten_max=float(np.max(ten_vals)),
        n=len(lap_vals),
    )

cal = calibrate_from_folder("sample_data")

# -------- Sidebar controls --------
st.sidebar.header("Controls")
threshold = st.sidebar.slider("Pass/Fail threshold", 0, 100, 50, help="Scores ≥ threshold are Pass.")
w_lap = st.sidebar.slider("Weight: Laplacian", 0.0, 1.0, 0.5, 0.05)
w_ten = st.sidebar.slider("Weight: Tenengrad", 0.0, 1.0, 0.5, 0.05)
show_entropy = st.sidebar.checkbox("Show entropy map", value=True)
entropy_radius = st.sidebar.slider("Entropy radius (px)", 3, 15, 5)
canny_t1 = st.sidebar.slider("Canny T1", 0, 200, 50, 1)
canny_t2 = st.sidebar.slider("Canny T2", 0, 300, 150, 1)

# Init session state for histogram
if "recent_scores" not in st.session_state:
    st.session_state.recent_scores = []

st.title("Fingerprint Quality Scorer")

# -------- File uploader --------
uploaded = st.file_uploader(
    "Upload a fingerprint image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    help="PNG/JPG/BMP/TIFF up to Streamlit's default limit."
)

col1, col2 = st.columns([1, 1])

if uploaded is not None:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if img is None:
        st.error("Could not read image file.")
        st.stop()

    gray = to_gray_u8(img)

    # Metrics (raw)
    vl = laplacian_variance(gray)
    tng = tenengrad(gray)

    # Normalize to 0–100
    lap_n = minmax_0_100(vl, cal["lap_min"], cal["lap_max"])
    ten_n = minmax_0_100(tng, cal["ten_min"], cal["ten_max"])

    # Combined score
    score = combine_score(lap_n, ten_n, w_lap=w_lap, w_ten=w_ten)
    status = "PASS" if score >= threshold else "FAIL"

    # Visuals
    edges = canny_edges(gray, canny_t1, canny_t2)
    ent_map = local_entropy_map(gray, entropy_radius) if show_entropy else None

    # Store and plot histogram
    st.session_state.recent_scores.append(score)
    if len(st.session_state.recent_scores) > 200:
        st.session_state.recent_scores = st.session_state.recent_scores[-200:]

    with col1:
        st.subheader("Input")
        st.image(gray, caption="Grayscale", clamp=True, channels="GRAY")
        if show_entropy and ent_map is not None:
            st.image(ent_map, caption="Entropy map", clamp=True, channels="GRAY")
    with col2:
        st.subheader("Quality")
        st.metric("Score (0–100)", f"{score:.1f}", help=f"Laplacian={lap_n:.1f}, Tenengrad={ten_n:.1f}")
        st.write(f"Pass/Fail: {status}")
        st.image(edges, caption="Canny edge map", clamp=True, channels="GRAY")

        fig, ax = plt.subplots(figsize=(4, 3))
        ax.hist(st.session_state.recent_scores, bins=10, range=(0, 100), color="#4C78A8")
        ax.set_title("Recent score histogram")
        ax.set_xlabel("Score")
        ax.set_ylabel("Count")
        st.pyplot(fig, clear_figure=True)

    with st.expander("Details"):
        st.write(f"Laplacian variance (raw): {vl:.2f}  |  Tenengrad (raw): {tng:.2f}")
        st.write(f"Calibrated on {cal['n']} images  |  lap[min,max]=({cal['lap_min']:.2f},{cal['lap_max']:.2f})  |  ten[min,max]=({cal['ten_min']:.2f},{cal['ten_max']:.2f})")

else:
    st.info("Add 5–10 images into sample_data to calibrate, then upload a fingerprint to score.")

st.caption("Reproduce locally: run this app and add your repository and Colab links here.")
