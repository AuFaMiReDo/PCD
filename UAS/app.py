from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps


APP_TITLE = "Concrete Crack Segmentation"
MASK_THRESHOLD = 127
DEFAULT_BLOCK_SIZE = 11
DEFAULT_C = 10

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="logoULM.png",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Visual theme
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --ink: #172b3d;
        --muted: #647589;
        --line: #e3eaf1;
        --surface: #ffffff;
        --canvas: #f4f7fb;
        --navy: #132c43;
        --teal: #1d8b87;
        --teal-soft: #e8f5f3;
        --blue-soft: #edf4fa;
    }

    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }
    [data-testid="stHeader"] {
        background: rgba(244, 247, 251, 0.86);
    }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container {
        max-width: 1460px;
        padding-top: 2.1rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3, h4, p, label, span, div {
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    h1, h2, h3 { color: var(--ink); letter-spacing: -0.025em; }
    h2 { font-size: 1.35rem !important; font-weight: 720 !important; }
    h3 { font-size: 1.04rem !important; font-weight: 700 !important; }

    [data-testid="stSidebar"] {
        background: #fbfcfe;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.35rem;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted);
        font-size: 0.86rem;
        line-height: 1.55;
    }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--ink);
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #ffffff;
        border: 1px dashed #bfd0dc;
        border-radius: 12px;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--teal);
        background: #f7fcfb;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: var(--muted);
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        border-radius: 10px;
        border-color: #d8e2eb;
        background: white;
    }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 15px 17px;
        box-shadow: 0 2px 8px rgba(20, 43, 65, 0.035);
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-weight: 600;
        font-size: 0.78rem;
    }
    [data-testid="stMetricValue"] {
        color: var(--ink);
        font-weight: 750;
        font-size: 1.55rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line) !important;
        border-radius: 16px !important;
        background: var(--surface);
        box-shadow: 0 3px 12px rgba(20, 43, 65, 0.035);
    }
    [data-testid="stImage"] img {
        border-radius: 10px;
        border: 1px solid #e8edf2;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 680;
        min-height: 2.7rem;
        transition: all 120ms ease-in-out;
    }
    .stDownloadButton > button[kind="primary"] {
        background: var(--teal);
        border: 1px solid var(--teal);
    }
    .stDownloadButton > button[kind="primary"]:hover {
        background: #176f6c;
        border-color: #176f6c;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 1px solid var(--line);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px 9px 0 0;
        padding: 0.65rem 1rem;
        color: var(--muted);
        font-weight: 650;
    }
    .stTabs [aria-selected="true"] {
        color: var(--teal) !important;
    }
    .stAlert { border-radius: 12px; }

    .hero-panel {
        position: relative;
        overflow: hidden;
        padding: 27px 30px 25px 30px;
        margin-bottom: 1.35rem;
        border-radius: 20px;
        color: #ffffff;
        background: linear-gradient(118deg, #122b42 0%, #17455a 66%, #1b6868 100%);
        box-shadow: 0 10px 28px rgba(18, 43, 66, 0.13);
    }
    .hero-panel:after {
        content: "";
        position: absolute;
        width: 250px;
        height: 250px;
        right: -62px;
        top: -122px;
        border: 1px solid rgba(255,255,255,0.13);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255,255,255,0.035), 0 0 0 58px rgba(255,255,255,0.025);
        pointer-events: none;
    }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 5px 10px;
        border: 1px solid rgba(255,255,255,0.22);
        border-radius: 999px;
        background: rgba(255,255,255,0.09);
        color: #d8efed;
        font-size: 0.69rem;
        font-weight: 750;
        letter-spacing: 0.105em;
        text-transform: uppercase;
    }
    .hero-title {
        margin: 15px 0 7px 0;
        color: #ffffff !important;
        font-size: clamp(1.85rem, 3vw, 2.55rem) !important;
        line-height: 1.12;
        letter-spacing: -0.045em;
        font-weight: 780 !important;
    }
    .hero-title span { color: #83d3c8; }
    .hero-description {
        max-width: 820px;
        margin: 0;
        color: #d5e1e9;
        font-size: 0.94rem;
        line-height: 1.65;
    }
    .hero-foot {
        display: flex;
        flex-wrap: wrap;
        gap: 9px;
        margin-top: 18px;
    }
    .hero-chip {
        padding: 6px 10px;
        border-radius: 8px;
        background: rgba(255,255,255,0.10);
        color: #e9f5f5;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .side-brand {
        padding: 7px 2px 18px 2px;
        border-bottom: 1px solid var(--line);
        margin-bottom: 17px;
    }
    .side-brand-mark {
        display: inline-flex;
        width: 40px;
        height: 40px;
        align-items: center;
        justify-content: center;
        border-radius: 12px;
        background: #e7f3f2;
        font-size: 1.25rem;
        margin-bottom: 10px;
    }
    .side-brand-title {
        color: var(--ink);
        font-size: 1.02rem;
        font-weight: 760;
    }
    .side-brand-subtitle {
        color: var(--muted);
        font-size: 0.75rem;
        margin-top: 4px;
        line-height: 1.5;
    }
    .side-step {
        margin: 13px 0 8px 0;
        color: #718397;
        font-size: 0.68rem;
        font-weight: 800;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .section-heading {
        display: flex;
        align-items: center;
        gap: 11px;
        margin: 1.55rem 0 0.9rem 0;
    }
    .section-number {
        display: inline-flex;
        width: 30px;
        height: 30px;
        flex: 0 0 30px;
        align-items: center;
        justify-content: center;
        border-radius: 9px;
        background: var(--teal-soft);
        color: var(--teal);
        font-size: 0.75rem;
        font-weight: 800;
    }
    .section-title {
        color: var(--ink);
        font-size: 1.12rem;
        font-weight: 760;
        letter-spacing: -0.02em;
    }
    .section-subtitle {
        margin-top: 2px;
        color: var(--muted);
        font-size: 0.78rem;
    }
    .visual-kicker {
        margin-bottom: 5px;
        color: #718397;
        font-size: 0.66rem;
        font-weight: 800;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .visual-title {
        margin-bottom: 10px;
        color: var(--ink);
        font-size: 0.98rem;
        font-weight: 750;
    }
    .soft-note {
        padding: 13px 15px;
        border: 1px solid #dcebe9;
        border-radius: 12px;
        background: #f0f8f7;
        color: #315f60;
        font-size: 0.83rem;
        line-height: 1.55;
    }
    .empty-panel {
        padding: 30px;
        border: 1px dashed #cbd8e3;
        border-radius: 17px;
        background: rgba(255,255,255,0.72);
        text-align: center;
    }
    .empty-icon { font-size: 2rem; margin-bottom: 8px; }
    .empty-title { color: var(--ink); font-size: 1.12rem; font-weight: 750; }
    .empty-copy { color: var(--muted); font-size: 0.85rem; margin-top: 5px; }
    .footer-note {
        margin-top: 2.2rem;
        padding-top: 15px;
        border-top: 1px solid var(--line);
        color: #8291a0;
        font-size: 0.74rem;
        line-height: 1.6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Image processing and evaluation helpers
# -----------------------------------------------------------------------------
def safe_filename(filename: str, fallback: str) -> str:
    """Return a filesystem-friendly filename stem."""
    stem = Path(filename or fallback).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned or fallback


def read_uploaded_image(uploaded_file: Any) -> tuple[Image.Image, np.ndarray]:
    """Read an uploaded image, apply EXIF orientation, and return RGB + grayscale arrays."""
    image = Image.open(io.BytesIO(uploaded_file.getvalue()))
    image = ImageOps.exif_transpose(image).convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return image, gray


def read_uploaded_mask(uploaded_file: Any) -> tuple[Image.Image, np.ndarray]:
    """Read a ground-truth mask and binarize it using the project's >127 rule."""
    image = Image.open(io.BytesIO(uploaded_file.getvalue()))
    image = ImageOps.exif_transpose(image).convert("L")
    gray_mask = np.asarray(image, dtype=np.uint8)
    binary_mask = (gray_mask > MASK_THRESHOLD).astype(np.uint8)
    return image, binary_mask


def adaptive_gaussian_mask(gray: np.ndarray, block_size: int, c_value: int) -> np.ndarray:
    """Generate a 0/1 crack mask using inverse Adaptive Gaussian Thresholding."""
    result = cv2.adaptiveThreshold(
        gray,
        maxValue=1,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY_INV,
        blockSize=int(block_size),
        C=float(c_value),
    )
    return (result > 0).astype(np.uint8)


def otsu_mask(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Generate a 0/1 crack mask using inverse global Otsu thresholding."""
    threshold_value, result = cv2.threshold(
        gray,
        0,
        1,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    return (result > 0).astype(np.uint8), float(threshold_value)


def crack_proportion(mask: np.ndarray) -> float:
    """Return foreground proportion as a percentage."""
    return float(np.count_nonzero(mask) / mask.size * 100.0)


def safe_divide(numerator: int, denominator: int) -> float:
    """Return NaN when a metric denominator is zero."""
    if denominator == 0:
        return float("nan")
    return float(numerator / denominator)


def evaluate_mask(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float | int]:
    """Calculate pixel-level binary metrics with crack pixels as the positive class."""
    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)

    tp = int(np.count_nonzero(pred & gt))
    tn = int(np.count_nonzero(~pred & ~gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    total = int(pred.size)

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2 * tp, 2 * tp + fp + fn)
    iou = safe_divide(tp, tp + fp + fn)
    accuracy = safe_divide(tp + tn, total)
    mse = float(np.mean((prediction.astype(np.float32) - ground_truth.astype(np.float32)) ** 2))

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "IoU": iou,
        "Accuracy": accuracy,
        "MSE (diagnostik)": mse,
    }


def png_bytes(image: Image.Image | np.ndarray, *, binary_mask: bool = False) -> bytes:
    """Encode a PIL image or array as PNG without changing grayscale intensity."""
    if isinstance(image, np.ndarray):
        array = np.asarray(image, dtype=np.uint8)
        if array.ndim == 2:
            if binary_mask:
                array = array * 255
            pil_image = Image.fromarray(array, mode="L")
        else:
            pil_image = Image.fromarray(array, mode="RGB")
    else:
        pil_image = image
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return buffer.getvalue()


def build_results_zip(
    *,
    original_image: Image.Image,
    gray: np.ndarray,
    adaptive_mask: np.ndarray,
    otsu_binary_mask: np.ndarray,
    ground_truth: np.ndarray | None,
    metrics_frame: pd.DataFrame,
    config: dict[str, Any],
) -> bytes:
    """Build a ZIP containing outputs, configuration, and evaluation CSV."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("citra_asli.png", png_bytes(original_image))
        archive.writestr("citra_grayscale.png", png_bytes(gray))
        archive.writestr("mask_adaptive_gaussian.png", png_bytes(adaptive_mask, binary_mask=True))
        archive.writestr("mask_otsu.png", png_bytes(otsu_binary_mask, binary_mask=True))
        if ground_truth is not None:
            archive.writestr("ground_truth_biner.png", png_bytes(ground_truth, binary_mask=True))

        csv_buffer = io.StringIO()
        metrics_frame.to_csv(csv_buffer, index=False)
        archive.writestr("evaluasi_satu_citra.csv", csv_buffer.getvalue())
        archive.writestr(
            "konfigurasi_eksperimen.json",
            json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False),
        )
        archive.writestr(
            "PETUNJUK.txt",
            (
                "Hasil aplikasi Concrete Crack Segmentation\n"
                "Mask foreground/retakan bernilai putih (255); background bernilai hitam (0).\n"
                "Ground-truth dibinarisasi dengan aturan grayscale > 127.\n"
                "MSE hanya disertakan sebagai diagnostik tambahan.\n"
                "Proporsi piksel bukan ukuran fisik retakan dalam cm atau cm2.\n"
                "Aplikasi ini mendemonstrasikan satu citra; evaluasi seluruh test set\n"
                "tetap dilakukan melalui notebook eksperimen.\n"
            ),
        )
    return buffer.getvalue()


def section_heading(number: str, title: str, subtitle: str | None = None) -> None:
    subtitle_html = f'<div class="section-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="section-heading"><div class="section-number">{number}</div>'
        f'<div><div class="section-title">{title}</div>{subtitle_html}</div></div>',
        unsafe_allow_html=True,
    )


def visual_card(kicker: str, title: str) -> None:
    st.markdown(
        f'<div class="visual-kicker">{kicker}</div><div class="visual-title">{title}</div>',
        unsafe_allow_html=True,
    )


def metric_display(value: Any) -> str:
    if pd.isna(value):
        return "Tidak terdefinisi"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}".replace(",", ".")
    return f"{float(value):.6f}"


# -----------------------------------------------------------------------------
# Sidebar: inputs and parameters
# -----------------------------------------------------------------------------
with st.sidebar:
    logo_path = Path(__file__).resolve().parent / "logoULM.png"
    if logo_path.exists():
        st.image(str(logo_path), width=40)

    st.markdown(
        """
        <div class="side-brand">
          <div class="side-brand-title">Concrete Crack Analysis</div>
          <div class="side-brand-subtitle">Pengolahan Citra Digital<br>Segmentasi retakan beton berbasis thresholding</div>
        </div>
        <div class="side-step">01 · Data masukan</div>
        """,
        unsafe_allow_html=True,
    )

uploaded_image = st.sidebar.file_uploader(
    "Citra beton",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    key="crack_image",
    help="Pilih satu citra permukaan beton untuk diproses.",
)
uploaded_mask = st.sidebar.file_uploader(
    "Ground-truth mask (opsional)",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    key="ground_truth_mask",
    help="Unggah mask pasangan dari citra yang sama. Ukuran harus identik; aplikasi tidak melakukan resize.",
)
st.sidebar.caption("Ground-truth hanya digunakan untuk evaluasi, bukan sebagai input metode segmentasi.")

st.sidebar.markdown('<div class="side-step">02 · Parameter metode</div>', unsafe_allow_html=True)
with st.sidebar.expander("Adaptive Gaussian Thresholding", expanded=True):
    block_size = st.selectbox(
        "Ukuran jendela · blockSize",
        options=[11, 21, 31],
        index=0,
        help="Ukuran lingkungan lokal dan harus berupa bilangan ganjil lebih besar dari 1.",
    )
    c_value = st.selectbox(
        "Konstanta pengurang · C",
        options=[2, 5, 10],
        index=2,
        help="Konstanta yang dikurangkan dari rata-rata lokal berbobot Gaussian.",
    )
st.sidebar.markdown(
    '<div class="soft-note">Parameter awal mengikuti hasil pemilihan pada validation: '
    '<b>blockSize = 11</b> dan <b>C = 10</b>.</div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown('<div class="side-step">03 · Panduan</div>', unsafe_allow_html=True)
st.sidebar.caption(
    "Gunakan citra dan mask yang benar-benar berpasangan. Untuk menghentikan aplikasi, "
    "tekan Ctrl + C pada terminal."
)


# -----------------------------------------------------------------------------
# Main page: visual header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-panel">
      <div class="hero-eyebrow">Pengolahan Citra Digital</div>
      <div class="hero-title">Concrete Crack <span>Segmentation</span></div>
      <p class="hero-description">
        Aplikasi untuk membandingkan Adaptive Gaussian Thresholding sebagai metode ambang lokal
        dan Otsu Thresholding sebagai metode ambang global pada citra permukaan beton.
      </p>
      <div class="hero-foot">
        <span class="hero-chip">Input citra</span>
        <span class="hero-chip">Segmentasi</span>
        <span class="hero-chip">Evaluasi piksel</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if uploaded_image is None:
    st.markdown(
        """
        <div class="empty-panel">
          <div class="empty-icon"></div>
          <div class="empty-title"> Analisis citra beton</div>
          <div class="empty-copy">Upload satu citra melalui panel di sebelah kiri untuk melihat hasil segmentasi.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    section_heading("01", "Alur analisis", "Tahapan yang dijalankan aplikasi")
    step1, step2, step3 = st.columns(3)
    with step1:
        with st.container(border=True):
            st.markdown("**01 · Input & grayscale**")
            st.caption("Citra RGB dibaca dan dikonversi ke grayscale.")
    with step2:
        with st.container(border=True):
            st.markdown("**02 · Segmentasi**")
            st.caption("Adaptive Gaussian dan Otsu menghasilkan mask prediksi secara terpisah.")
    with step3:
        with st.container(border=True):
            st.markdown("**03 · Evaluasi**")
            st.caption("Mask prediksi dibandingkan dengan ground-truth jika tersedia.")
    st.stop()

try:
    original_image, gray_image = read_uploaded_image(uploaded_image)
except Exception as exc:  # noqa: BLE001 - provide a useful upload error
    st.error(f"Citra tidak dapat dibaca. file harus gambar yang valid. Detail: {exc}")
    st.stop()

height, width = gray_image.shape
if min(height, width) <= max(block_size, 3):
    st.error(
        f"Dimensi citra terlalu kecil untuk blockSize={block_size}. "
        "Pilih citra dengan lebar dan tinggi yang lebih besar dari ukuran jendela."
    )
    st.stop()

adaptive_prediction = adaptive_gaussian_mask(gray_image, block_size, c_value)
otsu_prediction, otsu_threshold_value = otsu_mask(gray_image)

# Ground-truth validation: no resizing is performed.
ground_truth_binary: np.ndarray | None = None
if uploaded_mask is not None:
    try:
        _, candidate_ground_truth = read_uploaded_mask(uploaded_mask)
        if candidate_ground_truth.shape != gray_image.shape:
            st.error(
                "Ukuran ground-truth tidak sama dengan citra input "
                f"(mask: {candidate_ground_truth.shape[1]} × {candidate_ground_truth.shape[0]}, "
                f"citra: {width} × {height}). Aplikasi tidak melakukan resize otomatis; "
                "evaluasi tidak dijalankan."
            )
        else:
            ground_truth_binary = candidate_ground_truth
    except Exception as exc:  # noqa: BLE001
        st.error(f"Ground-truth mask tidak dapat dibaca: {exc}")
        st.stop()

# Image summary cards
section_heading("01", "Ringkasan citra", "Informasi input dan konfigurasi yang sedang digunakan")
summary_cols = st.columns(4)
with summary_cols[0]:
    st.metric("Nama file", uploaded_image.name)
with summary_cols[1]:
    st.metric("Resolusi", f"{width} × {height}")
with summary_cols[2]:
    st.metric("Ambang Otsu", f"{otsu_threshold_value:.2f}")
with summary_cols[3]:
    st.metric("Adaptive Gaussian", f"{block_size} / C {c_value}")

if ground_truth_binary is not None:
    st.markdown(
        '<div class="soft-note">✓ <b>Ground-truth valid.</b> Dimensi mask sesuai dengan citra. '
        'Evaluasi tingkat piksel dapat dilakukan.</div>',
        unsafe_allow_html=True,
    )
elif uploaded_mask is None:
    st.info(
        "Ground-truth belum diunggah. Hasil segmentasi dan proporsi piksel tetap tersedia, "
        "sedangkan metrik evaluasi akan aktif setelah mask pasangan ditambahkan."
    )

# Input images
section_heading("02", "Input dan prapemrosesan", "Periksa citra asli dan hasil konversi grayscale")
input_col1, input_col2 = st.columns(2, gap="large")
with input_col1:
    with st.container(border=True):
        visual_card("INPUT A · ORIGINAL", "Citra beton asli")
        st.image(original_image, use_container_width=True)
        st.caption(f"{uploaded_image.name} · RGB")
with input_col2:
    with st.container(border=True):
        visual_card("INPUT B · PREPROCESSING", "Citra grayscale")
        st.image(gray_image, clamp=True, use_container_width=True)
        st.caption("Konversi RGB ke grayscale · tanpa resize atau peningkatan kontras")

# Prediction results
section_heading("03", "Perbandingan hasil segmentasi", "Kelas foreground (putih) menunjukkan piksel yang terdeteksi sebagai retakan")
pred_col1, pred_col2 = st.columns(2, gap="large")
with pred_col1:
    with st.container(border=True):
        visual_card("METODE A · AMBANG LOKAL", "Adaptive Gaussian Thresholding")
        st.image(adaptive_prediction * 255, clamp=True, use_container_width=True)
        st.caption(f"blockSize = {block_size} · C = {c_value} · THRESH_BINARY_INV")
with pred_col2:
    with st.container(border=True):
        visual_card("METODE B · AMBANG GLOBAL", "Otsu Thresholding")
        st.image(otsu_prediction * 255, clamp=True, use_container_width=True)
        st.caption(f"Ambang otomatis = {otsu_threshold_value:.2f} · THRESH_BINARY_INV")

if ground_truth_binary is not None:
    section_heading("04", "Ground-truth mask", "Mask acuan yang digunakan hanya pada tahap evaluasi")
    gt_col1, gt_col2 = st.columns([1, 2], gap="large")
    with gt_col1:
        with st.container(border=True):
            visual_card("LABEL ACUAN", "Ground-truth biner")
            st.image(ground_truth_binary * 255, clamp=True, use_container_width=True)
            st.caption(f"{uploaded_mask.name} · threshold grayscale > 127")
    with gt_col2:
        with st.container(border=True):
            st.markdown("**Mengapa mask ini diperlukan?**")
            st.write(
                "Ground-truth menunjukkan label retakan yang menjadi acuan. Aplikasi menghitung "
                "kesesuaian setiap mask prediksi terhadap label ini pada tingkat piksel. "
                "Mask acuan tidak dimasukkan ke proses Adaptive Gaussian maupun Otsu."
            )
            st.markdown(
                '<div class="soft-note">nama file dan pasangan citra mask harus berasal dari '
                'sampel yang sama. Aplikasi mempertahankan ukuran asli dan tidak melakukan resize otomatis.</div>',
                unsafe_allow_html=True,
            )

# Crack proportion analysis
section_heading("05" if ground_truth_binary is not None else "04", "Proporsi piksel retakan", "Persentase piksel foreground terhadap seluruh piksel citra")
adaptive_proportion = crack_proportion(adaptive_prediction)
otsu_proportion = crack_proportion(otsu_prediction)
proportion_rows: list[dict[str, Any]] = [
    {"Metode": "Adaptive Gaussian", "Proporsi retakan (%)": adaptive_proportion},
    {"Metode": "Otsu", "Proporsi retakan (%)": otsu_proportion},
]
if ground_truth_binary is not None:
    gt_proportion = crack_proportion(ground_truth_binary)
    proportion_rows.append({"Metode": "Ground-truth", "Proporsi retakan (%)": gt_proportion})
    proportion_rows[0]["Selisih absolut terhadap GT (poin persentase)"] = abs(adaptive_proportion - gt_proportion)
    proportion_rows[1]["Selisih absolut terhadap GT (poin persentase)"] = abs(otsu_proportion - gt_proportion)
    proportion_rows[2]["Selisih absolut terhadap GT (poin persentase)"] = 0.0

proportion_frame = pd.DataFrame(proportion_rows)
prop_col1, prop_col2 = st.columns([1.1, 1], gap="large")
with prop_col1:
    with st.container(border=True):
        st.markdown("**Ringkasan proporsi**")
        if ground_truth_binary is not None:
            pc1, pc2, pc3 = st.columns(3)
            pc1.metric("Adaptive", f"{adaptive_proportion:.3f}%")
            pc2.metric("Otsu", f"{otsu_proportion:.3f}%")
            pc3.metric("Ground-truth", f"{gt_proportion:.3f}%")
        else:
            pc1, pc2 = st.columns(2)
            pc1.metric("Adaptive Gaussian", f"{adaptive_proportion:.3f}%")
            pc2.metric("Otsu", f"{otsu_proportion:.3f}%")
        st.dataframe(
            proportion_frame.style.format(
                {
                    "Proporsi retakan (%)": "{:.6f}",
                    "Selisih absolut terhadap GT (poin persentase)": "{:.6f}",
                },
                na_rep="—",
            ),
            use_container_width=True,
            hide_index=True,
        )
with prop_col2:
    with st.container(border=True):
        st.markdown("**Perbandingan proporsi**")
        chart_data = proportion_frame[["Metode", "Proporsi retakan (%)"]].set_index("Metode")
        st.bar_chart(chart_data, use_container_width=True)
        st.caption("Grafik menunjukkan proporsi area yang diprediksi sebagai retakan, bukan ukuran fisik retakan.")

# Quantitative evaluation
section_heading("06" if ground_truth_binary is not None else "05", "Evaluasi segmentasi", "Perbandingan prediksi terhadap ground-truth pada tingkat piksel")
metrics_rows: list[dict[str, Any]] = []
if ground_truth_binary is not None:
    for method_name, prediction in [
        ("Adaptive Gaussian", adaptive_prediction),
        ("Otsu", otsu_prediction),
    ]:
        row: dict[str, Any] = {"Metode": method_name}
        row.update(evaluate_mask(prediction, ground_truth_binary))
        row["Proporsi prediksi (%)"] = crack_proportion(prediction)
        row["Proporsi GT (%)"] = crack_proportion(ground_truth_binary)
        row["Selisih proporsi (poin persentase)"] = abs(
            row["Proporsi prediksi (%)"] - row["Proporsi GT (%)"]
        )
        metrics_rows.append(row)
    metrics_frame = pd.DataFrame(metrics_rows)

    eval_tab1, eval_tab2 = st.tabs(["Ringkasan metrik", "Rincian confusion counts"])
    with eval_tab1:
        summary_metrics = metrics_frame[["Metode", "Precision", "Recall", "F1-score", "IoU", "Accuracy"]]
        st.dataframe(
            summary_metrics.style.format(
                {column: "{:.6f}" for column in ["Precision", "Recall", "F1-score", "IoU", "Accuracy"]},
                na_rep="Tidak terdefinisi",
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Precision mengukur ketepatan prediksi retakan; Recall mengukur piksel retakan acuan yang berhasil ditemukan. "
            "F1-score dan IoU merangkum kesesuaian mask."
        )
    with eval_tab2:
        detail_columns = ["Metode", "TP", "TN", "FP", "FN", "MSE (diagnostik)", "Proporsi prediksi (%)", "Proporsi GT (%)", "Selisih proporsi (poin persentase)"]
        st.dataframe(
            metrics_frame[detail_columns].style.format(
                {
                    "MSE (diagnostik)": "{:.6f}",
                    "Proporsi prediksi (%)": "{:.6f}",
                    "Proporsi GT (%)": "{:.6f}",
                    "Selisih proporsi (poin persentase)": "{:.6f}",
                },
                na_rep="Tidak terdefinisi",
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "TP = retakan benar terdeteksi; TN = background benar; FP = background salah terdeteksi sebagai retakan; "
            "FN = retakan yang terlewat. MSE hanya diagnostik tambahan."
        )
else:
    metrics_frame = pd.DataFrame(
        [
            {"Metode": "Adaptive Gaussian", "Proporsi prediksi (%)": adaptive_proportion},
            {"Metode": "Otsu", "Proporsi prediksi (%)": otsu_proportion},
        ]
    )
    st.markdown(
        '<div class="soft-note"><b>Evaluasi kuantitatif belum aktif.</b> Unggah ground-truth mask '
        'yang berpasangan dan berdimensi sama dengan citra untuk menghitung TP, TN, FP, FN, '
        'Precision, Recall, F1-score, IoU, dan Accuracy.</div>',
        unsafe_allow_html=True,
    )

# Export
section_heading("07" if ground_truth_binary is not None else "06", "Ekspor hasil", "Simpan visualisasi, data evaluasi, dan konfigurasi eksperimen")
config: dict[str, Any] = {
    "application": APP_TITLE,
    "input_filename": uploaded_image.name,
    "image_width_pixels": int(width),
    "image_height_pixels": int(height),
    "adaptive_gaussian": {
        "adaptive_method": "ADAPTIVE_THRESH_GAUSSIAN_C",
        "threshold_type": "THRESH_BINARY_INV",
        "blockSize": int(block_size),
        "C": int(c_value),
        "output_foreground_value": 1,
    },
    "otsu": {
        "threshold_type": "THRESH_BINARY_INV + THRESH_OTSU",
        "threshold_value": float(otsu_threshold_value),
        "output_foreground_value": 1,
    },
    "ground_truth": {
        "uploaded": bool(uploaded_mask is not None),
        "filename": uploaded_mask.name if uploaded_mask is not None else None,
        "binarization_rule": f"grayscale > {MASK_THRESHOLD}",
        "dimensions_match": bool(ground_truth_binary is not None),
        "evaluation_performed": bool(ground_truth_binary is not None),
    },
    "foreground_class": "crack",
    "notes": [
        "Ground-truth is used only after prediction for evaluation.",
        "No automatic resizing is performed.",
        "Pixel proportion is not a physical crack measurement.",
        "This GUI processes one image at a time; full test-set evaluation belongs in the notebook.",
    ],
}

zip_bytes = build_results_zip(
    original_image=original_image,
    gray=gray_image,
    adaptive_mask=adaptive_prediction,
    otsu_binary_mask=otsu_prediction,
    ground_truth=ground_truth_binary,
    metrics_frame=metrics_frame,
    config=config,
)

with st.container(border=True):
    export_col1, export_col2 = st.columns([2, 1])
    with export_col1:
        st.markdown("**Paket hasil analisis siap disimpan**")
        st.caption("ZIP berisi citra asli, grayscale, mask prediksi, ground-truth (jika tersedia), CSV evaluasi, dan konfigurasi JSON.")
    with export_col2:
        st.download_button(
            label="Unduh hasil analisis · ZIP",
            data=zip_bytes,
            file_name=f"hasil_segmentasi_{safe_filename(uploaded_image.name, 'citra_beton')}.zip",
            mime="application/zip",
            type="primary",
            use_container_width=True,
        )

st.markdown(
    '<div class="footer-note"></div>',
    unsafe_allow_html=True,
)
