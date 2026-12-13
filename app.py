"""Streamlit demo for Mineralizer.

Runs the same measurement as the internal application on an image the visitor
uploads: instance segmentation, per-class counts, per-class mask areas, per-class
area fractions, and a downloadable table of the numbers.

No sample image ships with this repository, and none is needed: the demo works
on whatever image the visitor brings.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image

from mineralizer import config, export, pipeline, segmenter
from mineralizer.averaging import average_analyses

st.set_page_config(
    page_title="Mineralizer — mineral grain segmentation",
    page_icon="🔬",
    layout="wide",
)

IMAGE_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]


@st.cache_resource(show_spinner="Loading segmentation weights…")
def _load_model(path: str):
    return segmenter.load_model(path)


def _to_bgr(uploaded_file) -> np.ndarray | None:
    """Read an upload as OpenCV expects it: uint8, BGR."""
    if uploaded_file is None:
        return None
    image = Image.open(uploaded_file).convert("RGB")
    return np.array(image)[:, :, ::-1].copy()


# --- Sidebar ---------------------------------------------------------------
st.sidebar.title("Mineralizer")
st.sidebar.caption("Mineral grain segmentation and quantification")

weights_path = config.resolve_weights_path()
if weights_path is None:
    st.sidebar.error("No weights file")
else:
    st.sidebar.success(f"Weights: `{weights_path.name}`")

sample_name = st.sidebar.text_input("Sample name", value="sample_01")
fraction = st.sidebar.selectbox("Sample fraction", config.SAMPLE_FRACTIONS, index=0)
st.sidebar.caption(
    "The fraction is recorded with the sample. It selects no model: one weights "
    "file serves every fraction, and the model's five classes are garnet, green "
    "silica, ilmenite, rutile and zircon. Leucoxene is a fraction label, not a "
    "predicted class."
)

with st.sidebar.expander("Measurement settings"):
    confidence_threshold = st.slider(
        "Detection confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=config.BOX_CONFIDENCE_THRESHOLD,
        step=0.05,
        help="Applied to the boxes the model returns. Raising it removes weak "
        "detections, which changes every number below.",
    )
    mask_threshold = st.slider(
        "Mask threshold",
        min_value=0.10,
        max_value=0.90,
        value=config.MASK_THRESHOLD,
        step=0.05,
        help="A pixel counts as mineral when the mask probability exceeds this.",
    )

if st.sidebar.button("Clear session"):
    st.session_state.pop("analyses", None)
    st.rerun()

# --- Header ----------------------------------------------------------------
st.title("Mineralizer")
st.markdown(
    "Instance segmentation of mineral grains in microscope images, with per-class "
    "counts, mask areas and area fractions. Upload your own microscope image; "
    "nothing here needs the training data."
)

if weights_path is None:
    st.error(config.weights_instructions())
    st.stop()

model = _load_model(str(weights_path))
weight_names = segmenter.model_class_names(model)
if weight_names and set(weight_names) != set(config.CLASS_IDS):
    st.warning(
        "These weights declare a different number of classes than this build "
        f"expects ({len(weight_names)} against {len(config.CLASS_IDS)}). "
        "Measurements map class ids through the fixed map in "
        "`mineralizer/config.py`; check it against the weights before trusting "
        "the labels."
    )

# --- Upload ----------------------------------------------------------------
upload_column, second_column = st.columns(2)
with upload_column:
    uploaded = st.file_uploader("Microscope image", type=IMAGE_TYPES)
with second_column:
    uploaded_second = st.file_uploader(
        "Second capture of the same field (optional)",
        type=IMAGE_TYPES,
        help="The lab workflow records each field twice and averages the pair "
        "before analysis, which flattens the illumination gradient.",
    )

image_bgr = _to_bgr(uploaded)
second_bgr = _to_bgr(uploaded_second)

if image_bgr is not None:
    preview_column, run_column = st.columns([3, 1])
    with preview_column:
        st.image(
            image_bgr[:, :, ::-1],
            caption=f"{uploaded.name} — {image_bgr.shape[1]}x{image_bgr.shape[0]} px",
        )
    with run_column:
        st.metric("Height", f"{image_bgr.shape[0]} px")
        st.metric("Width", f"{image_bgr.shape[1]} px")
        run = st.button("Analyse", type="primary", use_container_width=True)

    if run:
        with st.spinner("Segmenting…"):
            entry = pipeline.analyse(
                model,
                image_bgr,
                second_bgr=second_bgr,
                sample_name=sample_name,
                fraction=fraction,
                filename=f"{sample_name}.png",
                confidence_threshold=float(confidence_threshold),
                mask_threshold=float(mask_threshold),
                timestamp=datetime.now(),
            )
        st.session_state.setdefault("analyses", []).append(entry)
        st.rerun()

# --- Results ---------------------------------------------------------------
entries = st.session_state.get("analyses", [])
if entries:
    latest = entries[-1]
    record = latest["record"]

    st.subheader("Latest analysis")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Instances detected", latest["detected"])
    metric_columns[1].metric("Instances measured", latest["measured"])
    metric_columns[2].metric("Detected mineral area", f"{latest['total_area']:,.0f} px")
    metric_columns[3].metric(
        "Capture", "UP + DOWN averaged" if latest["averaged_pair"] else "single image"
    )

    image_column, table_column = st.columns([3, 2])
    with image_column:
        st.image(latest["overlay"], caption="Segmented overlay")
    with table_column:
        rows = [
            {
                "Mineral": name,
                "Count": record["minerals"]["counts"][name],
                "Area (px)": round(record["minerals"]["areas"][name], 1),
                "Fraction (%)": round(record["minerals"]["ratios"][name], 2),
            }
            for name in config.CLASS_NAMES
        ]
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption(
            "Fractions are shares of the detected mineral area, not of the whole "
            "field of view: background, epoxy and anything the model missed are "
            "outside the denominator."
        )

    st.subheader(
        f"Session — {len(entries)} "
        + ("analysis" if len(entries) == 1 else "analyses")
    )
    records = [entry["record"] for entry in entries]
    average = average_analyses(records)
    st.dataframe(
        export.session_rows(records, sample_name, average),
        hide_index=True,
        use_container_width=True,
    )

    download_columns = st.columns(2)
    with download_columns[0]:
        st.download_button(
            "Download measurements (CSV)",
            data=export.session_csv(records, sample_name, average),
            file_name=f"{sample_name}_measurements.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with download_columns[1]:
        st.download_button(
            "Download annotations (YOLO polygons)",
            data=export.annotations_zip(records),
            file_name=f"{sample_name}_annotations.zip",
            mime="application/zip",
            use_container_width=True,
        )
    st.caption(
        "The annotation export writes the polygons of the images you uploaded, in "
        "the format the model was trained with. It contains nothing else."
    )

# --- Footer ----------------------------------------------------------------
st.divider()
st.caption(
    "Areas are pixel counts and fractions are shares of detected mineral area. "
    "No pixel-to-micron calibration and no accuracy metric are applied here; see "
    "the README for what is and is not measured."
)
