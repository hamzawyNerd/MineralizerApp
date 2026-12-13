"""One analysis, end to end, with no interface attached.

``analyse`` is what the Streamlit app calls for a single uploaded image (or a
pair of captures). Keeping it out of ``app.py`` means the whole path - segment,
measure, draw, package for the session - can be tested without Streamlit.
"""

from __future__ import annotations

from datetime import datetime

import cv2
import numpy as np

from . import quantify, segmenter, visualize
from .averaging import average_image_pair


def analyse(
    model,
    image_bgr: np.ndarray,
    second_bgr: np.ndarray | None = None,
    sample_name: str = "sample",
    fraction: str = "",
    filename: str = "",
    confidence_threshold: float | None = None,
    mask_threshold: float | None = None,
    timestamp: datetime | None = None,
) -> dict:
    """Segment, measure and draw one field.

    Returns a dict ready for the session table: the record in the export shape,
    the overlay as PNG bytes, and the counts that are not part of the export
    (how many instances were detected, how many could be measured, and how much
    area was detected in total).
    """
    working = (
        average_image_pair(image_bgr, second_bgr)
        if second_bgr is not None
        else image_bgr
    )
    segmentation = segmenter.segment(model, working, confidence_threshold)
    analysis = quantify.quantify(
        segmentation.instances,
        segmentation.image_shape,
        sample_name=sample_name,
        fraction=fraction,
        filename=filename or f"{sample_name}.png",
        timestamp=timestamp,
        mask_threshold=mask_threshold,
    )
    overlay = visualize.draw_overlay(working, analysis.polygons)
    ok, encoded = cv2.imencode(".png", overlay)
    if not ok:  # pragma: no cover - cv2 failing to encode a PNG is not a case to handle
        raise RuntimeError("Could not encode the overlay as PNG.")

    return {
        "record": analysis.to_record(),
        "overlay": encoded.tobytes(),
        "detected": analysis.instances_detected,
        "measured": analysis.instances_measured,
        "total_area": analysis.total_detected_area,
        "averaged_pair": second_bgr is not None,
    }
