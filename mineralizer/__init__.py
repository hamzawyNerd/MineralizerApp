"""Mineralizer: instance segmentation of mineral grains in microscope images,
with per-class counts, areas and area fractions.

The public entry point is :func:`measure_image`, which takes an image array and
returns a :class:`mineralizer.quantify.Analysis`.
"""

from __future__ import annotations

import numpy as np

from . import config, export, quantify, segmenter, visualize
from .averaging import average_analyses, average_image_pair
from .quantify import Analysis, extract_polygons, quantify as measure_instances

__all__ = [
    "Analysis",
    "average_analyses",
    "average_image_pair",
    "config",
    "export",
    "extract_polygons",
    "measure_image",
    "quantify",
    "segmenter",
    "visualize",
]


def measure_image(
    model,
    image_bgr: np.ndarray,
    sample_name: str = "sample",
    fraction: str = "",
    filename: str = "",
    confidence_threshold: float | None = None,
    mask_threshold: float | None = None,
) -> Analysis:
    """Segment one image and measure it.

    ``image_bgr`` is an image as OpenCV loads it (BGR, ``uint8``).
    """
    segmentation = segmenter.segment(model, image_bgr, confidence_threshold)
    return measure_instances(
        segmentation.instances,
        segmentation.image_shape,
        sample_name=sample_name,
        fraction=fraction,
        filename=filename,
        mask_threshold=mask_threshold,
    )
