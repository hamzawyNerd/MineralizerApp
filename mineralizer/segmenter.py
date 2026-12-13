"""Model loading and inference.

The heavy imports (torch, ultralytics) live inside :func:`load_model` so the
measurement maths, the export and the tests can run without a deep-learning
stack installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config


@dataclass
class Instance:
    """One detected grain."""

    class_id: int
    confidence: float
    mask: np.ndarray  # bool, image-shaped


@dataclass
class Segmentation:
    """Everything one forward pass returned."""

    instances: list[Instance] = field(default_factory=list)
    image_shape: tuple[int, int] = (0, 0)  # (height, width)
    class_names_from_weights: dict[int, str] = field(default_factory=dict)
    detections_before_threshold: int = 0


def load_model(weights_path: str):
    """Load a YOLO segmentation model from ``weights_path``."""
    from ultralytics import YOLO  # imported lazily, see module docstring

    model = YOLO(weights_path)
    try:
        model.eval()  # as the internal application does
    except AttributeError:  # older releases expose it on the wrapped module
        model.model.eval()
    return model


def model_class_names(model) -> dict[int, str]:
    """Class names the weights themselves declare."""
    names = getattr(model, "names", None) or {}
    return {int(k): str(v) for k, v in names.items()}


def segment(
    model,
    image_bgr: np.ndarray,
    confidence_threshold: float | None = None,
) -> Segmentation:
    """Run instance segmentation and return the instances above the threshold.

    No confidence is passed to the model: it applies its own library default
    (0.25) and the application's threshold (0.5) is applied afterwards, which
    is what the internal application does.
    """
    threshold = (
        config.BOX_CONFIDENCE_THRESHOLD
        if confidence_threshold is None
        else float(confidence_threshold)
    )
    height, width = image_bgr.shape[:2]

    results = model(image_bgr, verbose=False)
    if not results:
        return Segmentation(image_shape=(height, width))

    result = results[0]
    segmentation = Segmentation(
        image_shape=(height, width),
        class_names_from_weights=model_class_names(model),
    )

    if result.masks is None or result.boxes is None or result.boxes.cls is None:
        return segmentation

    masks = result.masks.data.cpu().numpy()
    labels = result.boxes.cls.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    segmentation.detections_before_threshold = int(len(labels))

    if len(masks) != len(labels):
        return segmentation

    for mask, label, score in zip(masks, labels, scores):
        if float(score) < threshold:
            continue
        binary = _resize_mask(mask, height, width) > config.MASK_THRESHOLD
        if not binary.any():
            continue
        segmentation.instances.append(
            Instance(class_id=int(label), confidence=float(score), mask=binary)
        )
    return segmentation


def _resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Return the mask at image resolution.

    Ultralytics already upsamples masks to the input image size. The resize is
    a guard: a mask at the wrong resolution would otherwise be normalised
    against its own shape and produce polygons drawn in the wrong place.
    """
    if mask.shape[:2] == (height, width):
        return mask
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
