"""Turning masks into counts, areas and area fractions.

The definitions here are the ones the internal application used, and they are
repeated in the README because the numbers mean exactly what these functions
compute and nothing more.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

import cv2
import numpy as np

from . import config
from .segmenter import Instance


@dataclass
class Analysis:
    """One analysed image."""

    analysis_id: str
    sample_name: str
    fraction: str
    filename: str
    timestamp: datetime
    counts: dict[str, int] = field(default_factory=dict)
    areas: dict[str, float] = field(default_factory=dict)       # pixels
    fractions: dict[str, float] = field(default_factory=dict)   # percent of detected mineral area
    polygons: list[dict] = field(default_factory=list)
    instances_detected: int = 0   # above the confidence threshold
    instances_measured: int = 0   # of those, the ones that produced a polygon

    @property
    def total_detected_area(self) -> float:
        return float(sum(self.areas.values()))

    def to_record(self) -> dict:
        """The record shape the original session and export used."""
        return {
            "id": self.analysis_id,
            "sample_name": self.sample_name,
            "timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "date": self.timestamp.strftime("%Y-%m-%d"),
            "time": self.timestamp.strftime("%H:%M:%S"),
            "fraction": self.fraction,
            "filename": self.filename,
            "minerals": {
                "counts": dict(self.counts),
                "areas": dict(self.areas),
                "ratios": dict(self.fractions),
            },
            "polygons": list(self.polygons),
        }


def extract_polygons(
    mask: np.ndarray,
    epsilon_fraction: float | None = None,
    mask_threshold: float | None = None,
) -> list[list[tuple[float, float]]]:
    """Contour the mask and return polygons with coordinates in [0, 1].

    Identical to the internal application: external contours only, simplified
    with ``approxPolyDP`` at ``epsilon_fraction`` of the perimeter, and any
    contour that collapses below three points is discarded.
    """
    epsilon_fraction = (
        config.POLYGON_EPSILON_FRACTION if epsilon_fraction is None else epsilon_fraction
    )
    mask_threshold = config.MASK_THRESHOLD if mask_threshold is None else mask_threshold
    binary = (mask > mask_threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape[:2]
    if width == 0 or height == 0:
        return []

    polygons: list[list[tuple[float, float]]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        epsilon = epsilon_fraction * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) < 3:
            continue
        polygons.append(
            [
                (
                    max(0.0, min(1.0, float(point[0][0]) / width)),
                    max(0.0, min(1.0, float(point[0][1]) / height)),
                )
                for point in approx
            ]
        )
    return polygons


def quantify(
    instances: Iterable[Instance],
    image_shape: tuple[int, int],
    sample_name: str,
    fraction: str,
    filename: str,
    analysis_id: str | None = None,
    timestamp: datetime | None = None,
    mask_threshold: float | None = None,
) -> Analysis:
    """Measure the instances of one image.

    * count: one per instance that produced at least one polygon.
    * area: pixels where the instance mask exceeds 0.5, summed per class.
    * fraction: class area / total detected mineral area * 100.

    An instance whose mask produces no polygon of three points or more is
    dropped from both the count and the area, as in the internal application.
    """
    analysis = Analysis(
        analysis_id=analysis_id or str(uuid.uuid4()),
        sample_name=sample_name,
        fraction=fraction,
        filename=filename,
        timestamp=timestamp or datetime.now(),
        counts={name: 0 for name in config.CLASS_NAMES},
        areas={name: 0.0 for name in config.CLASS_NAMES},
        fractions={name: 0.0 for name in config.CLASS_NAMES},
    )

    height, width = image_shape
    for index, instance in enumerate(instances):
        analysis.instances_detected += 1
        class_name = config.CLASS_NAMES_BY_ID.get(instance.class_id)
        if class_name is None:
            continue
        polygons = extract_polygons(instance.mask, mask_threshold=mask_threshold)
        if not polygons:
            continue

        area = float(np.count_nonzero(instance.mask))
        analysis.counts[class_name] += 1
        analysis.areas[class_name] += area
        analysis.instances_measured += 1

        for polygon_index, polygon in enumerate(polygons):
            analysis.polygons.append(
                {
                    "id": f"poly_{analysis.analysis_id}_{index}_{polygon_index}",
                    "class_id": instance.class_id,
                    "class_name": class_name,
                    "confidence": instance.confidence,
                    "points": polygon,
                    "area": area,
                    "draw_points": [
                        (int(x * width), int(y * height)) for x, y in polygon
                    ],
                }
            )

    total = analysis.total_detected_area
    if total > 0:
        analysis.fractions = {
            name: analysis.areas[name] / total * 100.0 for name in config.CLASS_NAMES
        }
    return analysis
