"""Averaging: two captures of one field, and several analyses of one sample.

Two different operations share the word "average" in the original application,
and they are not the same arithmetic:

``average_image_pair``
    Two captures of the same field (the lab records an UP and a DOWN frame)
    are blended pixel by pixel before analysis. This reduces the illumination
    gradient across the field; it does not increase resolution.

``average_analyses``
    Counts are averaged per analysis. Fractions are **not** the mean of the
    per-image percentages: class areas are summed across analyses and the
    percentage is recomputed from those totals. That weights a dense field more
    than a sparse one, which is what the internal application does.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import cv2
import numpy as np

from . import config


def average_image_pair(image_a: np.ndarray, image_b: np.ndarray) -> np.ndarray:
    """Blend two BGR captures of the same field, 50/50."""
    if image_a.shape != image_b.shape:
        image_b = cv2.resize(
            image_b, (image_a.shape[1], image_a.shape[0]), interpolation=cv2.INTER_AREA
        )
    blended = cv2.addWeighted(
        image_a.astype(np.float32), 0.5, image_b.astype(np.float32), 0.5, 0.0
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def average_analyses(analyses: Iterable[Mapping]) -> dict:
    """Combine several analysis records into one session row.

    Accepts records in the shape :meth:`mineralizer.quantify.Analysis.to_record`
    returns, so a session can be rebuilt from the exported CSV inputs.
    """
    analyses = list(analyses)
    names = config.CLASS_NAMES
    if not analyses:
        return {
            "counts": {name: 0.0 for name in names},
            "areas": {name: 0.0 for name in names},
            "fractions": {name: 0.0 for name in names},
            "n_analyses": 0,
        }

    total_counts = {name: 0.0 for name in names}
    total_areas = {name: 0.0 for name in names}
    for analysis in analyses:
        minerals = analysis.get("minerals", {})
        counts = minerals.get("counts", {})
        areas = minerals.get("areas", {})
        for name in names:
            total_counts[name] += float(counts.get(name, 0))
            total_areas[name] += float(areas.get(name, 0.0))

    n = len(analyses)
    overall_total = float(sum(total_areas.values()))
    return {
        "counts": {name: total_counts[name] / n for name in names},
        "areas": total_areas,
        "fractions": {
            name: (total_areas[name] / overall_total * 100.0 if overall_total > 0 else 0.0)
            for name in names
        },
        "n_analyses": n,
    }
