"""End-to-end test of one analysis, with a stand-in model.

The stand-in returns masks at known positions, so the numbers are predictable
without a checkpoint. This is the same path the Streamlit app runs when someone
presses Analyse.
"""

from __future__ import annotations

import numpy as np
import pytest

from mineralizer import config, export
from mineralizer.averaging import average_analyses
from mineralizer.pipeline import analyse


class _Tensor:
    def __init__(self, array):
        self.array = array

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class _Masks:
    def __init__(self, data):
        self.data = _Tensor(data)


class _Boxes:
    def __init__(self, classes, confidences):
        self.cls = _Tensor(classes)
        self.conf = _Tensor(confidences)


class _Result:
    def __init__(self, masks, classes, confidences):
        self.masks = _Masks(masks)
        self.boxes = _Boxes(classes, confidences)


class StandInModel:
    """Two ilmenite grains and one garnet grain, at fixed positions."""

    def __init__(self, shape=(120, 160)):
        self.shape = shape
        self.names = {0: "g", 1: "gs", 2: "il", 3: "r", 4: "z"}

    def __call__(self, image, verbose=False):
        height, width = image.shape[:2]
        masks = np.zeros((3, height, width), dtype=np.float32)
        masks[0, 10:40, 10:40] = 1.0     # 900 px, ilmenite
        masks[1, 50:80, 50:80] = 1.0     # 900 px, ilmenite
        masks[2, 10:30, 90:110] = 1.0    # 400 px, garnet
        classes = np.array([2, 2, 0])
        confidences = np.array([0.9, 0.8, 0.7])
        return [_Result(masks, classes, confidences)]


def blank_image(height: int = 120, width: int = 160) -> np.ndarray:
    return np.full((height, width, 3), 40, dtype=np.uint8)


def test_analyse_returns_a_measurement_and_an_overlay() -> None:
    entry = analyse(
        StandInModel(),
        blank_image(),
        sample_name="sample_a",
        fraction="ilmenite",
        filename="sample_a.png",
    )
    record = entry["record"]
    assert record["minerals"]["counts"]["ilmenite"] == 2
    assert record["minerals"]["counts"]["garnet"] == 1
    assert record["minerals"]["areas"]["ilmenite"] == pytest.approx(1800.0)
    assert record["minerals"]["areas"]["garnet"] == pytest.approx(400.0)
    assert record["minerals"]["ratios"]["ilmenite"] == pytest.approx(1800 / 2200 * 100)
    assert entry["detected"] == 3
    assert entry["measured"] == 3
    assert entry["total_area"] == pytest.approx(2200.0)
    assert entry["averaged_pair"] is False
    # A PNG always starts with the same eight bytes.
    assert entry["overlay"][:8] == b"\x89PNG\r\n\x1a\n"


def test_analyse_drops_detections_below_the_threshold() -> None:
    entry = analyse(
        StandInModel(),
        blank_image(),
        sample_name="s",
        fraction="ilmenite",
        filename="s.png",
        confidence_threshold=0.75,
    )
    assert entry["detected"] == 2  # the 0.7 garnet is gone
    assert entry["record"]["minerals"]["counts"]["garnet"] == 0
    assert entry["record"]["minerals"]["ratios"]["ilmenite"] == pytest.approx(100.0)


def test_analyse_with_a_second_capture_reports_a_pair() -> None:
    entry = analyse(
        StandInModel(),
        blank_image(),
        second_bgr=np.full((120, 160, 3), 80, dtype=np.uint8),
        sample_name="s",
        fraction="ilmenite",
        filename="s.png",
    )
    assert entry["averaged_pair"] is True
    assert entry["record"]["minerals"]["counts"]["ilmenite"] == 2


def test_analyse_output_feeds_the_csv_and_the_average() -> None:
    model = StandInModel()
    first = analyse(model, blank_image(), sample_name="s", fraction="ilmenite", filename="s.png")
    second = analyse(model, blank_image(), sample_name="s", fraction="ilmenite", filename="s.png")
    records = [first["record"], second["record"]]
    average = average_analyses(records)
    rows = export.session_rows(records, "s", average)
    assert len(rows) == 3
    assert rows[-1]["Ilmenite (%)"] == pytest.approx(1800 / 2200 * 100, abs=0.01)
    assert rows[-1]["Ilmenite Count"] == pytest.approx(2.0)
    assert set(rows[0].keys()) == set(export.STANDARD_COLUMNS)
    assert config.CLASS_NAMES_BY_ID[2] == "ilmenite"
