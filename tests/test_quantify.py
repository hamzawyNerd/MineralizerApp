"""Tests for the measurement maths.

These run without weights, without a GPU and without any of the original data:
every mask here is synthetic and its area is known exactly.
"""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest

from mineralizer import config, export, quantify
from mineralizer.averaging import average_analyses, average_image_pair
from mineralizer.segmenter import Instance


def box_mask(height: int, width: int, top: int, left: int, size: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    mask[top : top + size, left : left + size] = True
    return mask


def make_instance(class_id: int, mask: np.ndarray, confidence: float = 0.9) -> Instance:
    return Instance(class_id=class_id, confidence=confidence, mask=mask)


def test_counts_areas_and_fractions() -> None:
    height, width = 100, 100
    ilmenite = make_instance(2, box_mask(height, width, 10, 10, 20))   # 400 px
    garnet = make_instance(0, box_mask(height, width, 50, 50, 10))     # 100 px
    analysis = quantify.quantify(
        [ilmenite, garnet],
        image_shape=(height, width),
        sample_name="s",
        fraction="ilmenite",
        filename="s.png",
    )

    assert analysis.counts["ilmenite"] == 1
    assert analysis.counts["garnet"] == 1
    assert analysis.counts["rutile"] == 0
    assert analysis.areas["ilmenite"] == pytest.approx(400.0)
    assert analysis.areas["garnet"] == pytest.approx(100.0)
    assert analysis.total_detected_area == pytest.approx(500.0)
    assert analysis.fractions["ilmenite"] == pytest.approx(80.0)
    assert analysis.fractions["garnet"] == pytest.approx(20.0)
    assert sum(analysis.fractions.values()) == pytest.approx(100.0)


def test_fraction_denominator_is_detected_area_not_image_area() -> None:
    """A 400 px grain in a 100x100 image reports 100 %, not 4 %."""
    mask = box_mask(100, 100, 10, 10, 20)
    analysis = quantify.quantify(
        [make_instance(2, mask)],
        image_shape=(100, 100),
        sample_name="s",
        fraction="ilmenite",
        filename="s.png",
    )
    assert analysis.fractions["ilmenite"] == pytest.approx(100.0)


def test_polygons_are_normalised_and_closed_shapes() -> None:
    mask = box_mask(200, 400, 20, 40, 50)
    polygons = quantify.extract_polygons(mask)
    assert len(polygons) == 1
    polygon = polygons[0]
    assert len(polygon) >= 3
    for x, y in polygon:
        assert 0.0 <= x <= 1.0
        assert 0.0 <= y <= 1.0
    xs = [point[0] for point in polygon]
    assert min(xs) == pytest.approx(40 / 400, abs=1e-6)
    assert max(xs) == pytest.approx(89 / 400, abs=1e-6)


def test_instance_without_a_usable_polygon_is_dropped() -> None:
    """A single pixel has no contour of three points, so it is not counted."""
    mask = np.zeros((50, 50), dtype=bool)
    mask[25, 25] = True
    analysis = quantify.quantify(
        [make_instance(2, mask)],
        image_shape=(50, 50),
        sample_name="s",
        fraction="ilmenite",
        filename="s.png",
    )
    assert analysis.instances_detected == 1
    assert analysis.instances_measured == 0
    assert analysis.counts["ilmenite"] == 0
    assert analysis.total_detected_area == 0.0
    assert analysis.fractions["ilmenite"] == 0.0


def test_class_outside_the_map_is_ignored() -> None:
    mask = box_mask(100, 100, 10, 10, 20)
    analysis = quantify.quantify(
        [make_instance(9, mask)],
        image_shape=(100, 100),
        sample_name="s",
        fraction="ilmenite",
        filename="s.png",
    )
    assert sum(analysis.counts.values()) == 0
    assert analysis.total_detected_area == 0.0


def test_session_average_is_area_weighted_not_a_mean_of_percentages() -> None:
    dense = {
        "minerals": {
            "counts": {"ilmenite": 2, "garnet": 0, "rutile": 0, "zircon": 0, "green silica": 0},
            "areas": {"ilmenite": 900.0, "garnet": 100.0, "rutile": 0.0, "zircon": 0.0, "green silica": 0.0},
            "ratios": {"ilmenite": 90.0, "garnet": 10.0},
        }
    }
    sparse = {
        "minerals": {
            "counts": {"ilmenite": 1, "garnet": 1, "rutile": 0, "zircon": 0, "green silica": 0},
            "areas": {"ilmenite": 10.0, "garnet": 90.0, "rutile": 0.0, "zircon": 0.0, "green silica": 0.0},
            "ratios": {"ilmenite": 10.0, "garnet": 90.0},
        }
    }
    average = average_analyses([dense, sparse])

    # Areas are summed: 910 ilmenite, 190 garnet, 1100 total.
    assert average["areas"]["ilmenite"] == pytest.approx(910.0)
    assert average["fractions"]["ilmenite"] == pytest.approx(910 / 1100 * 100)
    # A mean of the two percentages would have given 50 %.
    assert average["fractions"]["ilmenite"] != pytest.approx(50.0)
    # Counts are averaged per analysis.
    assert average["counts"]["ilmenite"] == pytest.approx(1.5)
    assert average["n_analyses"] == 2


def test_image_pair_average_blends_half_and_half() -> None:
    first = np.full((10, 10, 3), 100, dtype=np.uint8)
    second = np.full((10, 10, 3), 200, dtype=np.uint8)
    blended = average_image_pair(first, second)
    assert blended.dtype == np.uint8
    assert np.all(blended == 150)


def test_image_pair_average_resizes_a_mismatched_second_capture() -> None:
    first = np.full((10, 10, 3), 100, dtype=np.uint8)
    second = np.full((20, 20, 3), 100, dtype=np.uint8)
    blended = average_image_pair(first, second)
    assert blended.shape == first.shape


def test_csv_columns_match_the_internal_export() -> None:
    record = {
        "id": "abc",
        "sample_name": "s",
        "date": "2026-01-01",
        "time": "10:00:00",
        "fraction": "ilmenite",
        "filename": "s.png",
        "minerals": {
            "counts": {name: 1 for name in config.CLASS_NAMES},
            "areas": {name: 10.0 for name in config.CLASS_NAMES},
            "ratios": {name: 20.0 for name in config.CLASS_NAMES},
        },
    }
    csv_text = export.session_csv([record], "s", average_analyses([record]))
    header = csv_text.splitlines()[0].split(",")
    assert header == export.STANDARD_COLUMNS
    assert "Green_silica (%)" in header
    assert "Green_silica Count" in header
    assert len(csv_text.strip().splitlines()) == 2  # header plus one analysis


def test_csv_adds_an_average_row_only_for_several_analyses() -> None:
    def record(analysis_id: str) -> dict:
        return {
            "id": analysis_id,
            "sample_name": "s",
            "date": "2026-01-01",
            "time": "10:00:00",
            "fraction": "ilmenite",
            "filename": "s.png",
            "minerals": {
                "counts": {name: 1 for name in config.CLASS_NAMES},
                "areas": {name: 10.0 for name in config.CLASS_NAMES},
                "ratios": {name: 20.0 for name in config.CLASS_NAMES},
            },
        }

    two = [record("a"), record("b")]
    rows = export.session_rows(two, "s", average_analyses(two))
    assert len(rows) == 3
    assert rows[-1]["Sample Name"] == "s (SESSION AVG)"
    assert rows[-1]["Processed Image"] == "2 images avg."


def test_annotations_zip_writes_yolo_lines_and_a_data_yaml() -> None:
    mask = box_mask(100, 100, 10, 10, 20)
    analysis = quantify.quantify(
        [make_instance(2, mask)],
        image_shape=(100, 100),
        sample_name="sample_a",
        fraction="ilmenite",
        filename="sample_a.png",
    )
    archive_bytes = export.annotations_zip([analysis.to_record()])
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        names = set(archive.namelist())
        assert "annotations/sample_a.txt" in names
        assert "data.yaml" in names
        line = archive.read("annotations/sample_a.txt").decode().strip()
        parts = line.split()
        assert parts[0] == "2"
        coordinates = [float(value) for value in parts[1:]]
        assert len(coordinates) % 2 == 0
        assert all(0.0 <= value <= 1.0 for value in coordinates)
        yaml_text = archive.read("data.yaml").decode()
        assert "nc: 5" in yaml_text
        assert "0: garnet" in yaml_text
        assert "4: zircon" in yaml_text


def test_annotation_zip_keeps_both_analyses_of_one_sample() -> None:
    """Two fields of one sample share a name; neither may overwrite the other."""
    mask = box_mask(100, 100, 10, 10, 20)
    records = []
    for _ in range(2):
        analysis = quantify.quantify(
            [make_instance(2, mask)],
            image_shape=(100, 100),
            sample_name="sample_a",
            fraction="ilmenite",
            filename="sample_a.png",
        )
        records.append(analysis.to_record())
    with zipfile.ZipFile(io.BytesIO(export.annotations_zip(records))) as archive:
        annotation_names = [n for n in archive.namelist() if n.startswith("annotations/")]
    assert len(annotation_names) == 2
    assert len(set(annotation_names)) == 2
