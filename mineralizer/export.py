"""Export: the measurement table as CSV, and the polygons as YOLO annotations.

Column names are reproduced from the internal application's Excel export,
including its spelling (``Green_silica (%)``, with a lower-case ``s``, because
``str.capitalize`` lowercases the rest of the name). Keeping them identical
means a CSV from this demo can sit beside a workbook from the internal tool.
"""

from __future__ import annotations

import io
import zipfile
from typing import Mapping

import pandas as pd

from . import config


def percent_column(class_name: str) -> str:
    return f"{class_name.replace(' ', '_').capitalize()} (%)"


def count_column(class_name: str) -> str:
    return f"{class_name.replace(' ', '_').capitalize()} Count"


PERCENT_COLUMNS = [percent_column(name) for name in config.CLASS_NAMES]
COUNT_COLUMNS = [count_column(name) for name in config.CLASS_NAMES]
STANDARD_COLUMNS = (
    ["Date", "Time", "Sample Name", "Analysis ID", "Fraction"]
    + PERCENT_COLUMNS
    + COUNT_COLUMNS
    + ["Processed Image"]
)


def analysis_row(record: Mapping) -> dict:
    """One row for one analysed image."""
    minerals = record.get("minerals", {})
    ratios = minerals.get("ratios", {})
    counts = minerals.get("counts", {})
    row = {
        "Date": record.get("date", ""),
        "Time": record.get("time", ""),
        "Sample Name": record.get("sample_name", ""),
        "Analysis ID": record.get("id", ""),
        "Fraction": record.get("fraction", ""),
    }
    for name in config.CLASS_NAMES:
        row[percent_column(name)] = round(float(ratios.get(name, 0.0)), 2)
        row[count_column(name)] = int(counts.get(name, 0))
    row["Processed Image"] = record.get("filename", "")
    return row


def average_row(records: list[Mapping], sample_name: str, average: Mapping) -> dict:
    """The session-average row, written the way the internal export wrote it."""
    fractions = average.get("fractions", {})
    counts = average.get("counts", {})
    row = {
        "Date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "Time": pd.Timestamp.now().strftime("%H:%M:%S"),
        "Sample Name": f"{sample_name} (SESSION AVG)",
        "Analysis ID": f"AVG_{pd.Timestamp.now().strftime('%Y%m%d%H%M%S')}",
        "Fraction": records[0].get("fraction", "") if records else "",
        "Processed Image": f"{len(records)} images avg.",
    }
    for name in config.CLASS_NAMES:
        row[percent_column(name)] = round(float(fractions.get(name, 0.0)), 2)
        row[count_column(name)] = round(float(counts.get(name, 0.0)), 1)
    return row


def session_rows(records: list[Mapping], sample_name: str, average: Mapping) -> list[dict]:
    rows = [analysis_row(record) for record in records]
    if len(records) > 1:
        rows.append(average_row(records, sample_name, average))
    return rows


def session_csv(records: list[Mapping], sample_name: str, average: Mapping) -> str:
    """The session table as CSV text, columns in the export's order."""
    rows = session_rows(records, sample_name, average)
    frame = pd.DataFrame(rows).reindex(columns=STANDARD_COLUMNS)
    return frame.to_csv(index=False)


def _safe_name(name: str) -> str:
    """Strip anything that would escape the annotations folder."""
    cleaned = str(name).strip().replace("\\", "_").replace("/", "_")
    cleaned = "".join(character for character in cleaned if character not in '*?"<>|:')
    return cleaned or "sample"


def annotations_zip(records: list[Mapping]) -> bytes:
    """YOLO-format polygons plus a ``data.yaml``, zipped in memory.

    One ``.txt`` per analysis: ``class_id x1 y1 x2 y2 ...`` with normalised
    coordinates, six decimals, one line per polygon. This is the same format the
    internal application wrote when exporting annotations for re-training.
    """
    buffer = io.BytesIO()
    seen: dict[str, int] = {}
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for record in records:
            sample = _safe_name(record.get("sample_name") or record.get("id", "sample"))
            # Two analyses of the same sample would otherwise overwrite each
            # other inside the archive, and the first would be lost silently.
            seen[sample] = seen.get(sample, 0) + 1
            if seen[sample] > 1:
                sample = f"{sample}_{seen[sample]}"
            lines = []
            for polygon in record.get("polygons", []):
                class_id = polygon.get("class_id", -1)
                points = polygon.get("points", [])
                if class_id == -1 or not points:
                    continue
                flat = [
                    f"{max(0.0, min(1.0, float(coord))):.6f}"
                    for point in points
                    for coord in point
                ]
                if flat:
                    lines.append(f"{class_id} {' '.join(flat)}")
            archive.writestr(f"annotations/{sample}.txt", "\n".join(lines) + ("\n" if lines else ""))

        yaml_lines = [
            "path: .",
            "train: images",
            "val: images",
            f"nc: {len(config.CLASS_NAMES)}",
            "names:",
        ]
        yaml_lines += [f"  {index}: {name}" for index, name in config.CLASS_NAMES_BY_ID.items()]
        archive.writestr("data.yaml", "\n".join(yaml_lines) + "\n")
    return buffer.getvalue()
