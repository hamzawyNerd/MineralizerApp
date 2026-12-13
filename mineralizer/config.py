"""Fixed configuration for the Mineralizer measurement pipeline.

Every value here was taken from the internal application this repository was
extracted from. Two of them are load-bearing and must not be edited casually:

``CLASS_NAMES_BY_ID``
    The class-id order the weights were trained with. Reordering it relabels
    every measurement, and nothing raises an error when it happens.

``BOX_CONFIDENCE_THRESHOLD`` and ``MASK_THRESHOLD``
    What counts as a detection, and which pixels count as mineral. Both change
    the reported numbers, so they are named here instead of being buried in the
    measurement code.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --- Class map -------------------------------------------------------------
# The weights were trained with this exact id order. The ``data.yaml`` that
# produced them uses the abbreviations on the right; the application, and this
# repository, use the full names on the left. Five classes, no more: leucoxene
# is a sample fraction label in the original UI, not a class the model predicts.
CLASS_NAMES_BY_ID: dict[int, str] = {
    0: "garnet",        # data.yaml: g
    1: "green silica",  # data.yaml: gs
    2: "ilmenite",      # data.yaml: il
    3: "rutile",        # data.yaml: r
    4: "zircon",        # data.yaml: z
}
CLASS_IDS: list[int] = sorted(CLASS_NAMES_BY_ID)
CLASS_NAMES: list[str] = [CLASS_NAMES_BY_ID[i] for i in CLASS_IDS]

# Sample fractions offered by the original application. They are recorded with
# a sample and printed in the export. Only the five classes above are predicted.
SAMPLE_FRACTIONS: list[str] = [
    "ilmenite",
    "garnet",
    "rutile",
    "zircon",
    "green silica",
    "leucoxene",
]

# Overlay colours, BGR because OpenCV draws them.
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "ilmenite": (255, 0, 0),
    "garnet": (0, 255, 0),
    "green silica": (0, 0, 255),
    "rutile": (255, 255, 0),
    "zircon": (128, 0, 128),
}
DEFAULT_COLOR_BGR: tuple[int, int, int] = (128, 128, 128)

# --- Measurement thresholds ------------------------------------------------
BOX_CONFIDENCE_THRESHOLD: float = 0.5
MASK_THRESHOLD: float = 0.5
POLYGON_EPSILON_FRACTION: float = 0.005  # polygon simplification, fraction of perimeter

# --- Weights ---------------------------------------------------------------
# Resolution order: an explicit argument, then MINERALIZER_WEIGHTS, then the
# small weights if they are present in models/, then any single *.pt in models/.
WEIGHTS_ENV_VAR = "MINERALIZER_WEIGHTS"
PREFERRED_WEIGHTS = (
    "models/segmenter_1.pt",
    "models/segmenter_2.pt",
    "models/segmenter.pt",
)


def resolve_weights_path(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    """Return the weights file to use, or ``None`` when none can be found.

    Returning ``None`` is deliberate: the demo refuses to run rather than
    inventing measurements from an untrained placeholder.
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_value = os.environ.get(WEIGHTS_ENV_VAR)
    if env_value:
        candidates.append(Path(env_value))
    candidates.extend(REPO_ROOT / name for name in PREFERRED_WEIGHTS)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    models_dir = REPO_ROOT / "models"
    if models_dir.is_dir():
        found = sorted(models_dir.glob("*.pt"))
        if len(found) == 1:
            return found[0]
    return None


def weights_instructions() -> str:
    """Human-readable message for when no weights file is present."""
    return (
        "No segmentation weights found.\n\n"
        f"Put the weights file at {REPO_ROOT / 'models' / 'segmenter_1.pt'} "
        f"(see models/README.md), or point {WEIGHTS_ENV_VAR} at the file."
    )
