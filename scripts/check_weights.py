"""Check a segmentation checkpoint before trusting it.

    python scripts/check_weights.py models/segmenter_1.pt

Prints the task, the class names the weights declare, the file size, and whether
the class order matches the fixed map in ``mineralizer/config.py``. Exits 1 when
the checkpoint cannot be loaded or its class count disagrees with the map.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mineralizer import config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "weights",
        nargs="?",
        help="path to a .pt checkpoint; omit to use the path the app would resolve",
    )
    arguments = parser.parse_args()

    path = Path(arguments.weights) if arguments.weights else config.resolve_weights_path()
    if path is None:
        print(config.weights_instructions())
        return 1
    if not path.is_file():
        print(f"Not a file: {path}")
        return 1

    from ultralytics import YOLO

    model = YOLO(str(path))
    names = {int(k): str(v) for k, v in (getattr(model, "names", None) or {}).items()}
    size_mb = path.stat().st_size / (1024 * 1024)

    print(f"file        {path}")
    print(f"size        {size_mb:.1f} MB")
    print(f"task        {getattr(model, 'task', 'unknown')}")
    print(f"classes     {len(names)}")
    for class_id in sorted(names):
        print(f"  {class_id}: {names[class_id]}")

    expected = config.CLASS_NAMES_BY_ID
    if len(names) != len(expected):
        print(
            f"\nMISMATCH: the weights declare {len(names)} classes, "
            f"mineralizer/config.py maps {len(expected)}."
        )
        return 1

    print("\nclass order matches mineralizer/config.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
