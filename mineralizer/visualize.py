"""Drawing the segmented overlay."""

from __future__ import annotations

import cv2
import numpy as np

from . import config

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
FONT_THICKNESS = 1


def draw_overlay(image_bgr: np.ndarray, polygons: list[dict]) -> np.ndarray:
    """Draw every polygon with its class name and confidence.

    Same treatment as the internal application: class-coloured outline and a
    translucent white label box with dark text.
    """
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]

    for polygon in polygons:
        points = polygon.get("draw_points")
        if not points or len(points) < 3:
            continue
        name = polygon.get("class_name", "unknown")
        colour = config.CLASS_COLORS_BGR.get(name, config.DEFAULT_COLOR_BGR)
        array = np.array(points, dtype=np.int32)
        cv2.polylines(canvas, [array], True, colour, 2)

        moments = cv2.moments(array)
        if moments["m00"] != 0:
            centre_x = int(moments["m10"] / moments["m00"])
            centre_y = int(moments["m01"] / moments["m00"])
        else:
            centre_x = int(np.mean([p[0] for p in points]))
            centre_y = int(np.mean([p[1] for p in points]))

        text = f"{name.capitalize()} ({polygon.get('confidence', 0):.1%})"
        (text_width, text_height), _ = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
        text_x = centre_x - text_width // 2
        text_y = centre_y + text_height // 2

        box_x1, box_y1 = max(0, text_x - 2), max(0, text_y - text_height - 2)
        box_x2, box_y2 = min(width, text_x + text_width + 2), min(height, text_y + 2)
        if box_x1 < box_x2 and box_y1 < box_y2:
            patch = canvas[box_y1:box_y2, box_x1:box_x2]
            white = np.ones(patch.shape, dtype=np.uint8) * 255
            canvas[box_y1:box_y2, box_x1:box_x2] = cv2.addWeighted(patch, 0.4, white, 0.6, 1.0)
            cv2.putText(
                canvas, text, (text_x, text_y), FONT, FONT_SCALE, (0, 0, 0), FONT_THICKNESS, cv2.LINE_AA
            )
    return canvas
