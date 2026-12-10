"""Inspection images for one segmentation run.

The point of these is to make the run auditable without opening a mesh viewer:
what the chosen instance looks like once it has been cut out, and where the crop
that was handed to the generator sits in the source frame. Drawing is OpenCV/PIL
only, so nothing here needs a display or a GPU.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def draw_selected_mask(image, mask, crop_box=None):
    """The chosen instance alone: green fill, white outline, optional crop box."""
    canvas = np.asarray(image.convert("RGB")).astype(np.float32).copy()
    tint = np.array([60, 220, 120], dtype=np.float32)
    canvas[mask] = canvas[mask] * 0.5 + tint * 0.5
    canvas = canvas.astype(np.uint8)

    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(canvas, contours, -1, (255, 255, 255), 2)
    if crop_box is not None:
        x0, y0, x1, y1 = [int(v) for v in crop_box]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 200, 0), 2)
    return Image.fromarray(canvas)
