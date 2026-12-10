"""Turn (image, mask) into the object-centric RGBA image the generator expects.

`build_cutout` composes the mask into the alpha channel at source resolution and crops
to the mask's bounding box, grown by a margin. The margin is a knob rather than a
constant because a building photographed from the street is cut off at the frame edge,
and how much empty space surrounds the silhouette changes what scale the generator
believes the object has.

Everything here is exact and cheap, so `--dry_run` can show the conditioning image
without loading any weights.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def build_cutout(image, mask, feather=0, crop_margin=0.05):
    """Compose the masked object as a full-resolution RGBA image. `feather` is a
    gaussian blur radius on the alpha edge, softening the silhouette so DINOv2 does
    not see a staircase; 0 keeps it binary. Returns (rgba, crop_box) into the source
    image.
    """
    rgb = np.asarray(image.convert("RGB"))
    alpha = (np.asarray(mask, dtype=bool).astype(np.float32) * 255.0)
    if feather > 0:
        radius = int(feather)
        ksize = 2 * radius + 1
        alpha = cv2.GaussianBlur(alpha, (ksize, ksize), sigmaX=radius / 2.0)

    rgba = np.dstack([rgb, alpha.astype(np.uint8)])
    crop_box = _padded_bbox(mask, rgba.shape[:2], crop_margin)
    x0, y0, x1, y1 = crop_box
    return Image.fromarray(rgba[y0:y1, x0:x1]), crop_box


def _padded_bbox(mask, shape, margin_frac):
    """Bounding box of the mask, grown by `margin_frac` and clipped to the image."""
    height, width = shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, 0, width, height
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad_x = int(round((x1 - x0) * margin_frac))
    pad_y = int(round((y1 - y0) * margin_frac))
    return (
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(width, x1 + pad_x),
        min(height, y1 + pad_y),
    )


def checkerboard_preview(rgba, tile=16):
    """Composite the cutout over a checkerboard so alpha is visible in a PNG."""
    rgba = rgba.convert("RGBA")
    array = np.asarray(rgba).astype(np.float32) / 255.0
    height, width = array.shape[:2]
    ys, xs = np.mgrid[0:height, 0:width]
    board = np.where(((ys // tile) + (xs // tile)) % 2 == 0, 0.85, 0.65)[..., None]
    alpha = array[:, :, 3:4]
    composite = array[:, :, :3] * alpha + board * (1 - alpha)
    return Image.fromarray((composite * 255).astype(np.uint8))
