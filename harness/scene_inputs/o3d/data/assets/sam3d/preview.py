"""Reproduce, on the host, the exact image SAM 3D Objects will condition on.

The generator never sees the full frame: its preprocessor crops a *square* box centred
on the mask, 1.2 times the mask's larger side, zero-padding wherever that box leaves the
image, and resizes it to 518. Whatever falls outside is invisible to the shape branch,
and whatever the mask excludes inside it is invisible to the geometry.

Reproducing the crop here rather than reading it back out of the worker is what makes
`--dry_run` useful: it costs no GPU and no 12 GB of weights, yet shows the two things
that decide the reconstruction -- how much of the object is inside the box, and what the
silhouette looks like at 518 px. Mirrors upstream's `compute_mask_bbox` /
`crop_around_mask_with_padding`, including its integer truncation.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

SAM3D_RESOLUTION = 518
SAM3D_BOX_SIZE_FACTOR = 1.2  # ss_preprocessor + slat_preprocessor, checkpoint "hf"


def crop_box(mask, box_size_factor=SAM3D_BOX_SIZE_FACTOR):
    """The square (x0, y0, x1, y1) box SAM 3D crops, in source pixels. May extend past
    the image, where SAM 3D zero-pads.
    """
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        raise ValueError("mask is empty -- nothing to condition on")

    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2
    size = int(max(max_x - min_x, max_y - min_y, 2) * box_size_factor)
    return (
        int(center_x - size // 2),
        int(center_y - size // 2),
        int(center_x + size // 2),
        int(center_y + size // 2),
    )


def crop_with_padding(array, box, fill=0):
    """Crop `array` (H, W[, C]) by `box`, zero-padding outside the image."""
    x0, y0, x1, y1 = box
    height, width = array.shape[:2]
    out = np.full((y1 - y0, x1 - x0) + array.shape[2:], fill, dtype=array.dtype)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, width), min(y1, height)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = array[sy0:sy1, sx0:sx1]
    return out


def conditioning_images(
    image,
    mask,
    box_size_factor=SAM3D_BOX_SIZE_FACTOR,
    resolution=SAM3D_RESOLUTION,
):
    """Return (rgb, alpha) as SAM 3D sees them: the 518x518 crop and its mask. Unlike
    TRELLIS it keeps the two as separate channels rather than premultiplying, so the
    model sees the background *inside* the box -- which is why the crop is worth
    looking at.
    """
    rgb = np.asarray(image.convert("RGB"))
    mask = np.asarray(mask, dtype=bool)
    box = crop_box(mask, box_size_factor)

    crop_rgb = crop_with_padding(rgb, box, fill=0)
    crop_mask = crop_with_padding(mask.astype(np.uint8) * 255, box, fill=0)
    size = (resolution, resolution)
    return (
        Image.fromarray(crop_rgb).resize(size, Image.Resampling.BILINEAR),
        Image.fromarray(crop_mask).resize(size, Image.Resampling.NEAREST),
    )


def coverage(mask, box_size_factor=SAM3D_BOX_SIZE_FACTOR):
    """How much of the conditioning box is real image rather than zero padding. Well
    below 1 means the object runs off the frame and is being completed from a
    black-padded view, the dominant failure mode for street-level facades.
    """
    mask = np.asarray(mask, dtype=bool)
    x0, y0, x1, y1 = crop_box(mask, box_size_factor)
    height, width = mask.shape
    inside_w = max(0, min(x1, width) - max(x0, 0))
    inside_h = max(0, min(y1, height) - max(y0, 0))
    box_area = max((x1 - x0) * (y1 - y0), 1)
    return round(float(inside_w * inside_h) / box_area, 4)
