"""Where a sequence run writes, and what each file is.

The layout is keyed by (camera, object) rather than by frame, because the question this
pipeline answers is "what does *this* object look like over the sequence" -- a per-frame
layout would scatter one object's twenty appearances across twenty directories.

    <the scene's segmentation stage>/
        run_info.json                 sequence, prompts, model, timings, object index
        <CAMERA>/
            objects.json              this camera's objects and the frames each was in
            <object>/                 e.g. car_03 ("<prompt slug>_<object id>")
                <ttt>_<object>.jpg        cutout: the object alone, cropped to its box
                <ttt>_<object>_mask.jpg   binary mask, full frame size
                object_info.json          per-frame score, box, area
            inspect/<ttt>_objects.jpg every object of the frame, tinted and named

`<ttt>` is the keyframe index within the scene, zero-padded, so one object's files sort
into capture order.

Both image kinds are JPEG by request. That is lossless enough for the cutout and *not*
for the mask -- ringing turns a binary mask into near-0/255 noise around the silhouette
-- so `load_mask` thresholds at 128 and anything reading these masks should do the same.
`--mask_format png` avoids the issue when the masks are to be consumed rather than
looked at.
"""
from __future__ import annotations

import colorsys
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from o3d.utils import paths as scene_paths
from o3d.data.objects import cutout as cutout_utils

REPO_ROOT = scene_paths.REPO_ROOT

_FONT = cv2.FONT_HERSHEY_SIMPLEX


# --- naming ---
def slugify(text):
    """A filesystem-safe token: 'construction vehicle' -> 'construction_vehicle'."""
    slug = "".join(c if c.isalnum() else "_" for c in str(text).strip().lower())
    return "_".join(part for part in slug.split("_") if part) or "object"


def object_name(prompt, object_id):
    """The per-object folder name, and the stem every file of that object shares. The
    prompt is part of it because object ids are only unique within one prompt's run.
    """
    return f"{slugify(prompt)}_{int(object_id):02d}"


def time_step(frame_idx):
    """The `<ttt>` filename prefix -- the keyframe index within the scene."""
    return f"{int(frame_idx):03d}"


# --- directories ---
def experiment_dir(scene, name=scene_paths.DEFAULT_RUN, create=True):
    """The `segmentation/` stage of a scene's output directory. A run is identified by
    the scene it segmented rather than a free-text name, the phrase list and tracker
    settings being in `run_info.json`; `name` still moves the whole run elsewhere.
    """
    return scene_paths.stage_dir(scene, scene_paths.SEGMENTATION, name, create=create)


def camera_dir(exp_dir, channel, create=True):
    path = Path(exp_dir) / channel
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def object_dir(exp_dir, channel, name, create=True):
    path = camera_dir(exp_dir, channel, create=create) / name
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


# --- the two images per (object, frame) ---
def save_mask(mask, path, quality=95):
    """The mask at full frame size: 255 inside the object, 0 outside."""
    image = Image.fromarray((np.asarray(mask, dtype=bool).astype(np.uint8) * 255), mode="L")
    _save(image, path, quality=quality)
    return path


def load_mask(path):
    """Read a saved mask back as bool, tolerating JPEG's edge ringing."""
    return np.asarray(Image.open(path).convert("L")) >= 128


def save_cutout(image, mask, path, crop_margin=0.05, background=(0, 0, 0), quality=95):
    """The object alone, cropped to its (padded) box, everything else `background`.
    Visualization only -- the mask is the artifact, still carrying the object's
    position.
    """
    rgba, crop_box = cutout_utils.build_cutout(image, mask, crop_margin=crop_margin)
    array = np.asarray(rgba.convert("RGBA"))
    alpha = array[:, :, 3:4].astype(np.float32) / 255.0
    plate = np.asarray(background, dtype=np.float32).reshape(1, 1, 3)
    composite = array[:, :, :3].astype(np.float32) * alpha + plate * (1.0 - alpha)
    _save(Image.fromarray(composite.astype(np.uint8)), path, quality=quality)
    return crop_box


def _save(image, path, quality=95):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        image.convert("RGB" if image.mode not in ("L", "RGB") else image.mode).save(
            path, quality=quality, subsampling=0
        )
    else:
        image.save(path)


# --- overlays ---
def object_color(name):
    """A colour that depends only on the object's name. Deliberately not rank-based: an
    object must keep its colour across the sequence, and its rank in a frame's
    detection list does not survive from frame to frame.
    """
    digest = hashlib.md5(name.encode()).digest()
    hue = digest[0] / 255.0
    value = 0.75 + (digest[1] / 255.0) * 0.25
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(hue, 0.85, value))


def draw_objects(image, entries, alpha=0.45):
    """Every object of one frame over the image, tinted and labelled by name. `entries`
    is (name, mask, score) triples.
    """
    canvas = np.asarray(image.convert("RGB")).astype(np.float32).copy()
    for name, mask, _ in entries:
        tint = np.array(object_color(name), dtype=np.float32)
        canvas[mask] = canvas[mask] * (1 - alpha) + tint * alpha

    canvas = canvas.astype(np.uint8)
    for name, mask, score in entries:
        color = object_color(name)
        x0, y0, x1, y1 = mask_box(mask)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        label = name if score is None else f"{name} {score:.2f}"
        _label(canvas, label, (x0, y0), color)
    return Image.fromarray(canvas)


def _label(canvas, text, origin, color):
    x, y = origin
    (width, height), _ = cv2.getTextSize(text, _FONT, 0.5, 1)
    y = max(int(y), height + 6)
    x = min(int(x), canvas.shape[1] - width - 6)
    x = max(x, 0)
    cv2.rectangle(canvas, (x, y - height - 6), (x + width + 6, y), (20, 20, 20), -1)
    cv2.putText(canvas, text, (x + 3, y - 4), _FONT, 0.5, color, 1, cv2.LINE_AA)


# --- geometry / reports ---
def mask_box(mask):
    """(x0, y0, x1, y1) of a boolean mask, inclusive of the last pixel."""
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return 0, 0, 0, 0
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)
    return path
