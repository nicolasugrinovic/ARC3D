"""Shared helpers for the measurements made from the source photos (astra sun, astra sky, the
asphalt of astra textures).

The photos come with outdoor3D's SAM3 masks (01_image_seg/<bucket>/<scene>/segmentation/<CAMERA>/<prompt>_NN/
<frame>_<prompt>_NN_mask.jpg; 19 prompts in all six cameras at the 40 keyframes), read here and never written. Colours are
linear RGB (from sRGB). A photo's exposure is unknown, so measurements are made relative to the same photo's road.
"""
import json
import pathlib

import numpy as np

from toolkit.runtime import frame_number, outdoor3d_dir

OBJECTS = ('building', 'tree', 'pole', 'traffic_light', 'car', 'truck', 'bus', 'trailer', 'construction_vehicle',
           'pedestrian', 'motorcycle', 'bicycle', 'traffic_cone', 'barrier', 'fence', 'wall', 'house', 'bus_station')
STEP = 4  # pixel grid step for the statistics (a quarter of the photo's resolution in each direction)


def segmentation(run):
    """outdoor3D's segmentation folder for the project's scene, or None."""
    d = outdoor3d_dir(run, '01_image_seg') / 'segmentation'
    return d if d.is_dir() else None


def keyframes(run, every=1):
    """[(camera, frame, time_step)] of the camera specs' frames that have outdoor3D masks (matched by timestamp, or by
    the frame's number in the source sequence where the timestamps are not the dataset's: SS3DM); without outdoor3D
    masks for a camera, every frame, named by that number as astra segment names them."""
    seg = segmentation(run)
    cams = json.loads((pathlib.Path(run) / 'derived' / 'cameras' / 'camera_specs_v001.json').read_text())
    out = []
    for name, c in cams['cameras'].items():
        objects = seg / name / 'objects.json' if seg else None
        steps = {f['timestamp']: f['time_step'] for f in json.loads(objects.read_text())['frames']} if objects and objects.is_file() else {}
        numbered = set(steps.values())
        for i, f in enumerate(c['frames']):
            own = f'{frame_number(f):03d}'
            if i % every == 0 and (f['timestamp_us'] in steps or own in numbered or not steps):
                out.append((name, f, steps.get(f['timestamp_us'], own)))
    return out


def mask(run, camera, step, prompts):
    """Union of the masks of every object whose prompt is in `prompts` in this frame, at STEP (bool array): outdoor3D's
    masks, and the project's own from astra segment (derived/masks/<prompt>/<CAMERA>/<frame>_<k>.jpg)."""
    seg = segmentation(run)
    out = None
    for prompt in prompts:
        for f in sorted((pathlib.Path(run) / 'derived' / 'masks' / prompt / camera).glob(f'{step}_*.jpg')):
            m = np.asarray(_reduced(f, 'L')) > 127
            out = m if out is None else out | m
    for d in sorted((seg / camera).iterdir()) if seg else []:
        prompt = d.name.rsplit('_', 1)[0]
        f = d / f'{step}_{d.name}_mask.jpg'
        if d.is_dir() and prompt in prompts and f.is_file():
            m = np.asarray(_reduced(f, 'L')) > 127
            out = m if out is None else out | m
    return out


def photo(run, frame):
    """The frame's photo as linear RGB float at STEP."""
    return linear(np.asarray(_reduced(pathlib.Path(run) / 'data' / frame['filename'], 'RGB'), float) / 255)


def _reduced(path, mode):
    """A JPEG decoded straight at 1/STEP of its size (DCT scaling), exactly W/STEP x H/STEP."""
    from PIL import Image
    im = Image.open(path)
    size = (im.width // STEP, im.height // STEP)
    im.draft(mode, size)
    im = im.convert(mode)
    return im if im.size == size else im.resize(size, Image.Resampling.BOX)


def linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def luminance(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def rays(frame, shape):
    """World directions (unit) and the camera centre for the STEP grid of a frame."""
    h, w = shape
    v, u = np.mgrid[0:h, 0:w]
    px = np.stack([u * STEP + STEP / 2, v * STEP + STEP / 2, np.ones_like(u, float)], -1)
    K = np.array(frame['K'], float)
    T = np.array(frame['world_from_cv'], float)
    d = (px @ np.linalg.inv(K).T) @ T[:3, :3].T
    return d / np.linalg.norm(d, axis=-1, keepdims=True), T[:3, 3]


def road_split(lum):
    """Lit and shadowed road from a photo's road luminances: the two classes of an Otsu split of log luminance (the
    brightest 3 % left out: markings). Returns (lit median, shadow median, lit share, cut); the cut is in luminance."""
    x = np.log(np.clip(lum, 1e-4, None))
    x = x[x < np.quantile(x, .97)]
    if len(x) < 200:
        return None
    hist, edges = np.histogram(x, 64)
    p = hist / hist.sum()
    centres = (edges[:-1] + edges[1:]) / 2
    w0, mu = np.cumsum(p), np.cumsum(p * centres)
    between = (mu[-1] * w0 - mu) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)
    cut = centres[int(np.argmax(between))]
    lit, shadow = x[x > cut], x[x <= cut]
    if not len(lit) or not len(shadow):
        return None
    return float(np.exp(np.median(lit))), float(np.exp(np.median(shadow))), len(lit) / len(x), float(np.exp(cut))
