"""Front cut-outs and far bridges for far context's blocks (feature far_context). Used by
toolkit/far_context.py; nothing here is a command.

Front colour, no photo pixels: a front takes its block's `color`, chosen from the photo's pixels (their median, an
albedo with the feature measured_colors; toolkit/far_context.py); the photo itself is never put on a surface (the
guide: source images are evidence only). Cut-out:
where the photo the block was found in sees sky inside its front's outline (SAM3, full resolution), so a truss or a
roofline's gaps, the front is transparent: a mask PNG (greyscale: white solid, black clear; at most CUTOUT_MAX_PX on its
longer side) next to the JSON, UVs per outline vertex, only for fronts at least CUTOUT_MIN_SHARE clear.

Far bridges: a far part inside SAM3's `bridge` mask is a deck, not a block down to the ground: its front from the mask's
top to its bottom edge at the part's range, DECK_DEPTH_M deep (assumed); piers under it where the photo below the deck
is markedly darker than the water beside them (PIER_DARK of its median), down as far as that dark run goes; what stands
on the deck (a truss: far pixels right above it) is a front of its own, TRUSS_DEPTH_M deep, standing on the deck, its
sky cut out.
"""
import pathlib

import numpy as np

from toolkit import photo_stats as ps

CUTOUT_MAX_PX, CUTOUT_MIN_SHARE = 1024, 0.02
DECK_DEPTH_M, TRUSS_DEPTH_M = 12.0, 0.3
PIER_DARK, PIER_MIN_COLS = 0.6, 2


def full_mask(run, camera, step, prompts, shape):
    """Union at full resolution (bool, shape) of the masks of `prompts` in this frame (astra segment's, outdoor3D's)."""
    from PIL import Image
    out = np.zeros(shape, bool)
    files = []
    for prompt in prompts:
        files += sorted((pathlib.Path(run) / 'derived' / 'masks' / prompt / camera).glob(f'{step}_*.jpg'))
    seg = ps.segmentation(run)
    for d in sorted((seg / camera).iterdir()) if seg and (seg / camera).is_dir() else []:
        if d.is_dir() and d.name.rsplit('_', 1)[0] in prompts and (d / f'{step}_{d.name}_mask.jpg').is_file():
            files.append(d / f'{step}_{d.name}_mask.jpg')
    for f in files:
        m = Image.open(f).convert('L')
        if m.size != (shape[1], shape[0]):
            m = m.resize((shape[1], shape[0]))
        out |= np.asarray(m) > 127
    return out


def instance_masks(run, camera, step, prompt):
    """[(name, mask at photo_stats' STEP)] of one prompt's instances: astra segment's and outdoor3D's."""
    out = [(f'{prompt}/{f.stem}', np.asarray(ps._reduced(f, 'L')) > 127)
           for f in sorted((pathlib.Path(run) / 'derived' / 'masks' / prompt / camera).glob(f'{step}_*.jpg'))]
    seg = ps.segmentation(run)
    for d in sorted((seg / camera).iterdir()) if seg and (seg / camera).is_dir() else []:
        f = d / f'{step}_{d.name}_mask.jpg'
        if d.is_dir() and d.name.rsplit('_', 1)[0] == prompt and f.is_file():
            out.append((d.name, np.asarray(ps._reduced(f, 'L')) > 127))
    return out


def front_cutout(run, f, block, sky, out_png):
    """The block's front cut where photo f sees sky inside its outline: (cut-out fields for the block) or None (no
    cut-out: solid). `sky`: f's full-resolution sky mask. Reads no photo pixels."""
    from PIL import Image, ImageDraw
    q = np.array(block['outline_world'], float) @ f['R'].T + f['T']
    if (q[:, 2] < 0.5).any():
        return None
    uv = (q @ f['Kmat'].T)[:, :2] / (q @ f['Kmat'].T)[:, 2:3]
    H, W = f['height'], f['width']
    x0, y0 = int(np.floor(max(uv[:, 0].min(), 0))), int(np.floor(max(uv[:, 1].min(), 0)))
    x1, y1 = int(np.ceil(min(uv[:, 0].max(), W))), int(np.ceil(min(uv[:, 1].max(), H)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    poly = Image.new('1', (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(poly).polygon([(u - x0, v - y0) for u, v in uv], fill=1)
    inside = np.asarray(poly, bool)
    clear = inside & sky[y0:y1, x0:x1]
    share = float(clear.sum() / max(inside.sum(), 1))
    if share < CUTOUT_MIN_SHARE:
        return None
    img = Image.fromarray(((inside & ~clear) * 255).astype(np.uint8), 'L')
    scale = min(1.0, CUTOUT_MAX_PX / max(img.size))
    if scale < 1:
        img = img.resize((max(1, round(img.size[0] * scale)), max(1, round(img.size[1] * scale))), Image.NEAREST)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return {'cutout': str(out_png.relative_to(run)),
            'uv': [[round(float((u - x0) / (x1 - x0)), 5), round(float(1 - (v - y0) / (y1 - y0)), 5)] for u, v in uv],
            'cutout_clear_share': round(share, 3)}


def piers(run, f, cols, bottom, top, grid_px):
    """Pier column runs under a deck seen in photo f: [(first column, last column, dark rows below the deck)] where the
    photo under the deck is darker than PIER_DARK of the median there (PIER_MIN_COLS or more columns wide)."""
    from PIL import Image
    lum = ps.luminance(ps.linear(np.asarray(Image.open(pathlib.Path(run) / 'data' / f['filename']).convert('RGB'), float) / 255))
    thick = max(1, int(np.median(bottom - top + 1)))
    depth = []
    for c, b in zip(cols, bottom):
        r0 = (b + 1) * grid_px
        band = lum[r0:r0 + 2 * thick * grid_px, c * grid_px:(c + 1) * grid_px]
        depth.append(band.mean(1) if band.size else np.zeros(0))
    ref = np.median(np.concatenate([d[:grid_px] for d in depth if len(d)])) if any(len(d) for d in depth) else 0
    dark = []
    for d in depth:
        run_px = 0
        while run_px < len(d) and d[run_px] < PIER_DARK * ref:
            run_px += 1
        dark.append(run_px)
    dark = np.array(dark)
    out, k = [], 0
    while k < len(cols):
        if dark[k] >= grid_px:
            j = k
            while j + 1 < len(cols) and dark[j + 1] >= grid_px and cols[j + 1] == cols[j] + 1:
                j += 1
            if j - k + 1 >= PIER_MIN_COLS:
                out.append((int(cols[k]), int(cols[j]), int(np.median(dark[k:j + 1]))))
            k = j + 1
        else:
            k += 1
    return out
