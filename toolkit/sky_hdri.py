"""sky_hdri: the sky the cameras saw over the whole drive, as one HDRI for the render's background (feature sky_hdri).

    python -m toolkit.sky_hdri --run RUN_DIR --out derived/light/sky_hdri_v001.json [--width 2048]

Every keyframe photo with a SAM3 sky mask (`astra segment --prompts sky`, or the masks `astra skyline` makes) gives its
sky pixels: in the mask, outside every outdoor3D object mask, at a quarter of the photo's resolution, linear RGB divided
by the same photo's lit road (so the photo's exposure and white balance cancel, as `astra sky` measures). Each pixel's
direction (the camera's calibration and pose, in the local frame, Z up) falls in one cell of an equirectangular panorama
laid out as Blender's environment texture reads it (u = 1/2 - atan2(y, x) / 2 pi, v = elevation / pi + 1/2, the top row
the zenith; checked against Cycles' renders); a cell takes the median over every photo and frame that saw it: one sky for
the whole drive. Strict: each sky mask is shrunk by ERODE_PX at its edges first (a building's edge, a
glass facade taken for sky), and a block of BLOCK x BLOCK cells is kept only where MIN_BLOCK_PHOTOS photos or more saw it
and their samples agree (median absolute deviation of log2 luminance at most MAX_SPREAD stops; a glass facade reflecting
clouds among the sky does not). A direction no photo gave agreeing sky (a building in front of it from the whole drive,
the zenith above every camera) takes a repeated pattern from a large area of sky: the largest
rectangle of kept sky, each row of it over its mean luminance, tiled back and forth so no seam shows, at the brightness
of the kept sky around it (LEVEL_SIGMA cells, the cells within EDGE_CELLS of a gap left out: a building's edge darkens
them; far from any, the kept sky's median at that elevation); kept cells fade into it over FEATHER_PX. Writes the
panorama as a Radiance HDR file (.hdr, linear, relative to the lit road) beside a preview and the report; the build
(configure_render_v007, with the recipe's `sky_hdri`) shows it to the cameras at the lit road's rendered radiance, so
the sky renders against the road as in the photos; the scene's lighting stays as `astra sky` measured it. Never
overwrites.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

from toolkit import photo_stats as ps
from toolkit.runtime import RunLog, feature_enabled, frame_number, require_project, write_new_json

PRODUCER = 'toolkit.sky_hdri'
FEATURE = 'sky_hdri'
ERODE_PX = 2          # each sky mask shrunk by this at its edges (quarter-resolution pixels: 8 photo pixels)
BLOCK = 4             # cells per side of the blocks the agreement is judged on (about 0.7 degrees at 2048 wide)
MIN_BLOCK_PHOTOS = 3  # a block is kept only if this many photos saw sky in it ...
MAX_SPREAD = 0.4      # ... and their samples agree: median absolute deviation of log2 luminance, stops
FEATHER_PX = 16       # kept cells fade into the repeated pattern over this many cells at their edges (about 3 degrees)
EDGE_CELLS = 4        # kept cells this close to a gap are left out of the pattern's brightness (a building's edge)
LEVEL_SIGMA = 24      # the pattern's brightness: the kept sky around it, blurred over this many cells (about 4 degrees)
LEVEL_EPS = 0.02      # far from any kept sky (blurred weight under about this), the kept sky's median at that elevation
MIN_PATCH = 32        # the repeated pattern: the largest rectangle of kept sky, at least this many cells a side
MIN_PHOTOS = 6        # fewer photos with a sky mask and a lit road: not measured
MIN_ROAD_PX = 400


class HdriError(RuntimeError):
    pass


def pano_index(d, w):
    """Panorama (row, col) of unit world directions, Blender's equirectangular layout (top row: the zenith)."""
    h = w // 2
    u = (0.5 - np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi)) % 1.0
    v = np.arcsin(np.clip(d[..., 2], -1, 1)) / np.pi + 0.5
    return np.clip(((1 - v) * h).astype(int), 0, h - 1), np.clip((u * w).astype(int), 0, w - 1)


def samples(run, w):
    """(cell index, colour relative to the lit road, photo number, per-photo rows) from every photo with a sky mask."""
    from scipy import ndimage
    idx, val, pid, rows = [], [], [], []
    for cam, frame, step in ps.keyframes(run, 1):
        sky = ps.mask(run, cam, step, ('sky',))
        if sky is None:
            continue
        road, objects = ps.mask(run, cam, step, ('road',)), ps.mask(run, cam, step, ps.OBJECTS)
        rgb = ps.photo(run, frame)
        hgt, wid = min(rgb.shape[0], sky.shape[0]), min(rgb.shape[1], sky.shape[1])
        rgb, sky = rgb[:hgt, :wid], sky[:hgt, :wid]
        objects = objects[:hgt, :wid] if objects is not None else np.zeros_like(sky)
        lum = ps.luminance(rgb)
        lit = (road[:hgt, :wid] & ~objects) if road is not None else None
        split = ps.road_split(lum[lit]) if lit is not None and lit.sum() > MIN_ROAD_PX else None
        if not split:
            rows.append({'camera': cam, 'frame': frame['index'], 'used': False, 'why': 'no lit road to scale by'})
            continue
        sel = ndimage.binary_erosion(sky, iterations=ERODE_PX) & ~objects
        d, _ = ps.rays(frame, lum.shape)
        r, c = pano_index(d[sel], w)
        idx.append(r * w + c)
        val.append(rgb[sel] / split[0])
        pid.append(np.full(int(sel.sum()), len(rows)))
        el = np.degrees(np.arcsin(np.clip(d[sel][:, 2], -1, 1)))
        rows.append({'camera': cam, 'frame': frame['index'], 'used': True, 'sky_pixels': int(sel.sum()),
                     'lit_road': round(float(split[0]), 4), 'elevation_deg': [round(float(el.min()), 1), round(float(el.max()), 1)] if len(el) else None})
    if not idx:
        return np.zeros(0, int), np.zeros((0, 3)), np.zeros(0, int), rows
    return np.concatenate(idx), np.concatenate(val), np.concatenate(pid), rows


def trusted(idx, val, pid, w):
    """(samples kept, counts): only those in blocks MIN_BLOCK_PHOTOS photos saw and whose samples agree."""
    nb = w // BLOCK
    block = (idx // w) // BLOCK * nb + (idx % w) // BLOCK
    pairs = np.unique(block * (int(pid.max()) + 1) + pid)
    blocks, photos = np.unique(pairs // (int(pid.max()) + 1), return_counts=True)
    enough = blocks[photos >= MIN_BLOCK_PHOTOS]
    lum = np.log2(np.maximum(ps.luminance(val), 1e-4))
    order = np.lexsort((lum, block))
    ub, start, count = np.unique(block[order], return_index=True, return_counts=True)
    med = lum[order][start + (count - 1) // 2]
    dev = np.abs(lum - med[np.searchsorted(ub, block)])
    order = np.lexsort((dev, block))
    mad = dev[order][start + (count - 1) // 2]
    agree = ub[mad <= MAX_SPREAD]
    keep_blocks = np.intersect1d(enough, agree)
    keep = np.isin(block, keep_blocks)
    return keep, {'blocks_seen': int(len(ub)), 'blocks_kept': int(len(keep_blocks)),
                  'dropped_few_photos': int(len(ub) - len(enough)), 'dropped_disagreeing': int(len(np.setdiff1d(enough, agree))),
                  'samples_kept': round(float(keep.mean()), 3)}


def medians(idx, val):
    """(cells, per-cell median colour (the lower median, per channel), samples per cell)."""
    cells, start, count = np.unique(np.sort(idx), return_index=True, return_counts=True)
    out = np.zeros((len(cells), 3))
    for ch in range(3):
        order = np.lexsort((val[:, ch], idx))
        out[:, ch] = val[order, ch][start + (count - 1) // 2]
    return cells, out, count


def largest_patch(seen):
    """(first row, end row, first column, end column) of the largest rectangle of kept blocks (BLOCK x BLOCK cells) at
    least MIN_PATCH cells a side, or None."""
    h, w = seen.shape
    blk = seen[:h // BLOCK * BLOCK, :w // BLOCK * BLOCK].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).all((1, 3))
    side = -(-MIN_PATCH // BLOCK)
    best, box = 0, None
    height = np.zeros(blk.shape[1], int)
    for r in range(blk.shape[0]):  # the largest rectangle under each row's histogram of kept blocks above it
        height = np.where(blk[r], height + 1, 0)
        stack = []
        for c in range(len(height) + 1):
            hc = height[c] if c < len(height) else 0
            first = c
            while stack and stack[-1][1] >= hc:
                first, hs = stack.pop()
                if hs * (c - first) > best and hs >= side and c - first >= side:
                    best, box = hs * (c - first), (r - hs + 1, r + 1, first, c)
            stack.append((first, hc))
    return tuple(int(x) * BLOCK for x in box) if box else None


def level(pano, seen):
    """log2 luminance of the repeated pattern at every cell: the kept sky around it (the cells within EDGE_CELLS of a gap
    left out), blurred over LEVEL_SIGMA cells around the azimuth; far from any, the kept sky's median at that elevation
    (rows above and below every kept one: the nearest)."""
    from scipy import ndimage
    core = ndimage.binary_erosion(seen, iterations=EDGE_CELLS)
    core = core if core.any() else seen
    lg = np.log2(np.maximum(ps.luminance(pano), 1e-4))
    rows = np.array([np.median(lg[r][core[r]]) if core[r].any() else np.nan for r in range(len(seen))])
    good = np.flatnonzero(~np.isnan(rows))
    row = ndimage.gaussian_filter1d(np.interp(np.arange(len(seen)), good, rows[good]), LEVEL_SIGMA / 4, mode='nearest')

    def blur(x):
        return ndimage.gaussian_filter(x, LEVEL_SIGMA, mode=('nearest', 'wrap'))
    return (blur(np.where(core, lg, 0.0)) + LEVEL_EPS * row[:, None]) / (blur(core.astype(float)) + LEVEL_EPS)


def _back_and_forth(i, n):
    p = i % (2 * n)
    return np.where(p < n, p, 2 * n - 1 - p)


def fill(pano, seen):
    """Every cell no photo gave agreeing sky: a repeated pattern from a large area of sky, the largest
    rectangle of kept sky, each row of it over its mean luminance, tiled back and forth (no seams), at level()'s
    brightness; without one (no kept rectangle MIN_PATCH cells a side), the kept sky's median colour at that brightness.
    Kept cells fade into it over FEATHER_PX. Returns the coverage."""
    from scipy import ndimage
    h, w = seen.shape
    bright = 2.0 ** level(pano, seen)
    box = largest_patch(seen)
    if box:
        r0, r1, c0, c1 = box
        patch = pano[r0:r1, c0:c1]
        tex = patch / np.maximum(ps.luminance(patch).mean(1), 1e-6)[:, None, None]
        tex = tex[_back_and_forth(np.arange(h) - r0, r1 - r0)][:, _back_and_forth(np.arange(w) - c0, c1 - c0)]
    else:
        colour = np.median(pano[seen], 0)
        tex = np.broadcast_to(colour / max(float(ps.luminance(colour)), 1e-6), pano.shape)
    pattern = tex * bright[..., None]
    wgt = np.clip(ndimage.distance_transform_edt(seen) / (FEATHER_PX + 1), 0, 1)[..., None]
    pano[...] = np.where(seen[..., None], wgt * pano + (1 - wgt) * pattern, pattern)
    rows = np.flatnonzero(seen.any(1))

    def el(r):
        return round(90 - 180 * (r + .5) / h, 1)
    return {'kept': round(float(seen.mean()), 4), 'repeated_pattern': round(float(1 - seen.mean()), 4),
            'kept_rows_elevation_deg': [el(rows.min()), el(rows.max())],
            'pattern': {'cells': [r1 - r0, c1 - c0], 'elevation_deg': [el(r1 - 1), el(r0)],
                        'azimuth_deg': [round((0.5 - c1 / w) * 360, 1), round((0.5 - c0 / w) * 360, 1)]} if box else None}


def _preview(pano, path):
    from PIL import Image
    scale = np.quantile(pano.max(-1), 0.99)
    s = np.clip(pano / max(scale, 1e-6), 0, 1)
    s = np.where(s <= 0.0031308, s * 12.92, 1.055 * s ** (1 / 2.4) - 0.055)
    Image.fromarray((s * 255).astype(np.uint8)).resize((pano.shape[1] // 2, pano.shape[0] // 2)).save(path)


def hdri(run_dir, out, width=2048):
    import cv2
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('light', 'sky_hdri_start', out=out, width=width)
    if not feature_enabled(FEATURE, run):
        raise HdriError(f'`astra sky-hdri` is not part of this trial\'s toolkit version ({FEATURE} is off)')
    if (run / out).exists():
        raise HdriError(f'{out} exists; never overwritten: choose a new version')
    w = int(width) // 2 * 2
    idx, val, pid, rows = samples(run, w)
    used = sum(r['used'] for r in rows)
    if used < MIN_PHOTOS:
        raise HdriError(f'{used} photos with a sky mask and a lit road (at least {MIN_PHOTOS}): make the sky masks first '
                        '(`astra segment --prompts sky`, a GPU)')
    keep, agreement = trusted(idx, val, pid, w)
    if not keep.any():
        raise HdriError(f'no direction seen by {MIN_BLOCK_PHOTOS} photos with agreeing sky: {agreement}')
    cells, med, count = medians(idx[keep], val[keep])
    pano = np.zeros((w // 2 * w, 3))
    pano[cells] = med
    seen = np.zeros(w // 2 * w, bool)
    seen[cells] = True
    pano, seen = pano.reshape(w // 2, w, 3), seen.reshape(w // 2, w)
    cover = fill(pano, seen)
    stem = pathlib.Path(out).with_suffix('')
    hdr, prev = stem.as_posix() + '.hdr', stem.as_posix() + '_preview.png'
    (run / hdr).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(run / hdr), pano[..., ::-1].astype(np.float32)):
        raise HdriError(f'{hdr}: could not be written')
    _preview(pano, run / prev)
    up = pano[: w // 4]
    report = {'producer': PRODUCER, 'hdri': hdr, 'preview': prev, 'width': w, 'height': w // 2,
              'layout': 'equirectangular as Blender\'s environment texture: u = 1/2 - atan2(y, x) / 2 pi, v = elevation / pi + 1/2, top row the zenith; local frame, Z up',
              'units': 'linear RGB relative to the same photo\'s lit road luminance (median over the drive)',
              'photos': used, 'photos_without_road': len(rows) - used, 'samples': int(len(idx)), 'samples_per_seen_cell': round(float(np.median(count)), 1),
              'coverage': cover, 'agreement': agreement, 'rules': {'erode_px': ERODE_PX, 'block_cells': BLOCK,
              'min_block_photos': MIN_BLOCK_PHOTOS, 'max_spread_stops': MAX_SPREAD, 'feather_cells': FEATHER_PX,
              'edge_cells': EDGE_CELLS, 'level_sigma_cells': LEVEL_SIGMA, 'min_patch_cells': MIN_PATCH},
              'median_sky_over_road': round(float(np.median(ps.luminance(up.reshape(-1, 3)))), 3),
              'per_photo': rows, 'evidence': 'measured: SAM3 sky masks of the keyframe photos, outdoor3D object masks left out'}
    write_new_json(run / out, report)
    kf = ps.keyframes(run, 1)
    looked = segmented(run, kf)
    note = (f'sky looked for on {looked} of {len(kf)} keyframe photos: `astra segment --prompts sky` on all of them gives more '
            'photos per direction (fewer directions dropped, fewer ghosts)') if looked < 0.9 * len(kf) else None
    summary = {'out': out, 'hdri': hdr, 'preview': prev, 'photos': used, 'coverage': cover, 'agreement': agreement,
               **({'note': note} if note else {}),
               'median_sky_over_road': report['median_sky_over_road']}
    log('light', 'sky_hdri_complete', **summary)
    return summary


def segmented(run, kf):
    """How many keyframe photos were looked at for sky (a photo with no sky has no mask): every one with outdoor3D's own
    sky masks, else those in astra segment's index."""
    seg = ps.segmentation(run)
    if seg and any(seg.glob('*/sky_[0-9]*')):
        return len(kf)
    index = pathlib.Path(run) / 'derived' / 'masks' / 'sky' / 'index.json'
    done = set(json.loads(index.read_text())) if index.is_file() else set()
    return sum(f'{cam}/{frame_number(f):03d}' in done for cam, f, _ in kf)


def main():
    ap = argparse.ArgumentParser(description='The sky the cameras saw over the whole drive, as one HDRI for the render\'s background')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/light/sky_hdri_v001.json (the .hdr is written beside it)')
    ap.add_argument('--width', type=int, default=2048)
    a = ap.parse_args()
    require_project(a.run)
    try:
        print(json.dumps(hdri(a.run, a.out, a.width), indent=1))
    except HdriError as e:
        sys.exit(f'astra sky-hdri: {e}')


if __name__ == '__main__':
    main()
