"""The road's colour measured from the photos, for the asphalt (feature measured_asphalt). Called by astra textures.

In every second keyframe photo, the lit road (outdoor3D's road mask minus every object mask, brighter than the photo's
lit/shadow cut, so shadows do not bake in; strongly coloured pixels, unmasked cones or tarps, left out) is projected onto
the ingest's ground (toolkit.ground: the measured surface, else the plane), within RANGE_M of the camera, relative to the
photo's lit road at the same distance (DIST_BIN_M bins: the exposure and the brightening of asphalt at grazing angles
cancel). Per CELL_M cell its mean colour; the map is the cells' colour
against the road's mean colour (patches, wear, tyre tracks: luminance kept within LUM_RANGE), smoothed with a Gaussian of
BLUR_M, times the shift from the default tile's chroma to the photos' road chroma. The build multiplies the tile by it.
A statistic at half-metre cells, blurred over a metre: no photo pixels are copied.
"""
import pathlib

import numpy as np

from toolkit import photo_stats as ps
from toolkit.ground import Ground

CELL_M, BLUR_M, RANGE_M, MARGIN_M, DIST_BIN_M = 0.5, 1.0, 30.0, 2.0, 2.0
MAX_CHROMA_DEV = 0.15  # a road pixel whose chroma is further than this from the photo's road chroma is not asphalt
LUM_RANGE, CHROMA_RANGE = (0.7, 1.3), (0.8, 1.25)
MAX_PX = 1024


def tile_colour(path):
    from PIL import Image
    a = ps.linear(np.asarray(Image.open(path).convert('RGB'), float) / 255)
    return a.reshape(-1, 3).mean(0)


def measure(run, tile, every=2):
    """(map RGB float (h, w, 3) in 0.5-2 with row 0 at max y, bounds [xmin, ymin, xmax, ymax], report dict)."""
    run = pathlib.Path(run)
    ground = Ground.load(run)  # the measured surface (feature measured_ground), else the plane
    xs, ys, cols = [], [], []
    photos = 0
    for cam, frame, step in ps.keyframes(run, every):
        road = ps.mask(run, cam, step, ('road',))
        objects = ps.mask(run, cam, step, ps.OBJECTS)
        if road is None:
            continue
        sel = road & ~objects if objects is not None else road
        if sel.sum() < 400:
            continue
        rgb = ps.photo(run, frame)
        lum = ps.luminance(rgb)
        split = ps.road_split(lum[sel])
        if not split:
            continue
        sel &= lum > split[3]
        d, o = ps.rays(frame, lum.shape)
        d = d[sel]
        p, t = ground.intersect(o, d)
        dist = np.hypot(p[:, 0] - o[0], p[:, 1] - o[1])
        px = rgb[sel]
        plum = ps.luminance(px)
        chroma = px / np.maximum(plum, 1e-6)[:, None]
        ok = (t > 0) & (dist < RANGE_M) & (np.abs(chroma - np.median(chroma, 0)).max(1) < MAX_CHROMA_DEV)
        bins = (dist / DIST_BIN_M).astype(int)
        ref = np.full(len(px), split[0])
        for k in np.unique(bins[ok]):
            inb = ok & (bins == k)
            if inb.sum() >= 50:
                ref[inb] = np.median(plum[inb])
        xs.append(p[ok, 0])
        ys.append(p[ok, 1])
        cols.append(px[ok] / ref[ok, None])
        photos += 1
    if not photos:
        return None, None, {'photos': 0}
    x, y, col = np.concatenate(xs), np.concatenate(ys), np.concatenate(cols)
    bounds = [x.min() - MARGIN_M, y.min() - MARGIN_M, x.max() + MARGIN_M, y.max() + MARGIN_M]
    cell = max(CELL_M, (bounds[2] - bounds[0]) / MAX_PX, (bounds[3] - bounds[1]) / MAX_PX)
    w, h = int(np.ceil((bounds[2] - bounds[0]) / cell)), int(np.ceil((bounds[3] - bounds[1]) / cell))
    i = np.clip(((bounds[3] - y) / cell).astype(int), 0, h - 1)  # row 0 at the largest y (an image's top)
    j = np.clip(((x - bounds[0]) / cell).astype(int), 0, w - 1)
    total, count = np.zeros((h, w, 3)), np.zeros((h, w))
    np.add.at(total, (i, j), col)
    np.add.at(count, (i, j), 1)
    mean_rgb = col.mean(0)
    mean_lum = float(ps.luminance(mean_rgb))
    from scipy.ndimage import gaussian_filter
    sigma = BLUR_M / cell
    weight = gaussian_filter(np.minimum(count, 20.0), sigma)
    seen = count > 0
    rel = np.where(seen[..., None], total / np.maximum(count, 1)[..., None] / mean_rgb, 0)
    smooth = np.stack([gaussian_filter(rel[..., k] * np.minimum(count, 20.0), sigma) for k in range(3)], -1)
    smooth = np.where(weight[..., None] > 1e-3, smooth / np.maximum(weight, 1e-3)[..., None], 1.0)
    lum = ps.luminance(smooth)
    smooth = smooth * (np.clip(lum, *LUM_RANGE) / np.maximum(lum, 1e-6))[..., None]
    shift = np.clip((mean_rgb / mean_lum) / (tile / float(ps.luminance(tile))), *CHROMA_RANGE)
    vmap = np.clip(smooth * shift, 0.5, 2.0)
    report = {'photos': photos, 'road_points': int(len(x)), 'cells_seen': int(seen.sum()), 'cell_m': round(cell, 3),
              'blur_sigma_m': BLUR_M, 'range_m': RANGE_M, 'road_chroma': (mean_rgb / mean_lum).round(4).tolist(),
              'tile_chroma': (tile / float(ps.luminance(tile))).round(4).tolist(), 'chroma_shift': shift.round(4).tolist(),
              'luminance_variation_p5_p95': [round(float(np.quantile(ps.luminance(vmap[seen]), q)), 3) for q in (.05, .95)]}
    return vmap, [round(v, 3) for v in bounds], report
