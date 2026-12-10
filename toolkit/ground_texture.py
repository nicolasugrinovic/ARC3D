"""ground_texture: the built ground's colour from the photos (feature photo_ground).

    python -m toolkit.ground_texture --run RUN_DIR --ground outputs/validation/ground_surface_<version>.npz
        --sun derived/light/sun_vNNN.json --out derived/materials/ground_texture_vNNN.json
        [--gains derived/light/camera_gains_vNNN.json] [--workers 24]

Surface: the ground a build made (photo_ground_v001 exports the faces facing up of its road, sidewalks, median and LiDAR
ground), not a model of it, so a photo's curb lands on the built curb. Faces more than MAX_ABOVE_M above the measured
ground (a block's top) are left out. The surface is rasterised into square tiles of TILE_M in world x, y (TEXEL_M
texels) where it lies within RANGE_M of a camera: per texel the top face's height and normal.
Sampling: each texel is projected into every keyframe photo that sees it MIN_RANGE_M to RANGE_M away, at full
resolution, linear RGB divided by the photo's camera gains. A view is left out where something covers the texel: the
object masks (outdoor3D's and astra segment's, photo_stats.OBJECTS), the annotated boxes (moving ones in their own
frame, still ones in every frame, grown), and the fused static LiDAR above the ground nearer the camera (a depth buffer).
Blend: a weighted mean, a view's weight its image-border feather / (range^2 + 16); then three rounds in which each view's
colour is first scaled to the consensus (one gain per view, GAIN_CLIP) and its weight divided by (1 + (dev / s)^2)^2,
dev its largest channel difference from the last mean (after a 3 x 3 median over the texels: neighbours decide together;
0-255 sRGB), s in ROBUST_SCALES, the last two with the squared
weight (near views count more): passing cars, their moving shadows and the smears of tall things drop out.
Light: the texture is an albedo, which the neutral light renders as itself. At the sun's direction (the recipe's sun
file) the LiDAR height map (the fused static points, the still annotated vehicles as boxes) says which texels lie in
shadow; the prediction is refined on the photos: within SHADOW_MARGIN_M of a predicted shadow, a texel is shadow where
it is darker (over SHADOW_SMOOTH_M, so the asphalt's grain is not shadow) than the lit ground around it divided by the
square root of the light ratio, raised at most to that lit ground (a darker patch inside a predicted shadow is no light
blob); and only where the photos show the predicted shadows at all (their texels
MIN_SHADOW_CONTRAST darker than the lit ones: on an overcast day nothing is removed, darker asphalt is not shadow). Each texel is divided by the
light it got (measured_colors.Light: full sun and sky, or sky only), so the render's sun shades it once.
Holes: ground no photo saw within FILL_M of seen ground is filled from around (inpainting on a 20 cm grid, the asphalt's
grain copied from seen road); further out the texture fades out over FADE_M (its alpha) and the build's material shows.
Edges: the photos' sidewalk and road masks vote per texel, read where the texel's x, y lies at road level (the LiDAR's
measured ground, not the built surface: the road ends at a curb's foot, so a misplaced built curb does not drag the
photos' edge with it); each sidewalk strip of the build's street spec is walked every EDGE_STEP_M and the photos'
road-sidewalk edge found across it, within EDGE_SPAN_M: its offset from the built curb (positive: the photos' edge lies
further on the sidewalk side), per strip with the stretches more than EDGE_OFF_M off.
Writes the manifest (--out), the tiles in <out stem>/ (tile_<i>_<j>.png: RGBA, the albedo in sRGB and the alpha, row 0
the tile's largest y; tile_<i>_<j>.npz: heights, alpha and the seen share on a grid reduced REDUCE times, and at full resolution the views
that saw each texel and its shadow (1: predicted, 2: predicted and dark in the photos), row 0 its smallest y) and the
review sheet (<out stem>_review.jpg). Never overwrites.
"""
import argparse
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

from toolkit import photo_stats as ps
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.ground_texture'
FEATURE = 'photo_ground'
TILE_M = 25.6
TEXEL_M = 0.025              # 1024 texels a tile
RANGE_M = 30.0               # texels seen from further than this are left to nearer views
MIN_RANGE_M = 2.0
MAX_ABOVE_M = 0.5            # faces higher than this above the measured ground are not ground (block tops)
OCCLUDER_MIN_M = 0.3         # LiDAR points this high above the ground can hide it
FEATHER = (0.09, 0.12)       # the image border's feather, a share of the width and height
BOX_GROW_M = {'still': 0.2, 'moving': 0.5}
STILL_SPREAD_M = 0.5         # an annotated object whose boxes stay within this is still
GAIN_CLIP = (0.75, 1.30)
ROBUST_SCALES = ((False, None), (False, 25.0), (True, 18.0), (True, 14.0))  # (squared weight, s), the first plain
SHADOW_MARGIN_M = 0.75
MIN_SHADOW_CONTRAST = 1.2   # the predicted shadows must be this much darker than the lit ground in the photos to be removed
SHADOW_SMOOTH_M = 0.1      # a texel's darkness is judged over this (Gaussian): asphalt grain is not shadow
LIT_WINDOW_M = 2.0
FILL_M, FADE_M = 3.0, 1.0
COARSE = 8                   # the fill grid: 8 texels (20 cm)
REDUCE = 4                   # the tile's heights and alpha in the .npz
EDGE_STEP_M, EDGE_SPAN_M, EDGE_OFF_M, EDGE_MIN_RUN_M = 1.0, 2.0, 0.3, 2.0
GRAIN = 0.8

_G = {}                      # shared with the forked workers


class TextureError(RuntimeError):
    pass


# ---------- the surface ----------

def load_ground(run, rel):
    z = np.load(pathlib.Path(run) / rel, allow_pickle=False)
    out = {k: z[k] for k in z.files}
    for k in ('ground_hash', 'build_version', 'street_spec'):
        if k in out:
            out[k] = str(out[k]) or None
    return out


def tiles_of(V, T, centres):
    """{(i, j): triangle ids} of the tiles with ground within RANGE_M of a camera, and the grid origin."""
    lo = V[T].min(1)[:, :2]
    hi = V[T].max(1)[:, :2]
    origin = np.floor(lo.min(0) / TILE_M) * TILE_M
    i0 = np.floor((lo - origin) / TILE_M).astype(int)
    i1 = np.floor((hi - origin) / TILE_M).astype(int)
    out = {}
    for t in range(len(T)):
        for i in range(i0[t, 0], i1[t, 0] + 1):
            for j in range(i0[t, 1], i1[t, 1] + 1):
                out.setdefault((i, j), []).append(t)
    keep = {}
    for (i, j), ts in out.items():
        a = origin + np.array([i, j]) * TILE_M
        d = np.hypot(np.clip(centres[:, 0], a[0], a[0] + TILE_M) - centres[:, 0], np.clip(centres[:, 1], a[1], a[1] + TILE_M) - centres[:, 1])
        if d.min() <= RANGE_M:
            keep[(i, j)] = np.array(ts)
    return keep, origin


def rasterise(V, T, tri_ids, corner):
    """Per texel of the tile at `corner` (row 0 at the smallest y): the top face's height and id (nan / -1: none)."""
    n = int(round(TILE_M / TEXEL_M))
    zbuf = np.full((n, n), -np.inf)
    tid = np.full((n, n), -1, np.int32)
    for t in tri_ids:
        a, b, c = V[T[t]]
        xmin, ymin = min(a[0], b[0], c[0]), min(a[1], b[1], c[1])
        xmax, ymax = max(a[0], b[0], c[0]), max(a[1], b[1], c[1])
        c0 = max(int(math.floor((xmin - corner[0]) / TEXEL_M - 0.5)), 0)
        c1 = min(int(math.ceil((xmax - corner[0]) / TEXEL_M - 0.5)), n - 1)
        r0 = max(int(math.floor((ymin - corner[1]) / TEXEL_M - 0.5)), 0)
        r1 = min(int(math.ceil((ymax - corner[1]) / TEXEL_M - 0.5)), n - 1)
        if c1 < c0 or r1 < r0:
            continue
        xs = corner[0] + (np.arange(c0, c1 + 1) + 0.5) * TEXEL_M
        ys = corner[1] + (np.arange(r0, r1 + 1) + 0.5) * TEXEL_M
        X, Y = np.meshgrid(xs, ys)
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d
        l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        if not inside.any():
            continue
        z = l1 * a[2] + l2 * b[2] + l3 * c[2]
        sub = zbuf[r0:r1 + 1, c0:c1 + 1]
        upd = inside & (z > sub)
        sub[upd] = z[upd]
        tid[r0:r1 + 1, c0:c1 + 1][upd] = t
    zbuf[tid < 0] = np.nan
    return zbuf, tid


# ---------- the views ----------

def _views(run):
    cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())
    out = []
    for cam, f, step in ps.keyframes(run):
        spec = cams['cameras'][cam]
        out.append({'camera': cam, 'frame': f, 'step': step, 'W': spec['width'], 'H': spec['height']})
    return out


def _boxes(run):
    """Annotated boxes as (still [corners (8, 3)], moving {sample_token: [corners]}), still ones at their median pose."""
    ann = json.loads((run / 'derived/geometry/annotations_v001.json').read_text())['annotations']
    by = {}
    for a in ann:
        by.setdefault(a['instance_token'], []).append(a)

    def corners(t, q, wlh, grow):
        w, l, h = wlh
        w, l = w + 2 * grow, l + 2 * grow
        x = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * l / 2
        y = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
        zz = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * (h / 2 + grow)
        wq, xq, yq, zq = q
        R = np.array([[1 - 2 * (yq * yq + zq * zq), 2 * (xq * yq - zq * wq), 2 * (xq * zq + yq * wq)],
                      [2 * (xq * yq + zq * wq), 1 - 2 * (xq * xq + zq * zq), 2 * (yq * zq - xq * wq)],
                      [2 * (xq * zq - yq * wq), 2 * (yq * zq + xq * wq), 1 - 2 * (xq * xq + yq * yq)]])
        return np.stack([x, y, zz], 1) @ R.T + np.asarray(t, float)

    still, moving, still_vehicles = [], {}, []
    for rows in by.values():
        P = np.array([r['translation_local'] for r in rows], float)
        if np.ptp(P[:, :2], axis=0).max() <= STILL_SPREAD_M:
            r = rows[int(np.argmax([x.get('num_lidar_pts', 0) for x in rows]))]
            still.append(corners(np.median(P, 0), r['rotation_wxyz'], r['size_wlh'], BOX_GROW_M['still']))
            if r['category'].startswith('vehicle.'):
                still_vehicles.append((np.median(P, 0), r['rotation_wxyz'], r['size_wlh']))
        else:
            for r in rows:
                moving.setdefault(r['sample_token'], []).append(corners(r['translation_local'], r['rotation_wxyz'], r['size_wlh'],
                                                                        BOX_GROW_M['moving']))
    return still, moving, still_vehicles


def _project(K, M, P):
    c = P @ M[:3, :3].T + M[:3, 3]
    z = c[:, 2]
    return c[:, 0] / np.where(z > 1e-6, z, 1e-6) * K[0, 0] + K[0, 2], c[:, 1] / np.where(z > 1e-6, z, 1e-6) * K[1, 1] + K[1, 2], z


def _box_mask(K, M, boxes, shape):
    """Quarter-resolution mask of the boxes' projections (each box's corners clipped at 0.3 m in front of the camera)."""
    import cv2
    m = np.zeros(shape, np.uint8)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for c in boxes:
        cc = c @ M[:3, :3].T + M[:3, 3]
        if (cc[:, 2] < 0.3).all():
            continue
        pts = []
        for i, j in edges:
            a, b = cc[i], cc[j]
            if a[2] < 0.3 and b[2] < 0.3:
                continue
            if a[2] < 0.3:
                a = a + (b - a) * (0.3 - a[2]) / (b[2] - a[2])
            if b[2] < 0.3:
                b = b + (a - b) * (0.3 - b[2]) / (a[2] - b[2])
            pts += [a, b]
        pts = np.array(pts)
        uv = np.c_[pts[:, 0] / pts[:, 2] * K[0, 0] + K[0, 2], pts[:, 1] / pts[:, 2] * K[1, 1] + K[1, 2]] / ps.STEP
        hull = cv2.convexHull(np.clip(uv, -2000, 4000).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(m, hull, 1)
    return m.astype(bool)


_LUT = ps.linear(np.arange(256) / 255.0).astype(np.float32)


def _sample(k):
    """One view: (k, texel ids, linear colours / gains, weights, labels 1 road / 2 sidewalk / 0)."""
    import cv2
    from PIL import Image
    v = _G['views'][k]
    run, f, cam, step = _G['run'], v['frame'], v['camera'], v['step']
    W, H = v['W'], v['H']
    K = np.array(f['K'], float)
    Tcw = np.array(f['world_from_cv'], float)
    M = np.linalg.inv(Tcw)
    centre = Tcw[:3, 3]
    tiles = [t for t, a in _G['corners'].items()
             if math.hypot(min(max(centre[0], a[0]), a[0] + TILE_M) - centre[0], min(max(centre[1], a[1]), a[1] + TILE_M) - centre[1]) <= RANGE_M]
    if not tiles:
        return k, None
    idx = np.concatenate([np.arange(*_G['span'][t]) for t in tiles])
    P = _G['xyz'][idx]
    r = np.linalg.norm(P - centre, axis=1)
    sel = r < RANGE_M
    idx, P, r = idx[sel], P[sel], r[sel]
    u, vv, z = _project(K, M, P)
    ok = (z > MIN_RANGE_M) & (u >= 1) & (u < W - 2) & (vv >= 1) & (vv < H - 2)
    if ok.sum() < 100:
        return k, None
    idx, P, r, u, vv, z = idx[ok], P[ok], r[ok], u[ok], vv[ok], z[ok]
    h4, w4 = H // ps.STEP, W // ps.STEP
    qi, qj = np.clip((vv / ps.STEP).astype(int), 0, h4 - 1), np.clip((u / ps.STEP).astype(int), 0, w4 - 1)
    # the LiDAR above the ground in front of the texel
    ou, ov, oz = _project(K, M, _G['occluders'])
    m = (oz > 1.0) & (ou >= 0) & (ou < W) & (ov >= 0) & (ov < H)
    depth = np.full((h4, w4), np.inf, np.float32)
    np.minimum.at(depth, ((ov[m] / ps.STEP).astype(int), (ou[m] / ps.STEP).astype(int)), oz[m].astype(np.float32))
    depth = -cv2.dilate(-depth, np.ones((5, 5), np.uint8))
    keep = depth[qi, qj] > z - np.maximum(0.35, 0.04 * z)
    # what the masks and the boxes say covers the ground
    cover = np.zeros((h4, w4), bool)
    if step is not None:
        obj = ps.mask(run, cam, step, ps.OBJECTS)
        if obj is not None:
            cover |= obj
    boxes = _G['still'] + _G['moving'].get(f['sample_token'], [])
    if boxes:
        cover |= _box_mask(K, M, boxes, (h4, w4))
    cover = cv2.dilate(cover.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    keep &= ~cover[qi, qj]
    if keep.sum() < 100:
        return k, None
    idx, r, u, vv, qi, qj = idx[keep], r[keep], u[keep], vv[keep], qi[keep], qj[keep]
    img = _LUT[np.asarray(Image.open(run / 'data' / f['filename']).convert('RGB'))]
    x0, y0 = np.floor(u).astype(int), np.floor(vv).astype(int)
    fx, fy = (u - x0)[:, None].astype(np.float32), (vv - y0)[:, None].astype(np.float32)
    col = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy
           + img[y0 + 1, x0 + 1] * fx * fy) / _G['gain'](cam, f['index']).astype(np.float32)
    fu = np.clip(np.minimum(u, W - 1 - u) / (FEATHER[0] * W), 0, 1)
    fv = np.clip(np.minimum(vv, H - 1 - vv) / (FEATHER[1] * H), 0, 1)
    w = (fu * fu * (3 - 2 * fu)) * (fv * fv * (3 - 2 * fv)) / (r * r + 16.0)
    # the masks' labels where the texel's x, y lies at road level (the LiDAR's measured ground, not the built surface):
    # the road ends at a curb's foot whatever the built sidewalk does, so the edge check does not follow the build
    lab = np.zeros(len(idx), np.uint8)
    if step is not None:
        road = ps.mask(run, cam, step, ('road',))
        side = ps.mask(run, cam, step, ('sidewalk',))
        Pg = _G['xyz'][idx].astype(float)
        Pg[:, 2] = _G['road_z'][idx]
        ug, vg, zg = _project(K, M, Pg)
        inside = (zg > MIN_RANGE_M) & (ug >= 0) & (ug < W) & (vg >= 0) & (vg < H)
        gi = np.clip((vg / ps.STEP).astype(int), 0, h4 - 1)
        gj = np.clip((ug / ps.STEP).astype(int), 0, w4 - 1)
        if road is not None:
            lab[inside & road[gi, gj]] = 1
        if side is not None:
            lab[inside & side[gi, gj]] = 2
    return k, (idx.astype(np.int32), col.astype(np.float16), w.astype(np.float32), lab)


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def tile_median(values, spans, TID, k=3):
    """Per-texel values (n, c) after a k x k median over each tile's texel grid (texels without ground left out)."""
    import cv2
    out = values.copy()
    for key, (a, b) in spans.items():
        tid = TID[key]
        rr, cc = np.nonzero(tid >= 0)
        for ch in range(values.shape[1]):
            g = np.zeros(tid.shape, np.float32)
            g[rr, cc] = values[a:b, ch]
            out[a:b, ch] = cv2.medianBlur(g, k)[rr, cc]
    return out


def blend(samples, n, smooth=None):
    """The robust re-weighted mean of every view's samples: (mean linear colour (n, 3), final weight (n,), first-pass
    weight (n,), road votes, sidewalk votes, per-view gains, views that saw each texel). `smooth`: the consensus a view
    is compared with is the last mean after it (a small median over the texels), so neighbouring texels keep or drop
    the same views and a disagreement does not turn into salt-and-pepper."""
    mean, w1 = None, None
    gains = {}
    nviews = np.zeros(n, np.uint16)
    for p, (squared, s) in enumerate(ROBUST_SCALES):
        acc = np.zeros((n, 3), np.float64)
        ws = np.zeros(n, np.float64)
        vr = np.zeros(n, np.float32)
        vs = np.zeros(n, np.float32)
        for k, (idx, col, w, lab) in samples.items():
            c = col.astype(np.float32)
            wt = w * w if squared else w.copy()
            if mean is not None:
                ref = ref_all[idx]
                g = np.clip(np.median((ref + 0.005) / (c + 0.005), axis=0), *GAIN_CLIP)
                gains[k] = g
                c = c * g
                dev = np.abs(_srgb(c) - _srgb(ref)).max(1) * 255
                wt = wt / (1 + (dev / s) ** 2) ** 2
            acc[idx] += c * wt[:, None]
            ws[idx] += wt
            vr[idx] += wt * (lab == 1)
            vs[idx] += wt * (lab == 2)
            if p == 0:
                nviews[idx] += 1
        mean = (acc / np.maximum(ws, 1e-30)[:, None]).astype(np.float32)
        mean[ws <= 0] = 0
        ref_all = smooth(mean) if smooth else mean
        if p == 0:
            w1 = ws.copy()
    return mean, ws, w1, vr, vs, gains, nviews


# ---------- light ----------

def shadow_prediction(run, sun, xy, still_vehicles):
    """Per texel: in the shadow of the LiDAR height map (static points, still vehicles as boxes) at the sun's direction."""
    from toolkit import sun_image as si
    from toolkit.sidewalks import Ground
    to_sun = np.asarray(sun['direction_to_sun_world'], float)
    el = math.degrees(math.asin(max(min(to_sun[2], 1), -1)))
    az = math.degrees(math.atan2(to_sun[0], to_sun[1])) % 360
    if el <= 0:
        return np.ones(len(xy), bool), {'elevation_deg': el, 'note': 'the sun is below the horizon: all shadow'}
    ground = Ground(run)
    world = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    track = np.array([[p['x'], p['y'], p['z']] for p in world['ground_profile']]) if world.get('ground_profile') else \
        np.array(world['ego_path_local'])[:, :3]
    cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())
    samples = sorted({f['sample_token'] for c in cams['cameras'].values() for f in c['frames']})
    sw = si.sweeps(run, set(samples[::max(len(samples) // 6, 1)]), 2.0)
    if sw:
        sensor_z = float(np.median([s[1][2] - ground.z(np.array([s[1][0]]), np.array([s[1][1]]))[0] for s in sw.values()]))
        up = float(np.median([np.percentile(np.degrees(np.arctan2(s[2][:, 2], np.linalg.norm(s[2][:, :2], axis=1))), 99.9)
                              for s in sw.values()]))
    else:
        sensor_z, up = 1.8, 10.0
    static = np.load(run / 'derived/geometry/static_fused_v001.npz')['points'].astype(float)
    lo, hi = xy.min(0) - si.REACH_M, xy.max(0) + si.REACH_M
    static = static[np.all((static[:, :2] >= lo) & (static[:, :2] <= hi), axis=1)]
    hm = si.HeightMap(ground, static, track, up, sensor_z, lo, hi)
    tops = hm.static.copy()
    for t, q, (w, l, h) in still_vehicles:  # parked cars cast shadows too; the fused LiDAR has them removed
        wq, xq, yq, zq = q
        yaw = math.atan2(2 * (wq * zq + xq * yq), 1 - 2 * (yq * yq + zq * zq))
        a, b = np.meshgrid(np.arange(-l / 2, l / 2 + 1e-6, 0.2), np.arange(-w / 2, w / 2 + 1e-6, 0.2))
        px = t[0] + a.ravel() * math.cos(yaw) - b.ravel() * math.sin(yaw)
        py = t[1] + a.ravel() * math.sin(yaw) + b.ravel() * math.cos(yaw)
        ij = np.floor((np.c_[px, py] - hm.lo) / si.DSM_CELL_M).astype(int)
        okk = (ij[:, 0] >= 0) & (ij[:, 0] < tops.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < tops.shape[1])
        tops[ij[okk, 0], ij[okk, 1]] = np.maximum(tops[ij[okk, 0], ij[okk, 1]], h)
    out = np.zeros(len(xy), bool)
    for s in range(0, len(xy), 300000):
        out[s:s + 300000] = si.horizon(tops, hm.lo, xy[s:s + 300000], [az])[:, 0] > el
    return out, {'azimuth_deg': round(az, 2), 'elevation_deg': round(el, 2), 'cut_off_cells': hm.cut_cells,
                 'still_vehicles': len(still_vehicles)}


# ---------- the tool ----------

def ground_texture(run_dir, ground_rel, sun_rel, out_rel, gains_rel=None, workers=24):
    import cv2
    from multiprocessing import get_context
    from toolkit import measured_colors as mc
    from toolkit.sidewalks import Ground
    t0 = time.time()
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('materials', 'ground_texture_start', ground=ground_rel, sun=sun_rel, out=out_rel)
    try:
        if not feature_enabled(FEATURE, run):
            raise TextureError(f'`astra ground-texture` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        out = run / out_rel
        tile_dir = out.with_suffix('')
        sheet = out.with_name(out.stem + '_review.jpg')
        for p in (out, tile_dir, sheet):
            if p.exists():
                raise TextureError(f'{p.relative_to(run)} exists; never overwrite: choose a new version')
        g = load_ground(run, ground_rel)
        sun = json.loads((run / sun_rel).read_text())
        if gains_rel is None:
            found = sorted((run / 'derived/light').glob('camera_gains_v*.json'))
            gains_rel = str(found[-1].relative_to(run)) if found else None
        from toolkit import camera_gains
        gain = camera_gains.load(run, gains_rel) if gains_rel else (lambda cam, frame: np.ones(3))
        V, T = g['vertices'].astype(float), g['triangles'].astype(int)
        G = Ground(run)
        cen = V[T].mean(1)
        T = T[cen[:, 2] - G.z(cen[:, 0], cen[:, 1]) <= MAX_ABOVE_M]
        views = _views(run)
        centres = np.array([np.array(v['frame']['world_from_cv'], float)[:3, 3] for v in views])
        if not len(T) or not len(views):
            raise TextureError('no ground faces or no keyframe photos')
        tiles, origin = tiles_of(V, T, centres)
        n = int(round(TILE_M / TEXEL_M))
        Z, TID, corners, spans, xyz, tri = {}, {}, {}, {}, [], []
        base = 0
        for key in sorted(tiles):
            corner = origin + np.array(key) * TILE_M
            z, tid = rasterise(V, T, tiles[key], corner)
            has = tid >= 0
            if not has.any():
                continue
            rr, cc = np.nonzero(has)
            Z[key], TID[key], corners[key] = z, tid, corner
            xyz.append(np.c_[corner[0] + (cc + 0.5) * TEXEL_M, corner[1] + (rr + 0.5) * TEXEL_M, z[rr, cc]])
            tri.append(tid[rr, cc])
            spans[key] = (base, base + len(rr))
            base += len(rr)
        xyz, tri = np.concatenate(xyz), np.concatenate(tri)
        log('materials', 'ground_texture_surface', tiles=len(Z), texels=int(len(xyz)), triangles=int(len(T)))
        static = np.load(run / 'derived/geometry/static_fused_v001.npz')['points'].astype(float)
        h = static[:, 2] - G.z(static[:, 0], static[:, 1])
        occ = static[(h > OCCLUDER_MIN_M) & (h < 40)]
        if len(occ) > 800000:
            occ = occ[np.random.default_rng(0).choice(len(occ), 800000, replace=False)]
        still, moving, still_vehicles = _boxes(run)
        _G.update(run=run, views=views, corners=corners, span=spans, xyz=xyz, occluders=occ, still=still, moving=moving, gain=gain,
                  road_z=G.z(xyz[:, 0], xyz[:, 1]))
        for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ[var] = '1'
        cv2.setNumThreads(1)
        samples = {}
        with get_context('fork').Pool(max(1, int(workers))) as pool:
            for k, res in pool.imap_unordered(_sample, range(len(views)), chunksize=1):
                if res is not None:
                    samples[k] = res
        cv2.setNumThreads(0)
        t_sample = time.time() - t0
        mean, ws, w1, vr, vs, gains, nviews = blend(samples, len(xyz), lambda m: tile_median(m, spans, TID))
        seen = ws > 0
        # light
        shadow_pred, shadow_info = shadow_prediction(run, sun, xyz[:, :2], still_vehicles)
        light = mc.Light(sun)
        nrm = np.cross(V[T[tri, 1]] - V[T[tri, 0]], V[T[tri, 2]] - V[T[tri, 0]])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        nrm[nrm[:, 2] < 0] *= -1
        level = np.array([[0, 0, 1.0]])
        ratio = float(light.factor(level, True)[0] / max(light.factor(level, False)[0], 1e-6))
        lum = ps.luminance(mean)
        shadow = np.zeros(len(xyz), bool)
        lit_level = np.zeros(len(xyz), np.float32)
        # are the predicted shadows dark in the photos at all? (an overcast day: no; darker asphalt inside them is not shadow)
        sp, lp = seen & shadow_pred, seen & ~shadow_pred
        contrast = float(np.median(lum[lp]) / max(np.median(lum[sp]), 1e-6)) if sp.sum() > 1000 and lp.sum() > 1000 else None
        shadow_info.update(seen_contrast_lit_over_predicted=None if contrast is None else round(contrast, 3),
                           removed=bool(contrast is not None and contrast >= MIN_SHADOW_CONTRAST))
        if not shadow_info['removed']:
            shadow_pred = np.zeros(len(xyz), bool)
        rad = int(round(SHADOW_MARGIN_M / TEXEL_M))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
        sig = LIT_WINDOW_M / TEXEL_M / COARSE
        for key, (a, b) in spans.items():
            tid = TID[key]
            rr, cc = np.nonzero(tid >= 0)
            pm = np.zeros(tid.shape, np.uint8)
            pm[rr, cc] = shadow_pred[a:b]
            near = cv2.dilate(pm, ker).astype(bool)[rr, cc]
            L = np.zeros(tid.shape, np.float32)
            litm = np.zeros(tid.shape, np.float32)
            sel = seen[a:b] & ~shadow_pred[a:b]
            L[rr[sel], cc[sel]] = lum[a:b][sel]
            litm[rr[sel], cc[sel]] = 1
            small = (n // COARSE, n // COARSE)
            Ls = cv2.resize(L, small, interpolation=cv2.INTER_AREA)
            ms = cv2.resize(litm, small, interpolation=cv2.INTER_AREA)
            lvl = cv2.GaussianBlur(Ls, (0, 0), sig) / np.maximum(cv2.GaussianBlur(ms, (0, 0), sig), 1e-6)
            lvl = cv2.resize(lvl, (n, n), interpolation=cv2.INTER_LINEAR)[rr, cc]
            cut = lvl / math.sqrt(max(ratio, 1.0))
            lit_level[a:b] = lvl
            Lall = np.zeros(tid.shape, np.float32)
            sm = np.zeros(tid.shape, np.float32)
            Lall[rr, cc] = np.where(seen[a:b], lum[a:b], 0)
            sm[rr, cc] = seen[a:b]
            sg = SHADOW_SMOOTH_M / TEXEL_M
            Ls = (cv2.GaussianBlur(Lall, (0, 0), sg) / np.maximum(cv2.GaussianBlur(sm, (0, 0), sg), 1e-6))[rr, cc]
            dark = np.zeros(tid.shape, np.uint8)
            dark[rr, cc] = near & seen[a:b] & (Ls < cut) & (lvl > 0)
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            shadow[a:b] = dark[rr, cc].astype(bool) & seen[a:b]
        fac = np.where(shadow, light.factor(nrm, False), light.factor(nrm, True)) if len(xyz) else np.zeros(0)
        albedo = mean / np.maximum(fac, 1e-3)[:, None]
        # a shadow texel is raised at most to the lit ground around it (on the light's scale): a darker patch inside a
        # predicted shadow becomes as light as its surroundings, never a light blob
        lit_fac = light.factor(nrm, True)
        cap = lit_level / np.maximum(lit_fac, 1e-3)
        la = ps.luminance(albedo)
        over = shadow & (cap > 0) & (la > cap)
        albedo[over] *= (cap[over] / np.maximum(la[over], 1e-6))[:, None]
        shadow_info['capped_share'] = round(float(over.sum() / max(shadow.sum(), 1)), 3)
        albedo = np.clip(albedo, 0, 1)
        # holes and fade on a coarse mosaic of every tile
        keys = sorted(spans)
        I0, J0 = min(k[0] for k in keys), min(k[1] for k in keys)
        I1, J1 = max(k[0] for k in keys), max(k[1] for k in keys)
        cn = n // COARSE
        mos = np.zeros(((J1 - J0 + 1) * cn, (I1 - I0 + 1) * cn, 3), np.float32)
        mval = np.zeros(mos.shape[:2], np.float32)
        mgnd = np.zeros(mos.shape[:2], np.float32)
        tex = {}
        for key, (a, b) in spans.items():
            tid = TID[key]
            rr, cc = np.nonzero(tid >= 0)
            img = np.zeros((n, n, 3), np.float32)
            val = np.zeros((n, n), np.float32)
            gnd = (tid >= 0).astype(np.float32)
            img[rr, cc] = albedo[a:b]
            val[rr, cc] = seen[a:b]
            tex[key] = (img, val, gnd)
            r0, c0 = (key[1] - J0) * cn, (key[0] - I0) * cn
            vs_ = cv2.resize(val, (cn, cn), interpolation=cv2.INTER_AREA)
            mos[r0:r0 + cn, c0:c0 + cn] = cv2.resize(img * val[..., None], (cn, cn), interpolation=cv2.INTER_AREA) / np.maximum(vs_, 1e-6)[..., None]
            mval[r0:r0 + cn, c0:c0 + cn] = vs_
            mgnd[r0:r0 + cn, c0:c0 + cn] = cv2.resize(gnd, (cn, cn), interpolation=cv2.INTER_AREA)
        good = mval >= 0.5
        dist = cv2.distanceTransform((~good).astype(np.uint8), cv2.DIST_L2, 5) * TEXEL_M * COARSE
        srgb = (_srgb(mos) * 255).clip(0, 255).astype(np.uint8)
        hole = (~good).astype(np.uint8)  # every cell without seen ground is unknown: only seen ground fills
        filled = cv2.inpaint(srgb, hole, 5, cv2.INPAINT_TELEA) if hole.any() and good.any() else srgb
        filled = cv2.GaussianBlur(filled, (0, 0), 1.0)
        alpha_c = np.clip(1 - (dist - FILL_M) / FADE_M, 0, 1).astype(np.float32)
        # the asphalt's grain for filled texels: a seen road patch less its blur, mirrored and tiled
        grain = None
        road_like = vr > vs
        best = None
        for key, (a, b) in spans.items():
            img, val, _ = tex[key]
            m = np.zeros((n, n), bool)
            rr, cc = np.nonzero(TID[key] >= 0)
            m[rr, cc] = seen[a:b] & road_like[a:b] & ~shadow[a:b]
            for r0 in range(0, n - 256 + 1, 128):
                for c0 in range(0, n - 256 + 1, 128):
                    if m[r0:r0 + 256, c0:c0 + 256].all():
                        patch = _srgb(img[r0:r0 + 256, c0:c0 + 256])
                        hf = patch - cv2.GaussianBlur(patch, (0, 0), 4)
                        sd = float(hf.std())
                        if best is None or sd < best[0]:
                            best = (sd, hf)
        if best is not None:
            hf = best[1]
            hf = np.concatenate([hf, hf[:, ::-1]], 1)
            grain = np.concatenate([hf, hf[::-1]], 0)
        tile_dir.mkdir(parents=True)
        rows = []
        stats = {'ground': 0, 'seen': 0, 'filled': 0}
        for key in keys:
            img, val, gnd = tex[key]
            r0, c0 = (key[1] - J0) * cn, (key[0] - I0) * cn
            fill = cv2.resize(filled[r0:r0 + cn, c0:c0 + cn].astype(np.float32) / 255, (n, n), interpolation=cv2.INTER_CUBIC)
            if grain is not None:
                fill = fill + GRAIN * np.tile(grain, (n // grain.shape[0] + 1, n // grain.shape[1] + 1, 1))[:n, :n]
            al_fill = cv2.resize(alpha_c[r0:r0 + cn, c0:c0 + cn], (n, n), interpolation=cv2.INTER_LINEAR)
            soft = np.clip((cv2.GaussianBlur(val, (0, 0), 3) - 0.5) * 2, 0, 1) * val
            rgb = _srgb(img) * soft[..., None] + np.clip(fill, 0, 1) * (1 - soft[..., None])
            alpha = np.where(val > 0, 1.0, al_fill) * gnd
            stats['ground'] += int(gnd.sum())
            stats['seen'] += int(val.sum())
            stats['filled'] += int(((val == 0) & (alpha > 0.5) & (gnd > 0)).sum())
            rgba = np.dstack([rgb, alpha]).clip(0, 1)
            name = f'tile_{key[0]}_{key[1]}'
            from PIL import Image
            Image.fromarray((rgba[::-1] * 255 + 0.5).astype(np.uint8), 'RGBA').save(tile_dir / f'{name}.png', optimize=False)
            zr = Z[key].reshape(n // REDUCE, REDUCE, n // REDUCE, REDUCE)
            with np.errstate(invalid='ignore', all='ignore'):
                zred = np.nanmean(np.where(np.isfinite(zr), zr, np.nan), axis=(1, 3)).astype(np.float32)
            ared = (alpha.reshape(n // REDUCE, REDUCE, n // REDUCE, REDUCE).mean(axis=(1, 3)) * 255 + 0.5).astype(np.uint8)
            nv = np.zeros((n, n), np.uint8)
            rr_, cc_ = np.nonzero(TID[key] >= 0)
            nv[rr_, cc_] = np.minimum(nviews[spans[key][0]:spans[key][1]], 255)
            sh = np.zeros((n, n), np.uint8)
            sh[rr_, cc_] = shadow_pred[spans[key][0]:spans[key][1]] + shadow[spans[key][0]:spans[key][1]].astype(np.uint8)
            sred = (val.reshape(n // REDUCE, REDUCE, n // REDUCE, REDUCE).mean(axis=(1, 3)) * 255 + 0.5).astype(np.uint8)
            np.savez_compressed(tile_dir / f'{name}.npz', z=zred, alpha=ared, seen=sred, reduce=np.array(REDUCE), views=nv, shadow=sh)
            rows.append({'i': key[0], 'j': key[1], 'image': f'{name}.png', 'grid': f'{name}.npz',
                         'seen_share': round(float(val.sum() / max(gnd.sum(), 1)), 3)})
        # the photos' curbs against the built ones
        edges = edge_check(run, g.get('street_spec'), xyz, spans, TID, corners, vr, vs)
        report = {'producer': PRODUCER, 'ground_surface': ground_rel, 'ground_hash': g['ground_hash'],
                  'street_spec': g.get('street_spec'), 'sun': sun_rel, 'gains': gains_rel, 'tile_m': TILE_M, 'texel_m': TEXEL_M,
                  'origin_xy': [float(origin[0]), float(origin[1])], 'tile_dir': str(tile_dir.relative_to(run)), 'tiles': rows,
                  'views': {'keyframe_photos': len(views), 'used': len(samples)},
                  'texels': {k: v for k, v in stats.items()},
                  'seen_share': round(stats['seen'] / max(stats['ground'], 1), 3),
                  'light': {'shadow': shadow_info, 'light_ratio_lit_over_shadow': round(ratio, 3),
                            'predicted_shadow_share': round(float(shadow_pred[seen].mean()) if seen.any() else 0.0, 3),
                            'shadow_share': round(float(shadow[seen].mean()) if seen.any() else 0.0, 3)},
                  'view_gains': {'median': np.median(np.array(list(gains.values())), 0).round(3).tolist() if gains else None},
                  'edges': edges,
                  'seconds': {'sampling': round(t_sample, 1), 'total': None}}
        review_sheet(run, sheet, keys, tex, I0, J0, n, origin, edges, centres)
        report['review_sheet'] = sheet.name
        report['seconds']['total'] = round(time.time() - t0, 1)
        write_new_json(out, report)
        summary = {'out': out_rel, 'tiles': len(rows), 'seen_share': report['seen_share'], 'views_used': len(samples),
                   'shadow_share': report['light']['shadow_share'], 'edges': edges.get('summary'), 'review_sheet': report['review_sheet'],
                   'seconds': report['seconds']['total']}
        log('materials', 'ground_texture_complete', **summary)
        return summary
    except Exception as e:
        log('materials', 'ground_texture_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def _texel_lookup(xy, spans, TID, corners):
    """Global texel index of world points (-1: no ground texel there)."""
    out = np.full(len(xy), -1, np.int64)
    n = int(round(TILE_M / TEXEL_M))
    for key, corner in corners.items():
        c = np.floor((xy[:, 0] - corner[0]) / TEXEL_M).astype(int)
        r = np.floor((xy[:, 1] - corner[1]) / TEXEL_M).astype(int)
        m = (c >= 0) & (c < n) & (r >= 0) & (r < n)
        if not m.any():
            continue
        tid = TID[key]
        has = tid >= 0
        rank = np.cumsum(has.ravel()) - 1
        flat = r[m] * n + c[m]
        okk = has.ravel()[flat]
        idx = np.where(okk, spans[key][0] + rank[flat], -1)
        out[np.flatnonzero(m)] = idx
    return out


def edge_check(run, street_rel, xyz, spans, TID, corners, vr, vs):
    """The photos' road-sidewalk edge across every sidewalk strip of the build's street spec."""
    from toolkit import sidewalk_strips as sws
    if not street_rel:
        return {'summary': 'no street spec in the ground export: edges not checked', 'strips': []}
    spec = json.loads((pathlib.Path(run) / street_rel).read_text())
    strips = sws.from_spec(spec)
    if not strips:
        return {'summary': 'no sidewalk strips', 'strips': []}
    if not (vs > 0).any():
        return {'summary': 'no sidewalk masks in the photos (astra segment --prompts sidewalk): edges not checked', 'strips': []}
    ts = np.arange(-EDGE_SPAN_M, EDGE_SPAN_M + 1e-6, 0.05)
    out = []
    for st in strips:
        c = np.asarray(st['curb'], float)
        seg = np.hypot(*np.diff(c, axis=0).T)
        s = np.r_[0, np.cumsum(seg)]
        if s[-1] < EDGE_STEP_M:
            continue
        ss = np.arange(0, s[-1] + 1e-6, EDGE_STEP_M)
        pts = np.c_[np.interp(ss, s, c[:, 0]), np.interp(ss, s, c[:, 1])]
        nr = np.asarray(st['normal'], float)
        nn = np.c_[np.interp(ss, s, nr[:, 0]), np.interp(ss, s, nr[:, 1])]
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        q = pts[:, None, :] + nn[:, None, :] * ts[None, :, None]
        idx = _texel_lookup(q.reshape(-1, 2), spans, TID, corners).reshape(len(ss), len(ts))
        tot = np.where(idx >= 0, vr[np.maximum(idx, 0)] + vs[np.maximum(idx, 0)], 0)
        score = np.where(tot > 0, vs[np.maximum(idx, 0)] / np.maximum(tot, 1e-30), np.nan)
        offs = np.full(len(ss), np.nan)
        for k in range(len(ss)):
            sc = score[k]
            if np.isfinite(sc).mean() < 0.6:
                continue
            road_side, walk_side = sc[ts < -0.3], sc[ts > 0.3]
            if not (np.nanmin(road_side) < 0.3 if np.isfinite(road_side).any() else False) or \
                    not (np.nanmax(walk_side) > 0.7 if np.isfinite(walk_side).any() else False):
                continue
            filled = np.interp(np.arange(len(sc)), np.flatnonzero(np.isfinite(sc)), sc[np.isfinite(sc)])
            cross = np.flatnonzero((filled[:-1] < 0.5) & (filled[1:] >= 0.5))
            if not len(cross):
                continue
            j = cross[np.argmin(np.abs(ts[cross]))]
            offs[k] = ts[j] + 0.025
        m = np.isfinite(offs)
        off_runs = []
        bad = m & (np.abs(np.nan_to_num(offs)) > EDGE_OFF_M)
        k = 0
        while k < len(ss):
            if bad[k]:
                e = k
                while e + 1 < len(ss) and bad[e + 1]:
                    e += 1
                if ss[e] - ss[k] + EDGE_STEP_M >= EDGE_MIN_RUN_M:
                    off_runs.append({'from_m': float(ss[k]), 'to_m': float(ss[e] + EDGE_STEP_M),
                                     'offset_m': round(float(np.median(offs[k:e + 1])), 2)})
                k = e + 1
            else:
                k += 1
        out.append({'strip': st['id'], 'length_m': round(float(s[-1]), 1), 'measured_m': float(m.sum() * EDGE_STEP_M),
                    'median_offset_m': round(float(np.median(offs[m])), 2) if m.any() else None,
                    'off_stretches': off_runs, 'points': [[round(float(a), 2), round(float(b), 2), None if not np.isfinite(o) else round(float(o), 2)]
                                                         for (a, b), o in zip(pts, offs)]})
    off_m = sum(r['to_m'] - r['from_m'] for x in out for r in x['off_stretches'])
    meas = sum(x['measured_m'] for x in out)
    return {'summary': f'{meas:g} m of curb measured against the photos, {off_m:g} m more than {EDGE_OFF_M} m off',
            'measured_m': meas, 'off_m': off_m, 'limit_m': EDGE_OFF_M, 'strips': out}


def review_sheet(run, path, keys, tex, I0, J0, n, origin, edges, centres, width=2400):
    """The texture from above (north up), its coverage (seen: as is; filled: lighter outline) and the curbs coloured by
    the photos' edge offset (green within the limit, red off, grey unmeasured), the camera path in blue."""
    from PIL import Image, ImageDraw
    I1, J1 = max(k[0] for k in keys), max(k[1] for k in keys)
    W_, H_ = (I1 - I0 + 1) * n, (J1 - J0 + 1) * n
    s = min(1.0, width / W_)
    w, h = max(int(W_ * s), 1), max(int(H_ * s), 1)
    canvas = Image.new('RGB', (w, h), (40, 40, 40))
    for key in keys:
        img, val, gnd = tex[key]
        rgb = (_srgb(img) * 255).clip(0, 255).astype(np.uint8)
        rgb[val == 0] = (rgb[val == 0] * 0.4 + 60).astype(np.uint8)
        rgb[gnd == 0] = 40
        tile = Image.fromarray(rgb[::-1]).resize((max(int(n * s), 1), max(int(n * s), 1)), Image.Resampling.BOX)
        canvas.paste(tile, (int((key[0] - I0) * n * s), int((J1 - key[1]) * n * s)))
    d = ImageDraw.Draw(canvas)
    x0, y1 = origin[0] + I0 * TILE_M, origin[1] + (J1 + 1) * TILE_M

    def px(x, y):
        return ((x - x0) / TEXEL_M * s, (y1 - y) / TEXEL_M * s)

    for c in centres:
        a, b = px(c[0], c[1])
        d.ellipse([a - 2, b - 2, a + 2, b + 2], fill=(60, 140, 255))
    for st in edges.get('strips', []):
        pts = st['points']
        for p0, p1 in zip(pts[:-1], pts[1:]):
            o = p0[2]
            col = (150, 150, 150) if o is None else ((60, 220, 60) if abs(o) <= edges['limit_m'] else (255, 50, 50))
            d.line([px(p0[0], p0[1]), px(p1[0], p1[1])], fill=col, width=3)
    d.rectangle([0, 0, w, 22], fill=(0, 0, 0))
    d.text((6, 4), f'ground texture from the photos (north up). {edges.get("summary", "")}. curbs: green on the photos\' edge, '
                   f'red off, grey unmeasured; blue: cameras', fill=(255, 255, 255))
    canvas.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description='The built ground\'s colour from the photos (after a build), for the recipe\'s '
                                             'ground_texture')
    ap.add_argument('--run', required=True)
    ap.add_argument('--ground', required=True, help='the build\'s ground: outputs/validation/ground_surface_<version>.npz')
    ap.add_argument('--sun', required=True, help='the recipe\'s sun file (derived/light/sun_vNNN.json)')
    ap.add_argument('--out', required=True, help='e.g. derived/materials/ground_texture_v001.json')
    ap.add_argument('--gains', help='camera gains (default: the latest derived/light/camera_gains_vNNN.json)')
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    require_project(a.run)
    try:
        print(json.dumps(ground_texture(a.run, a.ground, a.sun, a.out, a.gains, a.workers), indent=1))
    except TextureError as e:
        sys.exit(f'astra ground-texture: {e}')


if __name__ == '__main__':
    main()
