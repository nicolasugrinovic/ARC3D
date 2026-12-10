"""curbs: smooth curb lines from the photos and the LiDAR, written as sidewalk strips (feature curb_curves).

    astra curbs --run RUN_DIR --out derived/static/curbs_v001.json [--every 4] [--cameras ...] [--frames 0 4 8]
                [--no-grass]
    astra curbs --run RUN_DIR --out derived/static/curbs_v002.json --pick CAMERA FRAME u,v u,v ... [--width 2.5]
                [--side left|right] [--radius 0]

In every --every-th keyframe photo of every camera (default 4), SAM3's "sidewalk" and "median" masks (raised ground),
outdoor3D's road mask and SAM3's "grass" mask (astra segment: computed once, then reused; GPU) are projected onto the
ground the LiDAR measured (toolkit.sidewalks.Surface) within RANGE_M of the camera; object masks are neither. Each photo
votes once per CELL_M x CELL_M cell of the ground in world x, y (any direction, not stations along one street axis). A
cell is raised, road or grass with MIN_VIEWS votes or more, at least SHARE of them for that label.
The curbs: where raised ground meets road (the zero line of the smoothed raised-minus-road field, where both are within
NEAR_M), each point moved along the line's normal to the LiDAR's curb step within SNAP_M (the 30 % height of the fused
static LiDAR per cell rising by STEP_M to RISE_MAX_M across 2 x PROBE_M) where there is one; then a smoothing spline per
curb (FIT_SIGMA_M per point; LiDAR-snapped points count double), so a curb follows the street's bends and corners
without steps. Curbs shorter than MIN_LEN_M are dropped; a curb whose sidewalk another, longer one already covers (a
median's second edge) is merged into it. Its width: along the normal over the raised cells (two unknown cells bridged)
up to MAX_WIDTH_M, stopping at an annotated parked vehicle's box, then smoothed; its curb height: the median LiDAR rise (else the street style's).
Writes the JSON (summary, `strips` ready for the street spec's road.sidewalk_strips, the dropped curbs), an .npz beside
it (the label grid: name it as the street spec's `ground_labels`; votes, LiDAR heights), a .png top view (raised amber,
road grey, grass green; curbs black, outer edges blue) and a _review.jpg sheet of photos with the curbs drawn (curb
yellow, outer edge cyan); never overwrites; logs.

--pick: one curb from pixels on its foot (where it meets the road) in one photo (full-resolution u,v): each pixel's ray
meets the measured ground; two points give a line, more a smoothing spline. The sidewalk lies on the side away from the
camera unless --side says otherwise; --width (default from the newest curbs grid, else 2.5 m, assumed).
"""
import argparse
import json
import math
import pathlib
import re

import numpy as np

from toolkit import photo_stats as ps
from toolkit import sidewalks as tk_sidewalks
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.curbs'
FEATURE = 'curb_curves'
RAISED, ROAD, GRASS = ('sidewalk', 'median'), ('road',), ('grass',)
LABELS = {0: 'unknown', 1: 'raised', 2: 'road', 3: 'grass'}
CELL_M, RANGE_M = 0.25, 15.0
MIN_VIEWS, SHARE = 1, 0.6
PARKED_MARGIN_M = 0.3  # a sidewalk ends this far before a parked vehicle's box
SPLIT_RADIUS_M = 2.5  # a curb bending tighter is cut there (the hook where a raised area ends)
LABEL_SMOOTH_M = 0.5  # the ground weights' smoothing
LIDAR_RAISED_M, LIDAR_FLAT_M = (0.07, 0.40), 0.04  # above the road model: raised ground, flat road
LIDAR_REACH_M = 30.0  # the grid covers the near-ground LiDAR this far from the ego path
SMOOTH_M, NEAR_M = 0.5, 1.0
SNAP_M, PROBE_M, STEP_M, RISE_MAX_M = 1.0, 0.5, 0.06, 0.35
LIDAR_DZ_M = 0.6
FAR_FEATURE, FAR_LABELS_FEATURE = 'far_curbs', 'far_ground_labels'
FAR_M = 100.0  # far photo pixels vote on the ground labels this far (far_ground_labels)
FAR_MIN_BLOB_CELLS = 64  # far grass: patches under 4 m2 left out
FAR_SPREAD_CELLS = 1.0  # ... each vote spread over a Gaussian of this many cells (far pixels land in sparse rows)
COARSE_CELLS_M = ((0.5, 3), (1.0, 3), (2.0, 4))  # sparse LiDAR: empty cells filled from these (far_curbs)
COARSE_SPREAD_M = 0.05  # ... only where the coarse cell is one surface (its 30-70 % heights this close)
LOCAL_ROAD_M = 4.0  # a continued curb's LiDAR step: either side within this of the line (far_curbs)
REG_TOL_M, REG_MIN_SEG_M, REG_CORNER_M, REG_RADIUS_M = 0.4, 4.0, 4.0, (2.0, 40.0)  # straight unless strong evidence
REG_TOL_EXT_M = 1.0  # ... looser on the extensions' points (photos, sparse LiDAR): a bend there needs more
DRIVE_CLEAR_M = 1.2  # no curb this close to the drive or its extension ahead and behind (far_curbs)
FIT_SIGMA_M, OUT_STEP_M, MIN_LEN_M = 0.15, 1.0, 4.0
MAX_WIDTH_M, DEFAULT_WIDTH_M, WIDTH_RUN_M, WIDTH_SPREAD = 5.0, 2.5, 10.0, 0.35
CURB_RANGE_M = (0.08, 0.25)
MERGE_SHARE = 0.6


class CurbsError(RuntimeError):
    pass


# ---------- the label grid ----------

def vote_weight(d):
    """A photo pixel's vote by its distance on the ground: full to RANGE_M, a quarter at 60 m, a tenth at FAR_M."""
    w = np.where(d <= RANGE_M, 1.0, 1.0 - 0.75 * (d - RANGE_M) / (60.0 - RANGE_M))
    w = np.where(d > 60.0, 0.25 - 0.15 * (d - 60.0) / (FAR_M - 60.0), w)
    return np.clip(w, 0.1, 1.0)


def _votes(run, views, surface, far=False):
    """Per view the cells it saw raised, road and grass within RANGE_M (integer x, y indices at CELL_M); with `far`,
    also per view and label the cells up to FAR_M with their vote weight (the highest per cell)."""
    out, wout = [], []
    for cam, frame, step in views:
        masks = {k: ps.mask(run, cam, step, p) for k, p in (('raised', RAISED), ('road', ROAD), ('grass', GRASS))}
        shape = next((m.shape for m in masks.values() if m is not None), None)
        if shape is None:
            continue
        blocked = ps.mask(run, cam, step, ps.OBJECTS)
        blocked = blocked if blocked is not None else np.zeros(shape, bool)
        raised = masks['raised'] & ~blocked if masks['raised'] is not None else np.zeros(shape, bool)
        grass = masks['grass'] & ~blocked & ~raised if masks['grass'] is not None else np.zeros(shape, bool)
        road = masks['road'] & ~blocked & ~raised & ~grass if masks['road'] is not None else np.zeros(shape, bool)
        d, o = ps.rays(frame, shape)
        cells, wcells = {}, {}
        for name, m in (('raised', raised), ('road', road), ('grass', grass)):
            dm = d[m]
            p, ok = surface.hit(o, dm, RANGE_M)
            cells[name] = np.unique(np.floor(p[ok, :2] / CELL_M).astype(int), axis=0).reshape(-1, 2)
            if far:
                p2, ok2 = surface.hit(o, dm[~ok], FAR_M)  # the rest, further out
                pts = np.concatenate([p[ok], p2[ok2]])
                if len(pts):
                    dist = np.hypot(pts[:, 0] - o[0], pts[:, 1] - o[1])
                    c = np.floor(pts[:, :2] / CELL_M).astype(np.int64)
                    w = vote_weight(dist)
                    key = c[:, 0] * 4000037 + c[:, 1]
                    order = np.lexsort((-w, key))
                    key, c, w = key[order], c[order], w[order]
                    first = np.r_[True, key[1:] != key[:-1]]
                    wcells[name] = (c[first].astype(int), w[first])
                else:
                    wcells[name] = (np.zeros((0, 2), int), np.zeros(0))
        out.append((f'{cam}/{frame["index"]:03d}', cells))
        wout.append(wcells)
    return (out, wout) if far else out


def weighted_labels(raised, road, grass, min_weight=0.2):
    """Labels from weighted votes (far_ground_labels): 0 unknown, 1 raised, 2 road, 3 grass."""
    tot = raised + road + grass
    lab = np.zeros(raised.shape, np.uint8)
    for value, v in ((1, raised), (2, road), (3, grass)):
        lab[(tot >= min_weight) & (v >= SHARE * tot)] = value
    return lab


def labels(raised, road, grass):
    """0 unknown, 1 raised, 2 road, 3 grass."""
    tot = raised + road + grass
    lab = np.zeros(raised.shape, np.uint8)
    for value, v in ((1, raised), (2, road), (3, grass)):
        lab[(v >= MIN_VIEWS) & (v >= SHARE * tot)] = value
    return lab


def _percentile_grid(xy, dz, lo_m, cell, shape, min_points, max_spread=None):
    """Per cell of `cell` metres (from lo_m) the 30 % height of the points (NaN under min_points; with max_spread, NaN
    where the 70 % and 30 % heights differ more: a cell that mixes road and sidewalk)."""
    ij = np.floor((xy - lo_m) / cell).astype(int)
    keep = (ij >= 0).all(1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    g, z = ij[keep, 0] * shape[1] + ij[keep, 1], dz[keep]
    order = np.lexsort((z, g))
    g, z = g[order], z[order]
    cells, start, count = np.unique(g, return_index=True, return_counts=True)
    out = np.full(shape[0] * shape[1], np.nan)
    ok = count >= min_points
    out[cells[ok]] = z[start[ok] + ((count[ok] - 1) * 0.3).astype(int)]
    if max_spread is not None:
        spread = z[start + ((count - 1) * 0.7).astype(int)] - z[start + ((count - 1) * 0.3).astype(int)]
        out[cells[ok & (spread > max_spread)]] = np.nan
    return out.reshape(shape)


def _lidar_dz(run, ground, lo, shape, coarse=False):
    """Per cell the 30 % height of the fused static LiDAR above the ground model (NaN under 3 points), gaps of one or
    two cells filled (normalised Gaussian). With `coarse` (far_curbs): cells still empty where the
    LiDAR thins out (beyond about 10 m from the drive) take the value of the 0.5, 1 or 2 m cell around them."""
    from scipy.ndimage import gaussian_filter
    xyz = np.load(pathlib.Path(run) / 'derived/geometry/static_fused_v001.npz')['points']
    dz = xyz[:, 2] - ground.z(xyz[:, 0], xyz[:, 1])
    keep = np.abs(dz) < LIDAR_DZ_M
    xy, dz = xyz[keep, :2], dz[keep]
    lo_m = np.asarray(lo, float) * CELL_M
    out = _percentile_grid(xy, dz, lo_m, CELL_M, shape, 3)
    m = ~np.isnan(out)
    w = gaussian_filter(m.astype(float), 1.0)
    fill = gaussian_filter(np.where(m, out, 0.0), 1.0) / np.maximum(w, 1e-9)
    out = np.where(m, out, np.where(w > 0.2, fill, np.nan))
    if coarse:  # far_curbs: a second grid for continuing curbs where the LiDAR thins out
        far = out.copy()
        I, J = np.indices(shape)
        for cell, k in COARSE_CELLS_M:
            f = int(round(cell / CELL_M))
            cs = (shape[0] // f + 1, shape[1] // f + 1)
            g = _percentile_grid(xy, dz, lo_m, cell, cs, k, max_spread=COARSE_SPREAD_M)
            far = np.where(np.isnan(far), g[I // f, J // f], far)
        return out, far
    return out


def _lidar_bounds(run, ground, lo, hi):
    """The grid's cell bounds: the votes' and the near-ground LiDAR's within LIDAR_REACH_M of the ego path."""
    from scipy.spatial import cKDTree
    w = json.loads((pathlib.Path(run) / 'derived/geometry/world_v001.json').read_text())
    ego = np.asarray(w.get('ego_path_local') or [], float)
    if not len(ego):
        return lo, hi
    xyz = np.load(pathlib.Path(run) / 'derived/geometry/static_fused_v001.npz')['points']
    xyz = xyz[np.abs(xyz[:, 2] - ground.z(xyz[:, 0], xyz[:, 1])) < LIDAR_DZ_M]
    if feature_enabled(FAR_FEATURE, run):  # the drive extended 45 m behind and 60 m ahead
        from toolkit.street_candidates import drive_corridor
        dense = drive_corridor(w)
    else:
        dense = np.concatenate([np.linspace(a, b, max(2, int(np.hypot(*(b - a)[:2]) / 2) + 1)) for a, b in zip(ego[:-1, :2], ego[1:, :2])])
    d, _ = cKDTree(dense).query(xyz[:, :2])
    near = xyz[d <= LIDAR_REACH_M, :2]
    if not len(near):
        return lo, hi
    c = np.floor(near / CELL_M).astype(int)
    return np.minimum(lo, c.min(0) - 4), np.maximum(hi, c.max(0) + 5)


def vehicle_cells(run, lo, shape):
    """Cells under the annotated vehicles that stand still (parked or stopped: every box of an instance within 1 m of
    its first): a sidewalk's width stops there, cars do not park on sidewalks."""
    p = pathlib.Path(run) / 'derived/geometry/annotations_v001.json'
    out = np.zeros(shape, bool)
    if not p.is_file():
        return out
    boxes = {}
    for a in json.loads(p.read_text()).get('annotations', []):
        if a.get('category', '').startswith('vehicle'):
            boxes.setdefault(a['instance_token'], []).append(a)
    for aa in boxes.values():
        c = np.array([a['translation_local'][:2] for a in aa])
        if np.hypot(*(c - c[0]).T).max() > 1.0:
            continue
        a = aa[0]
        w, l = a['size_wlh'][0], a['size_wlh'][1]
        qw, qx, qy, qz = a['rotation_wxyz']
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        u, v = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
        g = np.stack(np.meshgrid(np.linspace(-l / 2, l / 2, int(l / (CELL_M / 2)) + 2),
                                 np.linspace(-w / 2, w / 2, int(w / (CELL_M / 2)) + 2), indexing='ij'), -1).reshape(-1, 2)
        xy = c[0] + g[:, :1] * u + g[:, 1:] * v
        ij = np.floor(xy / CELL_M).astype(int) - lo
        ok = (ij >= 0).all(1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
        out[ij[ok, 0], ij[ok, 1]] = True
    return out


def _sample(grid, lo, xy, order=1):
    """Grid values at world points (bilinear; NaN outside or near NaN)."""
    from scipy.ndimage import map_coordinates
    ij = xy / CELL_M - lo - 0.5
    return map_coordinates(grid, [ij[:, 0], ij[:, 1]], order=order, mode='constant', cval=np.nan)


def ground_weights(lab, lab_far=None):
    """The ground's concrete and grass weights for the build (feature ground_labels): the photos' raised and grass cells,
    eroded by one cell (a label edge a little off must not paint the road) and smoothed over LABEL_SMOOTH_M, so their
    borders follow the photos, not the ground mesh's triangles. Asphalt elsewhere."""
    from scipy.ndimage import binary_erosion, gaussian_filter
    out = []
    for v in (1, 3):
        m = binary_erosion(lab == v, iterations=1)
        if lab_far is not None and v == 3:  # far grass, its small blobs left out; far sidewalks come
            # from the regularized strips only (no erratic patches)
            from scipy.ndimage import label as cc
            far = (lab == 0) & (lab_far == v)
            comp, n = cc(far)
            if n:
                size = np.bincount(comp.ravel())
                far &= size[comp] >= FAR_MIN_BLOB_CELLS
            m |= far
        out.append(np.clip(gaussian_filter(m.astype(float), LABEL_SMOOTH_M / CELL_M) * 1.6 - 0.3, 0, 1))
    return out


def _grass_colour(run, views):
    """The median linear RGB of the photos' grass pixels (None without any)."""
    px = []
    for cam, frame, step in views:
        m = ps.mask(run, cam, step, GRASS)
        if m is None or not m.any():
            continue
        img = ps.photo(run, frame)
        if img.shape[:2] == m.shape:
            px.append(img[m])
    if not px:
        return None
    return np.median(np.concatenate(px), 0)


# ---------- the curbs ----------

def classes(lab, dz):
    """Per cell 1 raised ground, 2 road, 0 neither or unknown: the LiDAR's height above the road model (raised within
    LIDAR_RAISED_M, flat under LIDAR_FLAT_M) where the photos do not contradict it, else the photos' label."""
    finite = np.isfinite(dz)
    lid_raised = finite & (np.nan_to_num(dz) >= LIDAR_RAISED_M[0]) & (np.nan_to_num(dz) <= LIDAR_RAISED_M[1])
    lid_flat = finite & (np.nan_to_num(dz) < LIDAR_FLAT_M)
    raised = (lid_raised & (lab != 2)) | ((lab == 1) & ~lid_flat) | ((lab == 3) & lid_raised)
    road = ((lid_flat & (lab != 1) & (lab != 3)) | ((lab == 2) & ~lid_raised)) & ~raised
    cls = np.zeros(lab.shape, np.uint8)
    cls[raised] = 1
    cls[road] = 2
    return cls


def _contours(cls):
    """Zero lines of the smoothed raised-minus-road field where both are near: [(n, 2) cell coordinates], the field."""
    import contourpy
    from scipy.ndimage import gaussian_filter
    sig = SMOOTH_M / CELL_M
    r = gaussian_filter((cls == 1).astype(float), sig)
    q = gaussian_filter((cls == 2).astype(float), sig)
    near = gaussian_filter((cls == 1).astype(float), NEAR_M / CELL_M) > 0.05
    near &= gaussian_filter((cls == 2).astype(float), NEAR_M / CELL_M) > 0.05
    field = np.ma.masked_array(r - q, mask=~near)
    gen = contourpy.contour_generator(z=field, name='serial', line_type='Separate')
    return [ln for ln in gen.lines(0.0) if len(ln) >= 4], r - q


def _snap(pts, normals, dz, lo):
    """Each point moved along its normal (towards the raised side) to the strongest LiDAR curb step within SNAP_M:
    (points, rises (NaN where none))."""
    us = np.arange(-SNAP_M, SNAP_M + 1e-9, CELL_M / 2)
    probe = np.linspace(PROBE_M / 2, PROBE_M, 3)
    out, rises = pts.copy(), np.full(len(pts), np.nan)
    for k, (p, n) in enumerate(zip(pts, normals)):
        c = p + us[:, None] * n
        hi = np.nanmean(np.stack([_sample(dz, lo, c + d * n) for d in probe]), 0)
        lw = np.nanmean(np.stack([_sample(dz, lo, c - d * n) for d in probe]), 0)
        rise = hi - lw
        ok = np.isfinite(rise) & (rise >= STEP_M) & (rise <= RISE_MAX_M)
        if ok.any():
            best = int(np.nanargmax(np.where(ok, rise, -np.inf)))
            out[k], rises[k] = c[best], rise[best]
    return out, rises


def _arclen(p):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]


def _smooth(p, w):
    """A smoothing spline through the points (arc length parameter, sigma FIT_SIGMA_M / sqrt(weight)), every OUT_STEP_M."""
    from scipy.interpolate import UnivariateSpline
    s = _arclen(p)
    keep = np.r_[True, np.diff(s) > 1e-6]
    p, w, s = p[keep], w[keep], s[keep]
    if len(p) < 5:
        return p
    ws = np.sqrt(w) / FIT_SIGMA_M
    fx = UnivariateSpline(s, p[:, 0], w=ws, s=len(p))
    fy = UnivariateSpline(s, p[:, 1], w=ws, s=len(p))
    u = np.linspace(0, s[-1], max(2, int(math.ceil(s[-1] / OUT_STEP_M)) + 1))
    return np.c_[fx(u), fy(u)]


def _normals(p):
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    return np.c_[-t[:, 1], t[:, 0]]  # left


def _widths(curb, n, lab, lo):
    """Per curb point the sidewalk's width along n over raised cells (two unknown cells bridged): (widths, closed),
    closed where the run ended on a known other label."""
    steps = np.arange(CELL_M / 2, MAX_WIDTH_M + 1e-9, CELL_M / 2)
    out, closed = np.full(len(curb), np.nan), np.zeros(len(curb), bool)
    for k, (p, nn) in enumerate(zip(curb, n)):
        ij = np.floor((p + steps[:, None] * nn) / CELL_M).astype(int) - lo
        inside = (ij >= 0).all(1) & (ij[:, 0] < lab.shape[0]) & (ij[:, 1] < lab.shape[1])
        v = np.zeros(len(steps), np.uint8)
        v[inside] = lab[ij[inside, 0], ij[inside, 1]]
        gap, last = 0, None
        for i, x in enumerate(v):
            if x == 1:
                last, gap = i, 0
            elif x == 0 and gap < 4:  # two cells at half-cell steps
                gap += 1
            else:
                closed[k] = x != 0
                break
        out[k] = steps[last] + CELL_M / 2 if last is not None else np.nan
    return out, closed


def _room(curb, n, parked, lo):
    """Per curb point how far along n the first parked vehicle's cell lies (MAX_WIDTH_M where none)."""
    steps = np.arange(CELL_M / 2, MAX_WIDTH_M + 1e-9, CELL_M / 2)
    out = np.full(len(curb), MAX_WIDTH_M)
    for k, (p, nn) in enumerate(zip(curb, n)):
        ij = np.floor((p + steps[:, None] * nn) / CELL_M).astype(int) - lo
        inside = (ij >= 0).all(1) & (ij[:, 0] < parked.shape[0]) & (ij[:, 1] < parked.shape[1])
        hit = np.zeros(len(steps), bool)
        hit[inside] = parked[ij[inside, 0], ij[inside, 1]]
        if hit.any():
            out[k] = steps[int(hit.argmax())]
    return out


def _running(x, half, fn):
    y = np.empty(len(x))
    for i in range(len(x)):
        seg = x[max(0, i - half):i + half + 1]
        seg = seg[np.isfinite(seg)]
        y[i] = fn(seg) if len(seg) else np.nan
    return y


def _smooth_widths(wid):
    """Widths that change slowly along the curb (a smooth outer edge): a running median over WIDTH_RUN_M, held within
    WIDTH_SPREAD of the strip's median, then a running mean over half that."""
    if not np.isfinite(wid).any():
        return np.full(len(wid), DEFAULT_WIDTH_M)
    half = int(round(WIDTH_RUN_M / 2 / OUT_STEP_M))
    w = _running(wid, half, np.median)
    w = np.where(np.isfinite(w), w, np.nanmedian(w))
    m = float(np.median(w))
    w = np.clip(w, m * (1 - WIDTH_SPREAD), m * (1 + WIDTH_SPREAD))
    w = _running(w, max(1, half // 2), np.mean)
    return np.clip(w, 0.5, MAX_WIDTH_M)


def curbs_from_grid(lab, lo, dz, curb_default, parked=None):
    """The curbs of a label grid and the LiDAR heights (`parked`: cells under parked vehicles, where a sidewalk's width
    stops): [strip dicts], [dropped curbs]."""
    cls = classes(lab, dz)
    lines, field = _contours(cls)
    found, dropped = [], []
    for ln in lines:
        p = (ln[:, ::-1] + lo + 0.5) * CELL_M  # contourpy gives (column, row) = (y, x) cell indices; cell centres -> world
        if _arclen(p)[-1] < MIN_LEN_M:
            continue
        # the raised side: the field rises towards it
        nl = _normals(p)
        g = _sample(field, lo, p + 0.25 * nl) - _sample(field, lo, p - 0.25 * nl)
        left = np.nanmean(g) > 0
        n = nl if left else -nl
        snapped, rise = _snap(p, n, dz, lo)
        w = np.where(np.isfinite(rise), 2.0, 1.0)
        for curb in _split_tight(_smooth(snapped, w)):
            if _arclen(curb)[-1] < MIN_LEN_M:
                dropped.append({'length_m': round(float(_arclen(curb)[-1]), 1),
                                'reason': f'shorter than {MIN_LEN_M} m (or a hook where a raised area ends)'})
                continue
            near = np.min(np.hypot(*(snapped[:, None, :] - curb[None, :, :]).transpose(2, 0, 1)), axis=1) <= 0.75
            found.append(_describe(curb, left, rise[near] if near.any() else rise, lab, cls, lo, curb_default, parked))
    found.sort(key=lambda s: -s['length_m'])
    return _merge(found, dropped), dropped


def _clear_of_drive(strips, drive, dropped):
    """Curbs cut where they come within DRIVE_CLEAR_M of the drive or its extension (a false curb across the road ahead,
    from sparse LiDAR); pieces under MIN_LEN_M dropped."""
    from scipy.spatial import cKDTree
    tree = cKDTree(drive)
    out = []
    for s in strips:
        xy = np.array(s['curb_xy'], float)
        ok = tree.query(xy)[0] > DRIVE_CLEAR_M
        if ok.all():
            out.append(s)
            continue
        runs = np.split(np.arange(len(xy)), np.flatnonzero(np.diff(ok.astype(int))) + 1)
        pieces = [r for r in runs if ok[r[0]] and _arclen(xy[r])[-1] >= MIN_LEN_M]
        for k, r in enumerate(pieces):
            q = dict(s, curb_xy=xy[r].round(3).tolist(), widths_m=[s['widths_m'][i] for i in r],
                     length_m=round(float(_arclen(xy[r])[-1]), 1))
            q['id'] = s['id'] if k == 0 else f'{s["id"]}_{k + 1}'
            out.append(q)
        dropped.append({'length_m': round(float(_arclen(xy)[-1]), 1), 'reason': f'{s["id"]}: {int((~ok).sum())} points within '
                        f'{DRIVE_CLEAR_M} m of the drive or its extension (across the road); kept {len(pieces)} piece(s)'})
    return out


def _dp(p, tol):
    """Douglas-Peucker: the indices of the points a polyline keeps at tolerance `tol` (one value, or one per point)."""
    tol = np.broadcast_to(np.asarray(tol, float), (len(p),))
    keep = {0, len(p) - 1}
    stack = [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = p[b] - p[a]
        L = max(np.hypot(*d), 1e-9)
        dev = np.abs((p[a + 1:b, 0] - p[a, 0]) * d[1] - (p[a + 1:b, 1] - p[a, 1]) * d[0]) / L
        over = dev - tol[a + 1:b]
        k = int(np.argmax(over))
        if over[k] > 0:
            m = a + 1 + k
            keep.add(m)
            stack += [(a, m), (m, b)]
    return sorted(keep)


def _line_fit(pts):
    """(a point on it, unit direction) of the least-squares line through points."""
    c = pts.mean(0)
    u = np.linalg.svd(pts - c)[2][0]
    return c, u / max(np.hypot(*u), 1e-9)


def _circle_radius(pts):
    """Radius of the least-squares circle through points (inf for a straight run)."""
    if len(pts) < 4:
        return np.inf
    A = np.c_[2 * pts, np.ones(len(pts))]
    b = (pts ** 2).sum(1)
    try:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return np.inf
    r2 = sol[2] + sol[0] ** 2 + sol[1] ** 2
    return float(np.sqrt(r2)) if r2 > 0 else np.inf


def regularize(xy, widths, tol=None):
    """A curb as straight lines and round corners (straight unless strong evidence):
    it bends only where its points leave a straight chord by more than REG_TOL_M (Douglas-Peucker), pieces under
    REG_MIN_SEG_M merged (`tol` per point: the photos' and coarse LiDAR's extension points REG_TOL_EXT_M); each piece the least-squares line through its points, the corners where they meet, rounded
    (corner_radius_m) by the median radius of circles fitted to the points round each bend; the width constant per
    piece (its median). (vertices, widths per vertex, corner radius)."""
    xy = np.asarray(xy, float)
    w = np.asarray(widths, float)
    s = _arclen(xy)
    if len(xy) < 3 or s[-1] < REG_MIN_SEG_M:
        return xy[[0, -1]], np.full(2, float(np.median(w))), 0.0
    idx = _dp(xy, REG_TOL_M if tol is None else tol)
    while len(idx) > 2:  # pieces too short to be measured as straight: drop the vertex that matters least
        seg = np.diff(s[idx])
        k = int(np.argmin(seg))
        if seg[k] >= REG_MIN_SEG_M:
            break
        inner = k if k > 0 else 1
        if k == len(seg) - 1:
            inner = len(idx) - 2
        del idx[inner]
    lines = [_line_fit(xy[a:b + 1]) for a, b in zip(idx[:-1], idx[1:])]
    verts = []
    (c0, u0) = lines[0]
    verts.append(c0 + u0 * ((xy[0] - c0) @ u0))
    radii = []
    for k in range(1, len(lines)):
        (ca, ua), (cb, ub) = lines[k - 1], lines[k]
        cross = ua[0] * ub[1] - ua[1] * ub[0]
        if abs(cross) < np.sin(np.radians(3)):  # nearly parallel: no corner, the joint point
            verts.append(xy[idx[k]])
            continue
        tpar = ((cb - ca)[0] * ub[1] - (cb - ca)[1] * ub[0]) / cross
        v = ca + ua * tpar
        if np.hypot(*(v - xy[idx[k]])) > 3 * REG_TOL_M + 2.0:  # a far intersection (a hairpin): keep the joint point
            v = xy[idx[k]]
        verts.append(v)
        near = np.abs(s - s[idx[k]]) <= REG_CORNER_M
        radii.append(_circle_radius(xy[near]))
    (cn, un) = lines[-1]
    verts.append(cn + un * ((xy[-1] - cn) @ un))
    verts = np.array(verts)
    seg_w = [float(np.median(w[a:b + 1])) for a, b in zip(idx[:-1], idx[1:])]
    vw = np.array([seg_w[0]] + [0.5 * (seg_w[k - 1] + seg_w[k]) for k in range(1, len(seg_w))] + [seg_w[-1]])
    finite = [r for r in radii if np.isfinite(r)]
    radius = float(np.clip(np.median(finite), REG_RADIUS_M[0], REG_RADIUS_M[1])) if finite else 0.0
    return verts, vw, radius


def _split_tight(curb):
    """The curb cut where it bends tighter than SPLIT_RADIUS_M (the hook where a raised area ends; a street corner is
    wider), those bends left out."""
    from toolkit import sidewalk_strips
    if len(curb) < 5:
        return [curb]
    h = max(1, int(round(sidewalk_strips.CURVE_M / OUT_STEP_M)))
    idx = np.arange(len(curb))
    a, b, d = curb[np.maximum(idx - h, 0)], curb, curb[np.minimum(idx + h, len(curb) - 1)]
    u, v, wv = b - a, d - b, d - a
    den = np.hypot(*u.T) * np.hypot(*v.T) * np.hypot(*wv.T)
    k = np.abs(np.where(den > 1e-9, 2 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / np.maximum(den, 1e-9), 0.0))
    ok = k < 1 / SPLIT_RADIUS_M
    pieces, start = [], None
    for i, flag in enumerate(ok):
        if flag and start is None:
            start = i
        if (not flag or i == len(ok) - 1) and start is not None:
            end = i + 1 if flag else i
            if end - start >= 2:
                pieces.append(curb[start:end])
            start = None
    return pieces


def _describe(curb, left, rise, lab, cls, lo, curb_default, parked=None):
    """One curb as a strip candidate: its widths, surface, curb height and LiDAR share."""
    n2 = _normals(curb) * (1 if left else -1)
    stops = np.where(lab == 3, 2, cls)  # a planted bed behind the sidewalk (the photos' grass) ends it
    wid, closed = _widths(curb, n2, np.where(parked, 2, stops) if parked is not None else stops, lo)
    wid = _smooth_widths(wid)
    if parked is not None:  # never under a parked vehicle, whatever the smoothing made of the width
        room = _room(curb, n2, parked, lo) - PARKED_MARGIN_M
        wid = np.minimum(wid, np.maximum(_running(room, 1, np.min), 0.5))
    # what the photos call the strip's surface (a planted verge is grass)
    st = curb[:, None, :] + n2[:, None, :] * (wid[:, None, None] * np.linspace(0.15, 0.85, 5)[None, :, None])
    ij = np.floor(st.reshape(-1, 2) / CELL_M).astype(int) - lo
    inside = (ij >= 0).all(1) & (ij[:, 0] < lab.shape[0]) & (ij[:, 1] < lab.shape[1])
    seen = lab[ij[inside, 0], ij[inside, 1]]
    seen = seen[seen > 0]
    grass = float((seen == 3).mean()) if len(seen) else 0.0
    lidar = float(np.isfinite(rise).mean())
    h = float(np.clip(np.nanmedian(rise), *CURB_RANGE_M)) if np.isfinite(rise).sum() >= 5 else curb_default
    return {'curb_xy': np.round(curb, 3).tolist(), 'side': 'left' if left else 'right',
            'widths_m': np.round(wid, 2).tolist(), 'width_m': round(float(np.median(wid)), 2),
            'curb_height_m': round(h, 3), 'surface': 'grass' if grass > 0.5 else 'concrete',
            'length_m': round(float(_arclen(curb)[-1]), 1),
            'lidar_share': round(lidar, 2), 'photo_grass_share': round(grass, 2),
            'width_closed_share': round(float(closed.mean()), 2),
            'confidence': 'lidar' if lidar >= 0.5 else 'photos'}


def _merge(found, dropped):
    """Drops a curb whose sidewalk mostly lies on a longer one's (the second edge of a median)."""
    from toolkit import sidewalk_strips
    kept = []
    for s in found:
        st = sidewalk_strips._strip('x', s['curb_xy'], s['side'], s['widths_m'], s['curb_height_m'], 0, None, 'curbs')
        mid = (st['curb'] + st['outer']) / 2
        cover = 0.0
        if kept:
            idx = sidewalk_strips.Index([k[1] for k in kept])
            cover = float((idx.query(mid) >= 0).mean())
        if cover >= MERGE_SHARE:
            dropped.append({'length_m': s['length_m'], 'reason': f'{cover:.0%} of its sidewalk on a longer strip (a median\'s '
                                                                  'other edge, or a doubled curb)'})
            continue
        kept.append((s, st))
    out = []
    for k, (s, _) in enumerate(kept):
        out.append({'id': f'curb_{k + 1:02d}', **s})
    return out


# ---------- pictures ----------

def _top_view(lab, cls, lo, strips, path):
    from PIL import Image, ImageDraw
    colours = np.array([(255, 255, 255), (230, 170, 40), (150, 150, 150), (60, 160, 60)], np.uint8)
    show = np.where(lab == 3, 3, cls)  # raised and road from the LiDAR and the photos; grass from the photos
    img = colours[show.T[::-1]]
    scale = max(1, int(1600 / max(lab.shape)))
    im = Image.fromarray(img).resize((lab.shape[0] * scale, lab.shape[1] * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    H = lab.shape[1]

    def px(xy):
        ij = xy / CELL_M - lo
        return [(float(a * scale), float((H - b) * scale)) for a, b in ij]
    from toolkit import sidewalk_strips
    for s in strips:
        st = sidewalk_strips._strip(s['id'], s['curb_xy'], s['side'], s['widths_m'], s['curb_height_m'], s.get('corner_radius_m', 0), None, 'curbs')
        d.line(px(st['curb']), fill=(0, 0, 0), width=2)
        d.line(px(st['outer']), fill=(0, 90, 255), width=1)
        for e in s.get('extensions', []):  # the photos' part, dashed magenta
            pts = px(np.array([s['curb_core_xy'][0 if e['end'] == 'start' else -1]] + e['points'], float))
            for a in range(0, len(pts) - 1, 2):
                d.line([pts[a], pts[a + 1]], fill=(255, 0, 255), width=3)
        a = px(st['curb'][len(st['curb']) // 2:len(st['curb']) // 2 + 1])[0]
        d.text((a[0] + 3, a[1] + 3), s['id'], fill=(0, 0, 0))
    d.text((4, 4), f'curbs: raised amber, road grey (LiDAR and photos), grass green (photos); {CELL_M} m cells; x right, y up', fill=(0, 0, 0))
    im.save(path)


def _project(frame, xyz):
    T = np.array(frame['world_from_cv'], float)
    K = np.array(frame['K'], float)
    c = (xyz - T[:3, 3]) @ T[:3, :3]
    ok = c[:, 2] > 0.5
    uv = (c @ K.T)[:, :2] / np.maximum(c[:, 2:], 1e-9)
    return uv, ok


def _review(run, views, strips, ground, path):
    """Photos (two per camera) with the curbs (yellow) and the outer edges (cyan) drawn."""
    from PIL import Image, ImageDraw
    from toolkit import sidewalk_strips
    lines = []
    for s in strips:
        st = sidewalk_strips._strip(s['id'], s['curb_xy'], s['side'], s['widths_m'], s['curb_height_m'], s.get('corner_radius_m', 0), None, 'curbs')
        lines.append((s['id'], np.c_[st['curb'], ground.z(st['curb'][:, 0], st['curb'][:, 1])], (255, 230, 0)))
        lines.append((None, np.c_[st['outer'], ground.z(st['outer'][:, 0], st['outer'][:, 1]) + st['curb_h']], (0, 230, 255)))
        for e in s.get('extensions', []):  # the photos' part, dashed magenta over the curb
            core = s['curb_core_xy'][0 if e['end'] == 'start' else -1]
            xy = np.array([core] + e['points'], float)
            lines.append(('dash', np.c_[xy, ground.z(xy[:, 0], xy[:, 1])], (255, 0, 255)))
    by_cam = {}
    for cam, frame, _ in views:
        by_cam.setdefault(cam, []).append(frame)
    tiles = []
    for cam in sorted(by_cam):
        fr = by_cam[cam]
        for frame in (fr[len(fr) // 4], fr[(3 * len(fr)) // 4]):
            im = Image.open(pathlib.Path(run) / 'data' / frame['filename']).convert('RGB')
            sc = 640 / im.width
            im = im.resize((640, int(im.height * sc)))
            d = ImageDraw.Draw(im)
            for name, xyz, col in lines:
                uv, ok = _project(frame, xyz)
                uv = uv * sc
                vis = ok & (uv[:, 0] > -200) & (uv[:, 0] < 840) & (uv[:, 1] > -200) & (uv[:, 1] < im.height + 200)
                for a in range(len(uv) - 1):
                    if vis[a] and vis[a + 1] and (name != 'dash' or a % 2 == 0):
                        d.line([tuple(uv[a]), tuple(uv[a + 1])], fill=col, width=3 if name == 'dash' else 2)
                if name == 'dash':
                    continue
                if name and vis.any():
                    k = np.flatnonzero(vis)[len(np.flatnonzero(vis)) // 2]
                    if 0 <= uv[k, 0] < 640 and 0 <= uv[k, 1] < im.height:
                        d.text(tuple(uv[k] + 3), name, fill=col)
            d.rectangle([0, 0, 400, 14], fill=(0, 0, 0))
            d.text((3, 2), f'{cam} {frame["index"]:03d} (curb yellow, outer edge cyan, photos\' extension dashed magenta)'[:60], fill=(255, 255, 0))
            tiles.append(im)
    if not tiles:
        return
    cols = 2
    w, h = 640, max(t.height for t in tiles)
    sheet = Image.new('RGB', (cols * w, h * math.ceil(len(tiles) / cols)), (255, 255, 255))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * w, (k // cols) * h))
    sheet.save(path, quality=85)


# ---------- the command ----------

def _paths(out):
    return out.with_suffix('.npz'), out.with_suffix('.png'), out.with_name(out.stem + '_review.jpg')


def _check_out(run, out_rel):
    out = run / out_rel
    if not re.search(r'_v\d+\.json$', out.name):
        raise CurbsError('--out must be a versioned .json, e.g. derived/static/curbs_v001.json')
    if any(p.exists() for p in (out, *_paths(out))):
        raise CurbsError(f'{out_rel} exists; curbs never overwrite: choose a new version')
    return out


def curbs(run_dir, out_rel, every=4, cameras=None, frames=None, grass=True):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'curbs_start', out=out_rel, every=every, cameras=cameras, frames=frames, grass=grass)
    try:
        if not feature_enabled(FEATURE, run):
            raise CurbsError(f'`astra curbs` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        out = _check_out(run, out_rel)
        grid_path, png_path, review_path = _paths(out)
        views = tk_sidewalks._views(run, every, cameras, frames)
        if not views:
            raise CurbsError('no keyframe photos match --cameras / --frames')
        from toolkit.segment import segment
        prompts = list(RAISED) + (list(GRASS) if grass else [])
        seg = segment(run, prompts, sorted({c for c, _, _ in views}), sorted({f['index'] for _, f, _ in views}))
        ground = tk_sidewalks.Ground(run)
        far_curbs, far_labels = feature_enabled(FAR_FEATURE, run), feature_enabled(FAR_LABELS_FEATURE, run)
        surface = tk_sidewalks.Surface(run, ground)
        all_views = None
        if far_curbs or far_labels:  # every keyframe (a street that comes into view late is seen by
            # few of the --every-th photos), its sidewalk masks computed once
            all_views = tk_sidewalks._views(run, 1, cameras, None)
            segment(run, list(RAISED), sorted({c for c, _, _ in all_views}), sorted({f['index'] for _, f, _ in all_views}))
        voted = _votes(run, views, surface)
        wvoted = _votes(run, all_views, surface, far=True)[1] if far_labels else None
        allc = np.concatenate([c for _, cells in voted for c in cells.values()] or [np.zeros((0, 2), int)])
        if not len(allc):
            raise CurbsError('no raised, road or grass pixels within range in these photos')
        lo, hi = allc.min(0) - 8, allc.max(0) + 9
        lo, hi = _lidar_bounds(run, ground, lo, hi)
        shape = tuple(hi - lo)
        for _, cells in voted:  # (the grid holds every vote)
            for k in cells:
                cells[k] = cells[k][((cells[k] >= lo) & (cells[k] < hi)).all(1)]
        votes = {k: np.zeros(shape, np.int16) for k in ('raised', 'road', 'grass')}
        for _, cells in voted:
            for k, c in cells.items():
                np.add.at(votes[k], (c[:, 0] - lo[0], c[:, 1] - lo[1]), 1)
        lab = labels(votes['raised'], votes['road'], votes['grass'])
        lab_ground = lab
        if wvoted is not None:  # far_ground_labels: far photo pixels colour the ground too
            wv = {k: np.zeros(shape, np.float32) for k in ('raised', 'road', 'grass')}
            for wc in wvoted:
                for k, (c, w) in wc.items():
                    inside = ((c >= lo) & (c < hi)).all(1)
                    np.add.at(wv[k], (c[inside, 0] - lo[0], c[inside, 1] - lo[1]), w[inside])
            from scipy.ndimage import gaussian_filter  # far pixels land in sparse rows: spread each vote a cell or so
            wv = {k: gaussian_filter(v, FAR_SPREAD_CELLS) * (2 * np.pi * FAR_SPREAD_CELLS ** 2) for k, v in wv.items()}
            lab_ground = np.where(lab > 0, lab, weighted_labels(wv['raised'], wv['road'], wv['grass']))
        dz_far = None
        if far_curbs:  # the curbs from the fine grid; the coarse one only continues them
            dz, dz_far = _lidar_dz(run, ground, lo, shape, coarse=True)
        else:
            dz = _lidar_dz(run, ground, lo, shape)
        spec_style = _style_curb(run)
        parked = vehicle_cells(run, lo, shape)
        strips, dropped = curbs_from_grid(lab, lo, dz, spec_style, parked)
        n_views = len(voted)
        for s in strips:
            s['evidence'] = (f'astra curbs ({out_rel}): the photos\' sidewalk masks against road in {n_views} photos, '
                             f'{s["lidar_share"]:.0%} of the curb at a LiDAR curb step; width from the raised cells')
        far_summary = None
        if far_curbs:  # each curb continued where the photos keep showing sidewalk beside road
            from toolkit import far_curbs as tk_far
            from toolkit.street_candidates import drive_corridor
            w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
            ego = drive_corridor(w)  # the drive extended 45 m behind and 60 m ahead: the road a curb must not cross
            strips = _clear_of_drive(strips, ego, dropped)
            lidar = tk_far.LidarSteps(dz_far, lo, CELL_M, LOCAL_ROAD_M)
            far_summary = tk_far.extend(run, strips, all_views, ground, ego, lidar)
            for s in strips:
                for e in s['extensions']:
                    s['evidence'] += (f'; continued {e["length_m"]:g} m at its {e["end"]} by the photos ({", ".join(e["views"][:3])}'
                                      f'{", ..." if len(e["views"]) > 3 else ""}; stopped: {e["stopped"]})')
        known = lab > 0
        summary = {'photos': n_views, 'cell_m': CELL_M, 'grid_cells': int(lab.size),
                   'labelled_share': {LABELS[v]: round(float((lab == v).sum() / max(known.sum(), 1)), 3) for v in (1, 2, 3)},
                   'curbs': len(strips), 'curbs_dropped': len(dropped),
                   'curb_length_m': round(sum(s['length_m'] for s in strips), 1),
                   'lidar_share': round(float(np.average([s['lidar_share'] for s in strips],
                                                          weights=[s['length_m'] for s in strips])), 2) if strips else None,
                   'grass': grass, **({'photo_extensions': far_summary} if far_summary else {}),
                   **({'far_labelled_cells': int((lab_ground > 0).sum() - (lab > 0).sum())} if wvoted is not None else {})}
        out.parent.mkdir(parents=True, exist_ok=True)
        weights = ground_weights(lab, lab_ground) if wvoted is not None else ground_weights(lab)
        grass_rgb = _grass_colour(run, views) if grass else None
        np.savez_compressed(grid_path, labels=lab, labels_ground=lab_ground, raised_votes=votes['raised'], road_votes=votes['road'],
                            grass_votes=votes['grass'], lidar_dz=dz.astype(np.float32), origin_cell=lo, cell_m=CELL_M,
                            label_names=np.array([LABELS[k] for k in sorted(LABELS)]),
                            concrete_weight=weights[0].astype(np.float16), grass_weight=weights[1].astype(np.float16),
                            grass_rgb=np.array(grass_rgb if grass_rgb is not None else [np.nan] * 3, np.float32))
        summary['grass_rgb_linear'] = None if grass_rgb is None else [round(float(x), 4) for x in grass_rgb]
        _top_view(lab, classes(lab, dz), lo, strips, png_path)
        _review(run, views, strips, ground, review_path)
        report = {'producer': PRODUCER, 'method': __doc__.split('\n\n')[2].strip(),
                  'parameters': {'cell_m': CELL_M, 'range_m': RANGE_M, 'min_views': MIN_VIEWS, 'share': SHARE,
                                 'snap_m': SNAP_M, 'step_m': STEP_M, 'fit_sigma_m': FIT_SIGMA_M, 'min_len_m': MIN_LEN_M},
                  'masks': seg, 'views': [v for v, _ in voted], 'summary': summary, 'strips': strips, 'dropped': dropped,
                  'ground_labels': str(grid_path.relative_to(run)), 'top_view': png_path.name, 'review': review_path.name}
        write_new_json(out, report)
        log('specs', 'curbs_complete', out=out_rel, **{k: v for k, v in summary.items() if k != 'labelled_share'})
        return report
    except Exception as e:
        log('specs', 'curbs_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def _style_curb(run):
    """The newest street spec's curb height, else the default."""
    from toolkit import sidewalk_strips
    found = sorted(pathlib.Path(run).glob('derived/static/street_specs_v*.json'))
    for p in found[::-1]:
        try:
            return float(json.loads(p.read_text()).get('style', {}).get('curb_height', sidewalk_strips.DEFAULT_CURB_M))
        except (ValueError, OSError):
            continue
    return sidewalk_strips.DEFAULT_CURB_M


def _frame(run, camera, index):
    cams = json.loads((pathlib.Path(run) / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
    if camera not in cams:
        raise CurbsError(f'no camera {camera}; cameras: {sorted(cams)}')
    for f in cams[camera]['frames']:
        if f['index'] == index:
            return f
    raise CurbsError(f'{camera} has no frame {index}')


def _newest_grid(run):
    found = sorted(pathlib.Path(run).glob('derived/static/curbs_v*.npz'))
    return found[-1] if found else None


def pick(run_dir, out_rel, camera, index, pixels, width=None, side=None, radius=0.0):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'curbs_pick_start', out=out_rel, camera=camera, frame=index, pixels=len(pixels))
    try:
        if not feature_enabled(FEATURE, run):
            raise CurbsError(f'`astra curbs` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        out = _check_out(run, out_rel)
        if len(pixels) < 2:
            raise CurbsError('--pick needs two or more pixels u,v on the curb\'s foot')
        frame = _frame(run, camera, index)
        ground = tk_sidewalks.Ground(run)
        surface = tk_sidewalks.Surface(run, ground)
        K, T = np.array(frame['K'], float), np.array(frame['world_from_cv'], float)
        px = np.c_[np.asarray(pixels, float), np.ones(len(pixels))]
        d = (px @ np.linalg.inv(K).T) @ T[:3, :3].T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = T[:3, 3]
        p, ok = surface.hit(o, d, 60.0)
        if not ok.all():
            raise CurbsError(f'pixels {[tuple(map(int, q)) for q, k in zip(pixels, ok) if not k]} do not meet the ground '
                             'within 60 m (above the horizon?)')
        xy = p[:, :2]
        axis = (xy[-1] - xy[0]) / max(float(np.hypot(*(xy[-1] - xy[0]))), 1e-9)
        xy = xy[np.argsort((xy - xy[0]) @ axis, kind='stable')]  # along the curb, whatever order the pixels came in
        curb = xy if len(xy) < 4 else _smooth(xy, np.ones(len(xy)))
        rms = None
        if len(xy) >= 3:
            from toolkit import sidewalk_strips
            dense = sidewalk_strips.resample(curb, 0.1)[0]
            rms = float(np.sqrt(np.mean([np.min(np.hypot(*(dense - q).T)) ** 2 for q in xy])))
        a, b = curb[0], curb[-1]
        cross = (b[0] - a[0]) * (o[1] - a[1]) - (b[1] - a[1]) * (o[0] - a[0])
        cam_side = 'left' if cross > 0 else 'right'
        side = side or ('right' if cam_side == 'left' else 'left')
        w_src = 'given'
        if width is None:
            g = _newest_grid(run)
            if g is not None:
                z = np.load(g)
                n = _normals(curb) * (1 if side == 'left' else -1)
                wid, _ = _widths(curb, n, z['labels'], z['origin_cell'])
                if np.isfinite(wid).any():
                    width, w_src = float(np.nanmedian(wid)), f'the raised cells of {g.relative_to(run)}'
            if width is None:
                width, w_src = DEFAULT_WIDTH_M, 'assumed'
        strip = {'id': f'pick_{camera.lower()}_{index:03d}', 'curb_xy': np.round(curb, 3).tolist(), 'side': side,
                 'width_m': round(float(width), 2), 'curb_height_m': _style_curb(run),
                 **({'corner_radius_m': radius} if radius else {}),
                 'evidence': f'astra curbs --pick: {len(pixels)} pixels on the curb\'s foot in {camera}/{index:03d} '
                             f'cast onto the measured ground; width {w_src}',
                 'confidence': 'ground-contact'}
        report = {'producer': PRODUCER, 'mode': 'pick', 'camera': camera, 'frame': index,
                  'pixels': [list(map(float, q)) for q in pixels], 'world_points': np.round(p, 3).tolist(),
                  'fit_rms_m': None if rms is None else round(rms, 3), 'camera_side': cam_side, 'strips': [strip]}
        write_new_json(out, report)
        log('specs', 'curbs_pick_complete', out=out_rel, points=len(pixels), fit_rms_m=report['fit_rms_m'], side=side)
        return report
    except Exception as e:
        log('specs', 'curbs_pick_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def edit_from(run, from_rel, out_rel, cuts=(), extends=(), turns=(), drops=()):
    """The agent's decision on a curbs file's photo extensions (far_curbs): a new curbs file with
    the edits, its review sheet and top view redrawn; the label grid stays the source's."""
    from toolkit import far_curbs as tk_far
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    if not feature_enabled(FAR_FEATURE, run):
        raise CurbsError(f'--from is not part of this trial\'s toolkit version ({FAR_FEATURE} is off)')
    out = _check_out(run, out_rel)
    rep = json.loads((run / from_rel).read_text())
    if not any('curb_core_xy' in s for s in rep.get('strips', [])):
        raise CurbsError(f'{from_rel} has no extensions to edit (made without the feature far_curbs, or a --pick file)')
    if not (cuts or extends or turns or drops):
        raise CurbsError('--from needs --cut, --extend, --turn or --drop-extension')
    done = tk_far.edit(rep, cuts=cuts, extends=extends, turns=turns, drops=drops)
    rep.update(producer=PRODUCER, edited_from=from_rel, edits=done, top_view=out.with_suffix('.png').name,
               review=out.with_name(out.stem + '_review.jpg').name)
    rep['summary']['curb_length_m'] = round(sum(s['length_m'] for s in rep['strips']), 1)
    grid = np.load(run / rep['ground_labels'])
    ground = tk_sidewalks.Ground(run)
    from toolkit.sidewalks import _views as views_of
    _top_view(grid['labels'], classes(grid['labels'], grid['lidar_dz']), grid['origin_cell'], rep['strips'],
              out.with_suffix('.png'))
    _review(run, views_of(run, 4, None, None), rep['strips'], ground, out.with_name(out.stem + '_review.jpg'))
    write_new_json(out, rep)
    log('specs', 'curbs_edited', out=out_rel, source=from_rel, edits=done)
    return rep


def lines(report, out_rel):
    if report.get('mode') == 'pick':
        s = report['strips'][0]
        return [f'one curb from {len(report["pixels"])} pixels in {report["camera"]}/{report["frame"]:03d} -> {out_rel}',
                f'  {s["id"]}: {len(s["curb_xy"])} points, sidewalk on its {s["side"]} (the camera on its '
                f'{report["camera_side"]}), width {s["width_m"]} m'
                + (f', fit rms {report["fit_rms_m"]} m' if report['fit_rms_m'] is not None else ''),
                'copy its `strips` entry into the street spec\'s road.sidewalk_strips']
    s = report['summary']
    out = [f'curbs from {s["photos"]} photos -> {out_rel} (+ .npz label grid, .png top view, _review.jpg photos with the curbs)',
           f'{s["curbs"]} curbs, {s["curb_length_m"]} m, {s["lidar_share"] if s["lidar_share"] is not None else 0:.0%} at a LiDAR '
           f'curb step; labelled ground: ' + ', '.join(f'{k} {v:.0%}' for k, v in s['labelled_share'].items()),
           'strips (length, side of the curb line, width, curb height, LiDAR share):']
    for r in report['strips'][:12]:
        out.append(f'  {r["id"]}: {r["length_m"]:g} m, sidewalk on its {r["side"]}, {r["width_m"]:g} m, curb '
                   f'{r["curb_height_m"]:g} m, {r["lidar_share"]:.0%} LiDAR')
    if len(report['strips']) > 12:
        out.append(f'  ... {len(report["strips"]) - 12} more in the JSON')
    if report.get('edits'):
        out.append('edits: ' + '; '.join(report['edits']))
    ext = [(r['id'], e) for r in report['strips'] for e in r.get('extensions', [])]
    if ext:
        out.append(f'{len(ext)} extensions where the LiDAR thins out (dashed magenta on the review sheet): decide each from the '
                   'photos, keep it or change it with --from and --cut/--extend/--turn/--drop-extension:')
        for sid, e in ext[:12]:
            out.append(f'  {sid} {e["end"]}: {e["length_m"]:g} m ({e.get("lidar_steps", 0)} steps with the LiDAR\'s step), '
                       f'{e.get("confidence")}, views {", ".join(e.get("views", [])[:3])}; stopped: {e.get("stopped", "-")}')
    out += [f'check them on {report["review"]}; copy the `strips` you keep into the street spec\'s road.sidewalk_strips',
            f'and name {report["ground_labels"]} as the street spec\'s `ground_labels`']
    return out


def main():
    ap = argparse.ArgumentParser(description='Smooth curb lines from the photos and the LiDAR, as sidewalk strips')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/static/curbs_v001.json')
    ap.add_argument('--every', type=int, default=4, help='every n-th keyframe (default 4)')
    ap.add_argument('--cameras', nargs='+')
    ap.add_argument('--frames', nargs='+', type=int, help='keyframe indices (instead of --every)')
    ap.add_argument('--no-grass', action='store_true', help='no SAM3 "grass" masks (no grass label)')
    ap.add_argument('--pick', nargs='+', metavar='CAMERA FRAME u,v',
                    help='one curb from pixels on its foot in one photo: CAMERA FRAME u,v u,v ...')
    ap.add_argument('--width', type=float, help='--pick: the sidewalk width (default: from the newest curbs grid, else 2.5)')
    ap.add_argument('--side', choices=('left', 'right'), help='--pick: the sidewalk\'s side of the curb line (default: away '
                                                              'from the camera)')
    ap.add_argument('--radius', type=float, default=0.0, help='--pick: corner_radius_m for the strip')
    # far_curbs: the agent's decision on a curbs file's extensions, from the photos
    ap.add_argument('--from', dest='from_', metavar='CURBS_JSON', help='edit this curbs file\'s extensions into --out')
    ap.add_argument('--cut', nargs=3, action='append', default=[], metavar=('ID', 'END', 'METRES'),
                    help='--from: keep the extension at END (start or end) to METRES')
    ap.add_argument('--extend', nargs=3, action='append', default=[], metavar=('ID', 'END', 'METRES'),
                    help='--from: METRES more at END, straight on')
    ap.add_argument('--turn', nargs=3, action='append', default=[], metavar=('ID', 'END', 'DEGREES'),
                    help='--from: redo the extension at END straight, turned DEGREES (left +) from the curb\'s last direction')
    ap.add_argument('--drop-extension', nargs=2, action='append', default=[], metavar=('ID', 'END'),
                    help='--from: remove the extension at END')
    a = ap.parse_args()
    require_project(a.run)
    run = pathlib.Path(a.run).resolve()
    try:
        if a.from_:
            rep = edit_from(run, a.from_, a.out, a.cut, a.extend, a.turn, a.drop_extension)
        elif a.pick:
            if len(a.pick) < 4:
                raise CurbsError('--pick CAMERA FRAME u,v u,v ...')
            px = [[float(x) for x in q.split(',')] for q in a.pick[2:]]
            rep = pick(run, a.out, a.pick[0], int(a.pick[1]), px, a.width, a.side, a.radius)
        else:
            rep = curbs(run, a.out, a.every, a.cameras, a.frames, grass=not a.no_grass)
    except Exception as e:
        if type(e).__name__ not in ('CurbsError', 'SidewalksError', 'FarCurbsError'):
            raise
        raise SystemExit(f'astra curbs: {e}')
    print('\n'.join(lines(rep, a.out)))


if __name__ == '__main__':
    main()
