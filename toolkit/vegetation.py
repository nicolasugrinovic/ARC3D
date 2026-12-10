"""vegetation: hedges, shrubs and grass from the LiDAR and the photos, as street objects (feature vegetation_kinds).

    astra vegetation --run RUN_DIR --out derived/static/vegetation_v001.json [--reach 30] [--every 1]
                     [--gains derived/light/camera_gains_vNNN.json] [--sun derived/light/sun_vNNN.json]

Needs the photos' hedge and bush masks (`astra segment --prompts hedge bush grass`, or outdoor3D's where it has them);
grass needs grass masks. Method:
Low vegetation: the fused static LiDAR LOW_M above the ground (toolkit.ground) within --reach of the drive (the ego
path extended behind and ahead, toolkit.street_candidates.drive_corridor), in VOXEL_M voxels. Each voxel is projected
into every --every-th keyframe photo that sees it (within PHOTO_RANGE_M, the nearest static thing in its pixel: a depth
buffer of the static cloud, as measured_colors) and votes there: on a hedge or bush mask, or on another object's mask
(fence, wall, car, pole, building: OTHERS) and no hedge or bush. The voxels the photos call hedge or bush (LEAFY_SHARE
of their views, MIN_VIEWS views or more, and more than the other objects) are kept: a fence in front of a hedge, walls,
cars and tree crowns drop out because their masks say otherwise. A piece the grass masks see at least TALL_SHARE as often as the hedge and bush
masks is a bed of tall (ornamental) grasses, shrubs among them: a grass area with its outline and the blades' height (the 90th percentile above the ground). Objects: the kept voxels on a CELL_M grid, closed by one cell, in connected
pieces of MIN_AREA_M2 or more. A piece ELONGATION times longer than wide and LONG_M long or more is a hedge along a line
(its middle every BIN_M: halfway between its near and far side, the 5th and 95th percentiles across; its height
there: the 95th percentile above the ground, smoothed; where its leaves start, when RAISED_M or higher: a hedge seen
only above a fence or wall; its depth: the median distance between those sides); a compact piece is a shrub (centre, radius, its radius by height in PROFILE_M
slices) when it covers SHRUB_MAX_M2 or less, or up to three times that when the bush masks outvote the hedge masks and
it is round (at least SHRUB_ROUND as wide as long); else a hedge with its outline (the piece's contour: a planted bed). A hedge's top is clipped when its cells' tops stay within CLIPPED_M of their smooth course.
Grass: the static LiDAR's ground returns on a GRASS_CELL_M grid within GRASS_REACH_M, projected the same way into the views within GRASS_RANGE_M
(hidden only by static points OCCLUDER_M above the ground: plants, walls, posts); cells the
grass masks call grass (in MIN_VIEWS views or more, GRASS_SHARE of those that see it, and more often than the road,
sidewalk and median masks: PAVED) and no hedge or shrub covers, in connected areas of GRASS_MIN_M2 or more, outlined
by their contour; the blades' height from the returns just above the ground there (the 90th percentile of 0.03-0.8 m
less the ground's own spread), else GRASS_DEFAULT_M (assumed). Colours: the photos' pixels where an object's voxels (or
cells) land on its masks, divided by the photo's gains (camera_gains) and by the light the face gets
(measured_colors.Light: the sun's file, else the default daylight; as lit open ground, since leaves face every way
and the lit ones are kept): mid the median of the lit pixels (the 55-85th luminance percentiles), light the 85-98th, dark the 20-50th.
photo_share: the share of an object's voxel views on its masks (as the trees' photo_tree_share). Mask regions no
object covers (vegetation beyond the LiDAR, or missed) are listed per view for the agent.
Writes the JSON (summary, `objects` ready for the street spec, `not_vegetation`, `photo_vegetation_without_lidar`), a
.png top view and a _review.jpg sheet of photos with each object's outline; never overwrites; logs.
"""
import argparse
import json
import math
import pathlib
import re

import numpy as np

from toolkit import measured_colors as mc
from toolkit import photo_stats as ps
from toolkit.ground import Ground
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.vegetation'
FEATURE = 'vegetation_kinds'
LEAFY, HEDGE, BUSH, GRASS = ('hedge', 'bush'), ('hedge',), ('bush',), ('grass',)
PAVED = ('road', 'sidewalk', 'median')  # a ground cell these masks see is no grass, whatever a plant in front says
OTHERS = tuple(p for p in ps.OBJECTS if p != 'tree')  # fences, walls, cars, poles...: a voxel they claim is not a hedge
LOW_M = (0.15, 3.5)
REACH_M = 30.0
VOXEL_M = 0.2
PHOTO_RANGE_M = (1.5, 40.0)
DEPTH_TOL_M, DEPTH_TOL_REL = 0.35, 0.03
GRASS_RANGE_M = 18.0  # ground cells vote only in views this near: farther, a pixel of mask edge spans a metre of ground
OCCLUDER_M = 0.15  # ground cells are hidden only by static points this high above the ground (plants, walls, posts)
MIN_VIEWS, LEAFY_SHARE = 2, 0.5
CELL_M, MIN_AREA_M2 = 0.25, 0.6
ELONGATION, LONG_M, BIN_M = 2.5, 2.0, 1.0
PROFILE_M, SHRUB_MAX_M2, SHRUB_ROUND = 0.3, 6.0, 0.6
TALL_SHARE = 0.6  # a piece the grass masks see this often against the hedge and bush masks is a bed of tall grasses
REFIT_RAISED_M = 0.25  # with --raise, leaves starting this high or higher are taken as raised
SHRUB_FOOT = 0.6  # a shrub seen only from RAISED_M up stands on a foot this share of its lowest measured width
RAISED_M = 0.4  # a hedge whose lowest leaves are this high or more is seen above a fence or wall: it starts there
CLIPPED_M = 0.08
GRASS_CELL_M, GRASS_REACH_M, GRASS_SHARE, GRASS_MIN_M2 = 0.5, 25.0, 0.5, 1.5
GRASS_DEFAULT_M = 0.08
GAP_SHARE = 0.004  # a mask region without an object worth listing: this share of the view or more


class VegetationError(RuntimeError):
    pass


# ---------- what the photos see ----------

def _visible(views, cam, f, xyz):
    """(u, v at quarter resolution as ints, visible) of world points in this view: in the frame, within range, the
    nearest static thing in their depth-buffer cell."""
    W, H, K, M, depth, gw = views._setup(cam, f)
    uv, z = views.project(K, M, xyz)
    ok = (z > PHOTO_RANGE_M[0]) & (z < PHOTO_RANGE_M[1]) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    u, v = np.clip(uv[:, 0].astype(int), 0, W - 1), np.clip(uv[:, 1].astype(int), 0, H - 1)
    d = depth[(v // mc.CELL) * gw + u // mc.CELL]
    ok &= z <= d + DEPTH_TOL_M + DEPTH_TOL_REL * d
    return u, v, ok


def _ground_visible(views, cam, f, cells, above):
    """(u, v, visible) of ground cells: in view and nothing above the ground in front of them. A depth buffer of only
    the static points OCCLUDER_M above the ground, since ground seen at a grazing angle would hide itself in a buffer
    of every point (a cell of it spans metres of ground)."""
    W, H, K, M, _, _ = views._setup(cam, f)
    uv, z = views.project(K, M, above)
    ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    gw = W // mc.CELL + 1
    depth = np.full((H // mc.CELL + 1) * gw, np.inf)
    np.minimum.at(depth, (uv[ok, 1] // mc.CELL).astype(int) * gw + (uv[ok, 0] // mc.CELL).astype(int), z[ok])
    uv, z = views.project(K, M, cells)
    ok = (z > PHOTO_RANGE_M[0]) & (z < GRASS_RANGE_M) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    u, v = np.clip(uv[:, 0].astype(int), 0, W - 1), np.clip(uv[:, 1].astype(int), 0, H - 1)
    ok &= z <= depth[(v // mc.CELL) * gw + u // mc.CELL] + DEPTH_TOL_M
    return u, v, ok


def votes(views, voxels, cells, above=None):
    """Per voxel: views that see it, and of them on the hedge, the bush masks; per grass cell: views, on grass."""
    n, m = len(voxels), len(cells)
    seen, hedge, bush, other, tall = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    gseen, grass, paved = np.zeros(m, int), np.zeros(m, int), np.zeros(m, int)
    used = 0
    for cam, f, step in views.views:
        if step is None:
            continue
        mh, mb, mg, mo = (views.masks(cam, step, p) for p in (HEDGE, BUSH, GRASS, OTHERS))
        if mh is None and mb is None and mg is None:
            continue
        used += 1
        if n:
            u, v, ok = _visible(views, cam, f, voxels)
            seen += ok
            if mh is not None:
                hedge += ok & mh[v, u]
            if mb is not None:
                bush += ok & mb[v, u]
            if mg is not None:
                tall += ok & mg[v, u]
            if mo is not None:
                leafy = (mh[v, u] if mh is not None else False) | (mb[v, u] if mb is not None else False) | (mg[v, u] if mg is not None else False)
                other += ok & mo[v, u] & ~leafy
        if m and mg is not None:
            u, v, ok = _ground_visible(views, cam, f, cells, above)
            gseen += ok
            grass += ok & mg[v, u]
            mp = views.masks(cam, step, PAVED)
            if mp is not None:
                paved += ok & mp[v, u] & ~mg[v, u]
    return {'seen': seen, 'hedge': hedge, 'bush': bush, 'tall': tall, 'other': other, 'grass_seen': gseen, 'grass': grass, 'paved': paved, 'views': used}


# ---------- the LiDAR ----------

def low_voxels(run, w, ground, reach):
    """Voxels of the static LiDAR LOW_M above the ground near the drive: (centroids (n, 3), height above the ground (n,),
    points (n,))."""
    from scipy.spatial import cKDTree
    from toolkit.street_candidates import drive_corridor
    q = np.load(pathlib.Path(run) / 'derived/geometry/static_fused_v001.npz')['points'].astype(np.float64)
    dz = q[:, 2] - ground.z(q[:, 0], q[:, 1])
    keep = (dz >= LOW_M[0]) & (dz <= LOW_M[1])
    q, dz = q[keep], dz[keep]
    d, _ = cKDTree(drive_corridor(w)).query(q[:, :2])
    q, dz = q[d <= reach], dz[d <= reach]
    if not len(q):
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    key = np.floor(q / VOXEL_M).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    cen = np.zeros((len(cnt), 3))
    np.add.at(cen, inv, q)
    h = np.zeros(len(cnt))
    np.add.at(h, inv, dz)
    return cen / cnt[:, None], h / cnt, cnt


def ground_cells(run, w, ground, reach):
    """Cells of GRASS_CELL_M with LiDAR ground returns near the drive: (centres on the ground (m, 3), the returns' heights
    above the ground per cell: list of arrays of 0-0.8 m)."""
    from scipy.spatial import cKDTree
    from toolkit.street_candidates import drive_corridor
    q = np.load(pathlib.Path(run) / 'derived/geometry/static_fused_v001.npz')['points'].astype(np.float64)
    dz = q[:, 2] - ground.z(q[:, 0], q[:, 1])
    keep = (dz > -0.15) & (dz < 0.8)
    q, dz = q[keep], dz[keep]
    d, _ = cKDTree(drive_corridor(w)).query(q[:, :2])
    q, dz = q[d <= reach], dz[d <= reach]
    near = np.abs(dz) < 0.12
    if not near.any():
        return np.zeros((0, 3)), [], np.zeros((0, 3))
    key = np.floor(q[:, :2] / GRASS_CELL_M).astype(np.int64)
    cells, inv = np.unique(key[near], axis=0, return_inverse=True)
    xy = (cells + 0.5) * GRASS_CELL_M
    centres = np.c_[xy, ground.z(xy[:, 0], xy[:, 1])]
    lookup = {tuple(c): k for k, c in enumerate(cells)}
    per = [[] for _ in range(len(cells))]
    for (i, j), h in zip(map(tuple, key), dz):
        k = lookup.get((i, j))
        if k is not None:
            per[k].append(h)
    rng = np.random.default_rng(0)
    allq = np.load(pathlib.Path(run) / 'derived/geometry/static_fused_v001.npz')['points'].astype(np.float64)
    above = allq[allq[:, 2] - ground.z(allq[:, 0], allq[:, 1]) > OCCLUDER_M]
    above = above[rng.choice(len(above), min(200000, len(above)), replace=False)] if len(above) else above
    return centres, [np.array(p) for p in per], above


# ---------- objects ----------

def _grid(xy, cell):
    lo = np.floor(xy.min(0) / cell).astype(int) - 2
    ij = np.floor(xy / cell).astype(int) - lo
    shape = ij.max(0) + 3
    return lo, ij, shape


def _contour(mask, lo, cell):
    """The outline [[x, y], ...] of a binary piece (rows: y cells, columns: x cells), simplified."""
    import cv2
    up = cv2.resize(mask.astype(np.uint8), (mask.shape[1] * 4, mask.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.6, True)[:, 0, :].astype(float)
    if len(c) < 3:
        return None
    x = (lo[0] + (c[:, 0] + 0.5) / 4) * cell
    y = (lo[1] + (c[:, 1] + 0.5) / 4) * cell
    return np.c_[x, y].round(3).tolist()


def _smooth(v, k=3):
    v = np.asarray(v, float)
    if len(v) < k:
        return v
    pad = np.r_[v[:1].repeat(k // 2), v, v[-1:].repeat(k // 2)]
    return np.array([np.median(pad[i:i + k]) for i in range(len(v))])


def pieces(cen, h, cnt):
    """Connected pieces of kept voxels: [indices of the voxels in each]."""
    import cv2
    if not len(cen):
        return [], None
    lo, ij, shape = _grid(cen[:, :2], CELL_M)
    occ = np.zeros((shape[1], shape[0]), np.uint8)
    occ[ij[:, 1], ij[:, 0]] = 1
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(occ, connectivity=8)
    which = lab[ij[:, 1], ij[:, 0]]
    return [np.flatnonzero(which == k) for k in range(1, n) if (which == k).any()], (lo, lab)


def describe(k, cen, h, cnt, hv, bv, ground, force=None, raise_=False):
    """A hedge or shrub spec (without id, colour and evidence) from one piece's voxels, or (None, reason). `force`
    ('hedge' or 'shrub') and `raise_` are the agent's choices in a refit."""
    xy, dz, w = cen[k, :2], h[k], cnt[k].astype(float)
    area = len(np.unique(np.floor(xy / CELL_M), axis=0)) * CELL_M ** 2
    if area < MIN_AREA_M2:
        return None, f'{area:.2f} m2 of hedge or bush, under {MIN_AREA_M2} m2'
    m = np.average(xy, 0, w)
    _, _, vt = np.linalg.svd((xy - m) * np.sqrt(w)[:, None], full_matrices=False)
    ax, nx = vt[0], np.array([-vt[0][1], vt[0][0]])
    t, q = (xy - m) @ ax, (xy - m) @ nx
    length = np.percentile(t, 97) - np.percentile(t, 3) + VOXEL_M
    width = np.percentile(q, 97) - np.percentile(q, 3) + VOXEL_M
    top = float(np.percentile(dz, 95) + VOXEL_M / 2)
    gz = float(ground.z(*m))
    base = {'location': [round(float(m[0]), 3), round(float(m[1]), 3), round(gz, 3)], 'point_count': int(w.sum()),
            'area_m2': round(area, 2), 'length_m': round(float(length), 2), 'width_m': round(float(width), 2)}
    bush_votes, hedge_votes = int(bv[k].sum()), int(hv[k].sum())
    if (force == 'hedge' and length >= 1.0) or (force is None and length >= ELONGATION * width and length >= LONG_M):
        edges = np.arange(t.min(), t.max() + BIN_M, BIN_M)
        line, hs, spans, bottoms = [], [], [], []
        for a, b in zip(edges, edges[1:]):
            s = (t >= a) & (t < b)
            if s.sum() < 2:
                continue
            lo_, hi_ = np.percentile(q[s], 5), np.percentile(q[s], 95)  # its near and far side: the middle between them
            spans.append(hi_ - lo_)
            line.append(m + ax * ((a + b) / 2) + nx * (lo_ + hi_) / 2)
            hs.append(np.percentile(dz[s], 95) + VOXEL_M / 2)
            bottoms.append(max(np.percentile(dz[s], 5) - VOXEL_M / 2, 0.0))
        if len(line) >= 2:
            hs = _smooth(hs)
            least = REFIT_RAISED_M if raise_ else RAISED_M
            bottoms = np.where(_smooth(bottoms) >= least, np.minimum(_smooth(bottoms), hs - 0.4), 0.0)
            depth = float(np.clip(np.median(spans) + VOXEL_M, 0.3, 4.0))
            top_kind = _top(t, dz, edges)
            out = dict(base, kind='hedge', line_xy=np.round(line, 3).tolist(), depth_m=round(depth, 2),
                       heights=np.round(hs, 2).tolist(), height=round(float(max(hs)), 2), top=top_kind)
            if (bottoms > 0).any():
                out['bottoms'] = np.round(np.maximum(bottoms, 0.0), 2).tolist()
            return out, None
    if force == 'shrub' or (force is None and (area <= SHRUB_MAX_M2 or (bush_votes > hedge_votes and area <= 3 * SHRUB_MAX_M2
                                                                         and width >= SHRUB_ROUND * length))):
        r = np.hypot(*(xy - m).T)
        radius = float(np.percentile(r, 90) + VOXEL_M / 2)
        prof = []
        for z0 in np.arange(0, top, PROFILE_M):
            s = (dz >= z0) & (dz < z0 + PROFILE_M)
            if s.sum() >= 3:
                prof.append([round(float(z0 + PROFILE_M / 2), 2), round(float(np.percentile(r[s], 85) + VOXEL_M / 2), 2)])
        if len(prof) >= 2:
            top = max(top, prof[-1][0] + 0.1)  # the crown's top above its highest slice
            foot = prof[0][1] if (prof[0][0] <= RAISED_M and not raise_) else round(SHRUB_FOOT * prof[0][1], 2)  # unseen below
            prof = [[0.0, foot]] + prof + [[round(top, 2), round(0.3 * prof[-1][1], 2)]]
        else:
            prof = None
        out = dict(base, kind='shrub', radius=round(radius, 2), height=round(max(top, 0.3), 2))
        if prof:
            out['crown_profile'] = prof
        return out, None
    lo, ij, shape = _grid(xy, CELL_M)
    mask = np.zeros((shape[1], shape[0]), np.uint8)
    mask[ij[:, 1], ij[:, 0]] = 1
    outline = _contour(mask, lo, CELL_M)
    if outline is None:
        return None, 'no outline'
    edges = np.arange(t.min(), t.max() + BIN_M, BIN_M)
    return dict(base, kind='hedge', outline_xy=outline, height=round(top, 2), top=_top(t, dz, edges)), None


def tall_grass(k, cen, h, cnt, ground):
    """A grass area from a piece of low voxels the grass masks claim (tall or ornamental grass): its outline, the blades'
    height (the 90th percentile above the ground)."""
    xy, dz = cen[k, :2], h[k]
    lo, ij, shape = _grid(xy, CELL_M)
    mask = np.zeros((shape[1], shape[0]), np.uint8)
    mask[ij[:, 1], ij[:, 0]] = 1
    area = float(mask.sum() * CELL_M ** 2)
    if area < MIN_AREA_M2:
        return None, f'{area:.2f} m2 of tall grass, under {MIN_AREA_M2} m2'
    outline = _contour(mask, lo, CELL_M)
    if outline is None:
        return None, 'no outline'
    m = np.average(xy, 0, cnt[k].astype(float))
    return {'kind': 'grass', 'location': [round(float(m[0]), 3), round(float(m[1]), 3), round(float(ground.z(*m)), 3)],
            'outline_xy': outline, 'height': round(float(np.clip(np.percentile(dz, 90) + VOXEL_M / 2, 0.1, 1.5)), 2),
            'height_from': 'lidar', 'area_m2': round(area, 1), 'point_count': int(cnt[k].sum())}, None


def _top(t, dz, edges):
    """'clipped' when the tops along the hedge stay within CLIPPED_M of their smooth course, else 'loose'."""
    tops = []
    for a, b in zip(edges, edges[1:]):
        s = (t >= a) & (t < b)
        if s.sum() >= 3:
            tops.append(np.percentile(dz[s], 95))
    if len(tops) < 3:
        return 'loose'
    resid = np.abs(np.asarray(tops) - _smooth(tops, 5))
    return 'clipped' if float(np.median(resid)) <= CLIPPED_M and float(np.ptp(tops)) <= 0.6 else 'loose'


def grass_areas(centres, gvotes, heights, covered):
    """Grass objects (without id, colour and evidence): [(spec, cell indices)]."""
    import cv2
    keep = ((gvotes['grass'] >= MIN_VIEWS) & (gvotes['grass'] >= GRASS_SHARE * np.maximum(gvotes['grass_seen'], 1))
            & (gvotes['grass'] > gvotes['paved']) & ~covered)
    if not keep.any():
        return []
    idx = np.flatnonzero(keep)
    lo, ij, shape = _grid(centres[idx, :2], GRASS_CELL_M)
    occ = np.zeros((shape[1], shape[0]), np.uint8)
    occ[ij[:, 1], ij[:, 0]] = 1
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(occ, connectivity=8)
    which = lab[ij[:, 1], ij[:, 0]]
    out = []
    for k in range(1, n):
        cells = idx[which == k]
        area = (lab == k).sum() * GRASS_CELL_M ** 2
        if not len(cells) or area < GRASS_MIN_M2:
            continue
        outline = _contour((lab == k).astype(np.uint8), lo, GRASS_CELL_M)
        if outline is None:
            continue
        hs = np.concatenate([heights[c] for c in cells]) if cells.size else np.zeros(0)
        low = hs[(hs >= 0.03) & (hs <= 0.8)]
        floor = float(np.percentile(np.abs(hs[np.abs(hs) < 0.12]), 75)) if (np.abs(hs) < 0.12).any() else 0.0
        h = float(np.clip(np.percentile(low, 90) - floor, 0.05, 0.6)) if len(low) >= 20 else None
        c = centres[cells].mean(0)
        out.append(({'kind': 'grass', 'location': np.round(c, 3).tolist(), 'outline_xy': outline,
                     'height': round(h if h is not None else GRASS_DEFAULT_M, 2), 'height_from': 'lidar' if h is not None else 'assumed',
                     'area_m2': round(float(area), 1), 'point_count': int(len(hs))}, cells))
    return out


# ---------- colours ----------

def colours(views, light, groups):
    """Per group (an object): {'color', 'shades', 'pixels', 'views'} from the photo pixels where its points land on its
    masks. groups: [(world points (n, 3), outward normals (n, 3) or None for up, mask prompts)]."""
    px = [[] for _ in groups]
    nviews = [0] * len(groups)
    for cam, f, step in views.views:
        if step is None:
            continue
        img, g = None, views.gain(cam, f['index'])
        masks = {}
        for k, (pts, normals, prompts) in enumerate(groups):
            if prompts not in masks:
                masks[prompts] = views.masks(cam, step, prompts)
            mk = masks[prompts]
            if mk is None or not len(pts):
                continue
            u, v, ok = _visible(views, cam, f, pts)
            ok &= mk[v, u]
            if ok.sum() < 3:
                continue
            if img is None:
                img = ps.photo(views.run, dict(f))
            n = np.tile([0, 0, 1.0], (int(ok.sum()), 1))  # leaves face every way: as lit open ground (see the docstring)
            px[k].append(img[v[ok], u[ok]] / g / light.factor(n)[:, None])
            nviews[k] += 1
    out = []
    for k in range(len(groups)):
        if not px[k]:
            out.append(None)
            continue
        a = np.concatenate(px[k])
        lum = a @ np.array([0.2126, 0.7152, 0.0722])
        pct = lambda lo, hi: a[(lum >= np.percentile(lum, lo)) & (lum <= np.percentile(lum, hi))]  # noqa: E731
        med = lambda b: np.clip(np.median(b, 0), 0, 1).round(4).tolist() if len(b) else None  # noqa: E731
        out.append({'color': med(pct(55, 85)), 'shades': {'light': med(pct(85, 98)), 'dark': med(pct(20, 50))},
                    'pixels': int(len(a)), 'views': nviews[k]})
    return out


def gaps(views, objects_pts):
    """Mask regions (hedge, bush, grass) no object's points land on: [{view, prompt, share, bbox_px}], biggest first."""
    import cv2
    out = []
    for cam, f, step in views.views:
        if step is None:
            continue
        W, H = views._setup(cam, f)[:2]
        for prompts in (LEAFY, GRASS):
            mk = views.masks(cam, step, prompts)
            if mk is None or not mk.any():
                continue
            cover = np.zeros((H, W), np.uint8)
            for pts in objects_pts:
                u, v, ok = _visible(views, cam, f, pts)
                cover[v[ok], u[ok]] = 1
            cover = cv2.dilate(cover, np.ones((9, 9), np.uint8))
            left = (mk & ~cover.astype(bool)).astype(np.uint8)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(left, connectivity=8)
            for j in range(1, n):
                x, y, w_, h_, a = stats[j]
                if a / left.size >= GAP_SHARE:
                    out.append({'view': f'{cam}/{f["index"]:03d}', 'prompt': '+'.join(prompts), 'share': round(float(a / left.size), 4),
                                'bbox_px': [int(x * ps.STEP), int(y * ps.STEP), int((x + w_) * ps.STEP), int((y + h_) * ps.STEP)]})
    return sorted(out, key=lambda g: -g['share'])


# ---------- drawing ----------

def outline_3d(o, ground):
    """Points around an object's base and top (world), for drawing."""
    rings = []
    if o['kind'] == 'shrub':
        x, y = o['location'][:2]
        g = float(ground.z(x, y))
        for z, r in ([[0.0, o['radius']], [o['height'] * 0.5, o['radius']], [o['height'], o['radius'] * 0.3]]):
            rings.append([[x + r * math.cos(a), y + r * math.sin(a), g + z] for a in np.linspace(0, math.tau, 25)])
        return rings
    if o.get('line_xy'):
        line, hs, half = np.array(o['line_xy']), np.array(o['heights']), o['depth_m'] / 2
        d = np.gradient(line, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        nl = np.c_[-d[:, 1], d[:, 0]]
        poly = np.r_[line + nl * half, (line - nl * half)[::-1], (line + nl * half)[:1]]
        hh = np.r_[hs, hs[::-1], hs[:1]]
    else:
        poly = np.array(o['outline_xy'] + o['outline_xy'][:1])
        hh = np.full(len(poly), o['height'])
    gz = ground.z(poly[:, 0], poly[:, 1])
    rings.append(np.c_[poly, gz].tolist())
    if o['kind'] != 'grass':
        rings.append(np.c_[poly, gz + hh].tolist())
    return rings


def _top_view(cen, keep, objects, path):
    from PIL import Image, ImageDraw
    pts = [np.array(r)[:, :2] for o in objects for r in o['_rings']] + ([cen[keep, :2]] if keep.any() else [])
    if not pts:
        Image.new('RGB', (200, 100), 'white').save(path)
        return
    allp = np.concatenate(pts)
    lo, hi = allp.min(0) - 2, allp.max(0) + 2
    scale = min(12.0, 3000 / max(hi - lo))
    size = ((hi - lo) * scale).astype(int) + 1
    im = Image.new('RGB', tuple(size), 'white')
    dr = ImageDraw.Draw(im)
    px = lambda p: ((p[0] - lo[0]) * scale, (hi[1] - p[1]) * scale)  # noqa: E731
    for p in cen[keep, :2]:
        x, y = px(p)
        dr.point((x, y), fill=(120, 170, 90))
    colour = {'hedge': (20, 110, 30), 'shrub': (40, 150, 60), 'grass': (190, 170, 30)}
    for o in objects:
        ring = [px(p) for p in np.array(o['_rings'][0])[:, :2]]
        dr.line(ring, fill=colour[o['kind']], width=2)
        dr.text(px(o['location']), o['id'], fill=(0, 0, 0))
    im.save(path)


def _review(run, views, objects, ground, path, n=6):
    from PIL import Image, ImageDraw
    scored = []
    for cam, f, step in views.views:
        if step is None:
            continue
        W, H, K, M, _, _ = views._setup(cam, f)
        hits = 0
        for o in objects:
            uv, z = views.project(K, M, np.array(o['_rings'][0]))
            hits += int(((z > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)).sum())
        scored.append((hits, cam, f))
    scored.sort(key=lambda s: s[2]['index'])  # n views spread over the drive: the one showing most in each stretch
    chunks = [c for c in np.array_split(np.arange(len(scored)), n) if len(c)]
    picks = [max((scored[i] for i in c), key=lambda s: s[0]) for c in chunks]
    picks = [p for p in picks if p[0] > 0]
    tiles = []
    colour = {'hedge': (40, 255, 60), 'shrub': (0, 220, 255), 'grass': (255, 230, 0)}
    for _, cam, f in picks:
        im = Image.open(run / 'data' / f['filename']).convert('RGB')
        K, M = np.array(f['K']), np.linalg.inv(np.array(f['world_from_cv']))
        dr = ImageDraw.Draw(im)
        for o in objects:
            for ring in o['_rings']:
                uv, z = views.project(K, M, np.array(ring))
                uv = uv * ps.STEP
                pts = [tuple(p) for p, zz in zip(uv, z) if zz > 1]
                if len(pts) >= 2:
                    dr.line(pts, fill=colour[o['kind']], width=3)
            uv, z = views.project(K, M, np.array([[*o['location'][:2], o['location'][2] + 0.5]]))
            if z[0] > 1:
                dr.text(tuple(uv[0] * ps.STEP), o['id'], fill=(255, 255, 255))
        dr.text((8, 8), f'{cam}/{f["index"]:03d}', fill=(255, 255, 255))
        tiles.append(im.resize((im.width // 2, im.height // 2)))
    if not tiles:
        Image.new('RGB', (200, 100), 'white').save(path)
        return
    w, h = tiles[0].size
    cols = 2 if len(tiles) > 1 else 1
    sheet = Image.new('RGB', (w * cols, h * math.ceil(len(tiles) / cols)), 'black')
    for k, t in enumerate(tiles):
        sheet.paste(t.resize((w, h)), ((k % cols) * w, (k // cols) * h))
    sheet.save(path, quality=88)


# ---------- the tool ----------

def vegetation(run_dir, out_rel, reach=REACH_M, every=1, gains_rel=None, sun_rel=None):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'vegetation_start', out=out_rel, reach=reach, every=every, gains=gains_rel, sun=sun_rel)
    try:
        if not feature_enabled(FEATURE, run):
            raise VegetationError(f'`astra vegetation` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        out = run / out_rel
        if not re.search(r'_v\d+\.json$', out.name):
            raise VegetationError('--out must be a versioned .json, e.g. derived/static/vegetation_v001.json')
        png, review = out.with_suffix('.png'), out.with_name(out.stem + '_review.jpg')
        if any(p.exists() for p in (out, png, review)):
            raise VegetationError(f'{out_rel} exists; vegetation never overwrites: choose a new version')
        from toolkit import camera_gains
        gains = camera_gains.load(run, gains_rel) if gains_rel else None
        light = mc.Light(json.loads((run / sun_rel).read_text()) if sun_rel else None)
        views = mc.Views(run, gains, every)
        has = {p: any(views.masks(c, s, (p,)) is not None for c, f, s in views.views if s is not None) for p in ('hedge', 'bush', 'grass')}
        if not any(has.values()):
            raise VegetationError('no hedge, bush or grass masks: run `astra segment --run <project> --prompts hedge bush grass` '
                                  'first (GPU)')
        w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
        ground = Ground.load(run, w)
        cen, h, cnt = low_voxels(run, w, ground, reach)
        centres, gheights, above = (ground_cells(run, w, ground, min(reach, GRASS_REACH_M)) if has['grass']
                                    else (np.zeros((0, 3)), [], np.zeros((0, 3))))
        vt = votes(views, cen, centres, above)
        on = np.maximum(np.maximum(vt['hedge'], vt['bush']), vt['tall'])
        keep = (vt['seen'] >= MIN_VIEWS) & (on >= LEAFY_SHARE * np.maximum(vt['seen'], 1)) & (on > vt['other'])
        idx = np.flatnonzero(keep)
        groups, _ = pieces(cen[idx], h[idx], cnt[idx])
        objects, rejected = [], []
        for g in groups:
            k = idx[g]
            leafy = np.maximum(vt['hedge'][k], vt['bush'][k])
            if vt['tall'][k].sum() >= TALL_SHARE * leafy.sum():  # the grass masks claim much of it: a bed of tall grasses
                spec, why = tall_grass(k, cen, h, cnt, ground)
                share = float(vt['tall'][k].sum() / max(np.sum(vt['seen'][k]), 1))
            else:
                spec, why = describe(k, cen, h, cnt, vt['hedge'], vt['bush'], ground)
                share = float(leafy.sum() / max(np.sum(vt['seen'][k]), 1))
            if spec is None:
                rejected.append({'location': np.round(cen[k].mean(0), 2).tolist(), 'voxels': int(len(k)), 'reason': why})
                continue
            spec['photo_share'] = round(share, 2)
            spec['photo_views'] = int(np.median(vt['seen'][k]))
            spec['_voxels'] = k
            objects.append(spec)
        covered = np.zeros(len(centres), bool)
        if len(centres) and objects:
            from scipy.spatial import cKDTree
            d, _ = cKDTree(cen[np.concatenate([o['_voxels'] for o in objects]), :2]).query(centres[:, :2])  # tall grass too
            covered = d < GRASS_CELL_M
        for spec, cells in grass_areas(centres, vt, gheights, covered) if len(centres) else []:
            spec['photo_share'] = round(float(vt['grass'][cells].sum() / max(vt['grass_seen'][cells].sum(), 1)), 2)
            spec['photo_views'] = int(np.median(vt['grass_seen'][cells]))
            spec['_cells'] = cells
            objects.append(spec)
        axis = np.array(w['street_axis_xy'], float)
        objects.sort(key=lambda o: (o['kind'], float(np.dot(o['location'][:2], axis))))
        counts = {}
        for o in objects:
            counts[o['kind']] = counts.get(o['kind'], 0) + 1
            o['id'] = f'{o["kind"].capitalize()}_V{counts[o["kind"]]:02d}'
        groups_c = []
        for o in objects:
            if o['kind'] == 'grass':
                groups_c.append((centres[o['_cells']] if '_cells' in o else cen[o['_voxels']], None, GRASS))
            else:
                k = o['_voxels']
                c = np.array(o['location'][:2])
                n = np.c_[cen[k, :2] - c, np.zeros(len(k))]
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
                n[h[k] >= 0.85 * o['height']] = [0, 0, 1.0]
                groups_c.append((cen[k], n, LEAFY))
        cols = colours(views, light, groups_c)
        for o, c in zip(objects, cols):
            if c:
                o.update(color=c['color'], shades={k: v for k, v in c['shades'].items() if v})
            masks = 'grass' if o['kind'] == 'grass' else 'hedge and bush'
            col = f'colour from {c["pixels"]} pixels in {c["views"]} views' if c else 'no colour measured (the build\'s default)'
            src = (f'{o["point_count"]} LiDAR returns' if '_cells' in o else f'{o["point_count"]} LiDAR points in {len(o["_voxels"])} voxels')
            o['evidence'] = (f'astra vegetation ({out_rel}): {src}; {o["photo_share"]:.0%} of their views on the photos\' {masks} '
                             f'masks ({o["photo_views"]} views each); {col}' +
                             (f'; blade height {o["height_from"]}' if o['kind'] == 'grass' else ''))
            o['confidence'] = 'lidar' if o['photo_share'] >= 0.6 and o['photo_views'] >= 3 else 0.5
            o['_rings'] = outline_3d(o, ground)
        holes = gaps(views, [centres[o['_cells']] if '_cells' in o else cen[o['_voxels']] for o in objects])
        out.parent.mkdir(parents=True, exist_ok=True)
        _top_view(cen, keep, objects, png)
        _review(run, views, objects, ground, review)
        clean = [{k: v for k, v in o.items() if not k.startswith('_')} for o in objects]
        summary = {'reach_m': reach, 'low_voxels': int(len(cen)), 'voxels_on_masks': int(keep.sum()), 'photos': vt['views'],
                   'hedges': counts.get('hedge', 0), 'shrubs': counts.get('shrub', 0), 'grass': counts.get('grass', 0),
                   'not_vegetation': len(rejected), 'masks': {k: v for k, v in has.items()},
                   'photo_vegetation_without_lidar': len(holes)}
        report = {'producer': PRODUCER, 'method': __doc__.split('\n\n')[2].strip(),
                  'parameters': {'low_m': LOW_M, 'reach_m': reach, 'voxel_m': VOXEL_M, 'cell_m': CELL_M, 'leafy_share': LEAFY_SHARE,
                                 'min_views': MIN_VIEWS, 'elongation': ELONGATION, 'bin_m': BIN_M, 'grass_cell_m': GRASS_CELL_M,
                                 'grass_share': GRASS_SHARE, 'gains': gains_rel, 'sun': sun_rel},
                  'summary': summary, 'objects': clean, 'not_vegetation': rejected, 'photo_vegetation_without_lidar': holes[:40],
                  'top_view': png.name, 'review': review.name}
        write_new_json(out, report)
        log('specs', 'vegetation_complete', out=out_rel, **{k: v for k, v in summary.items() if k != 'masks'})
        return report
    except Exception as e:
        log('specs', 'vegetation_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def lines(report, out_rel):
    s = report['summary']
    out = [f'hedges, shrubs and grass in the LiDAR within {s["reach_m"]:g} m of the drive, on the photos\' masks -> {out_rel} '
           '(+ .png top view, _review.jpg)',
           f'{s["hedges"]} hedges, {s["shrubs"]} shrubs, {s["grass"]} grass areas from {s["voxels_on_masks"]} of {s["low_voxels"]} '
           f'low voxels on the hedge/bush masks in {s["photos"]} photos' +
           ''.join(f' (no {p} masks: run astra segment --prompts {p})' for p in ('hedge', 'bush', 'grass') if not s['masks'].get(p)),
           'objects (kind, size, height, top, photo share, colour):']
    for o in report['objects'][:20]:
        size = (f'{len(o["line_xy"])} points, {o["depth_m"]:g} m deep' if o.get('line_xy') else
                f'r {o["radius"]:g} m' if o['kind'] == 'shrub' else f'{o["area_m2"]:g} m2')
        col = '[' + ', '.join(f'{v:.3f}' for v in o['color']) + ']' if o.get('color') else '-'
        out.append(f'  {o["id"]}: {size}, {o["height"]:g} m{", " + o["top"] if o.get("top") else ""}, photos {o["photo_share"]}, {col}')
    if len(report['objects']) > 20:
        out.append(f'  ... {len(report["objects"]) - 20} more in the JSON')
    out.append(f'{s["not_vegetation"]} pieces left out (under `not_vegetation`); {s["photo_vegetation_without_lidar"]} mask regions no '
               'object covers (under `photo_vegetation_without_lidar`: beyond the LiDAR or missed; place them yourself)')
    out.append(f'check {report["review"]}; copy the `objects` you keep into the street spec\'s objects (kinds hedge, shrub, grass)')
    return out


# ---------- refit: one object re-measured with the agent's choices (vegetation_refit) ----------

REFIT_FEATURE = 'vegetation_refit'
REFIT_MARGIN_M = 0.75  # the LiDAR around the object's extent this far out is re-measured
OVERHANG_M = 1.0       # with --keep-off sidewalk, leaves over the paving this high or higher stay: they hang over it


def _extent(o):
    """[x, y] points spanning an object's whole extent (its footprint at every height)."""
    if o.get('outline_xy'):
        return np.asarray(o['outline_xy'], float)[:, :2]
    if o.get('line_xy'):
        line, half = np.asarray(o['line_xy'], float)[:, :2], float(o['depth_m']) / 2
        return np.concatenate([line + [half, half], line - [half, half], line + [half, -half], line - [half, -half]])
    r = max([float(q[1]) for q in o.get('crown_profile') or []] + [float(o.get('radius', 1.0))])
    c = np.asarray(o['location'][:2], float)
    return np.array([c + [r, r], c - [r, r], c + [r, -r], c - [r, -r]])


def _paved(spec, run, xy):
    """Per point: on the modelled road or a paved (not grass) sidewalk strip."""
    from toolkit.ground_mesh import Support
    from toolkit.vegetation_audit import PAVED
    sup = Support(spec, run)
    grass = {x['id'] for x in (spec.get('road') or {}).get('sidewalk_strips', []) if x.get('surface') == 'grass'}
    out = np.zeros(len(xy), bool)
    for i, (x, y) in enumerate(xy):
        at = sup.at(float(x), float(y))
        s = at.get('surface')
        out[i] = bool(s in PAVED or (s and s.startswith('Sidewalk') and at.get('strip') not in grass))
    return out


def _keep_off(o, spec, run, step=0.1, limit=2.5, share=0.1):
    """Move a hedge or shrub back from the street (away from the drive) until under `share` of its ground footprint lies
    on the paving; its leaves above may still hang over it. Returns the distance moved (m)."""
    from toolkit.vegetation_audit import street_share
    from toolkit.ground_mesh import Support
    sup = Support(spec, run)
    ego = np.asarray(spec['world'].get('ego_path_local') or [], float)[:, :2]
    ref = np.asarray(o['line_xy'] if o.get('line_xy') else (o.get('outline_xy') or [o['location'][:2]]), float)[:, :2].mean(0)
    if not len(ego):
        return 0.0
    away = ref - ego[np.argmin(np.hypot(*(ego - ref).T))]
    away /= max(np.hypot(*away), 1e-9)
    moved = 0.0
    while street_share(o, sup, spec)[0] > share and moved < limit:
        for key in ('line_xy', 'outline_xy'):
            if o.get(key):
                o[key] = (np.asarray(o[key], float)[:, :2] + away * step).round(3).tolist()
        o['location'] = [round(o['location'][0] + away[0] * step, 3), round(o['location'][1] + away[1] * step, 3), o['location'][2]]
        moved += step
    return moved


def _refit_review(run, views, old, new, ground, path, n=4):
    """The views that see the object best, its old outline in red and the refit in green."""
    from PIL import Image, ImageDraw
    rings_old, rings_new = outline_3d(old, ground), outline_3d(new, ground)
    scored = []
    for cam, f, step in views.views:
        if step is None:
            continue
        W, H, K, M, _, _ = views._setup(cam, f)
        uv, z = views.project(K, M, np.concatenate([np.array(r) for r in rings_new + rings_old]))
        if (z <= 1).mean() > 0.1:  # mostly behind the camera
            scored.append((0, cam, f))
            continue
        q = np.clip(uv[z > 1], [0, 0], [W, H])
        scored.append((float(np.ptp(q[:, 0]) * np.ptp(q[:, 1])) if len(q) else 0.0, cam, f))  # the largest on the photo
    scored.sort(key=lambda t: -t[0])
    tiles = []
    for hits, cam, f in scored[:n]:
        if not hits:
            continue
        im = Image.open(run / 'data' / f['filename']).convert('RGB')
        K, M = np.array(f['K']), np.linalg.inv(np.array(f['world_from_cv']))
        dr = ImageDraw.Draw(im)
        for rings, colour in ((rings_old, (255, 60, 60)), (rings_new, (60, 255, 90))):
            for ring in rings:
                uv, z = views.project(K, M, np.array(ring))
                if (z > 1).all():  # a ring partly behind the camera would wrap round the photo
                    dr.line([tuple(q * ps.STEP) for q in uv], fill=colour, width=3)
        dr.text((8, 8), f'{cam}/{f["index"]:03d}  red: {old["id"]} before, green: refit', fill=(255, 255, 255))
        tiles.append(im.resize((im.width // 2, im.height // 2)))
    if not tiles:
        Image.new('RGB', (200, 100), 'white').save(path)
        return
    w, h = tiles[0].size
    sheet = Image.new('RGB', (w * min(2, len(tiles)), h * math.ceil(len(tiles) / 2)), 'black')
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 2) * w, (k // 2) * h))
    sheet.save(path, quality=88)


def refit(run_dir, out_rel, street_rel, ident, shape=None, raise_=False, keep_off=None, every=1, gains_rel=None):
    """One hedge or shrub of the street spec re-measured from the LiDAR around it, with the shape the agent chose."""
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'vegetation_refit_start', out=out_rel, id=ident, shape=shape, raise_=raise_, keep_off=keep_off)
    try:
        if not feature_enabled(REFIT_FEATURE, run):
            raise VegetationError(f'`astra vegetation --refit` is not part of this trial\'s toolkit version ({REFIT_FEATURE} is off)')
        out = run / out_rel
        if not re.search(r'_v\d+\.json$', out.name):
            raise VegetationError('--out must be a versioned .json, e.g. derived/static/vegetation_v002.json')
        review = out.with_name(out.stem + '_review.jpg')
        if out.exists() or review.exists():
            raise VegetationError(f'{out_rel} exists; vegetation never overwrites: choose a new version')
        spec = json.loads((run / street_rel).read_text())
        old = next((o for o in spec.get('objects', []) if o.get('id') == ident), None)
        if old is None or old.get('kind') not in ('hedge', 'shrub'):
            raise VegetationError(f'{ident}: no hedge or shrub of that id in {street_rel}')
        shape = shape or old['kind']
        w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
        ground = Ground.load(run, w)
        ext = _extent(old)
        lo, hi = ext.min(0) - REFIT_MARGIN_M, ext.max(0) + REFIT_MARGIN_M
        cen, h, cnt = low_voxels(run, w, ground, REACH_M)
        sel = np.flatnonzero(np.all((cen[:, :2] >= lo) & (cen[:, :2] <= hi), axis=1))
        from toolkit import camera_gains
        views = mc.Views(run, camera_gains.load(run, gains_rel) if gains_rel else None, every)
        vt = votes(views, cen[sel], np.zeros((0, 3)), np.zeros((0, 3)))
        on = np.maximum(np.maximum(vt['hedge'], vt['bush']), vt['tall'])
        keep = (vt['seen'] >= MIN_VIEWS) & (on >= LEAFY_SHARE * np.maximum(vt['seen'], 1)) & (on > vt['other'])
        k = sel[keep]
        dropped = 0
        if keep_off == 'sidewalk' and len(k):
            low_on_paving = _paved(spec, run, cen[k, :2]) & (h[k] < OVERHANG_M)
            dropped = int(low_on_paving.sum())
            k = k[~low_on_paving]
        if len(k) < 5:
            raise VegetationError(f'{ident}: only {len(k)} leafy LiDAR voxels left around it; nothing to re-measure')
        hv, bv = np.zeros(len(cen), int), np.zeros(len(cen), int)
        hv[sel], bv[sel] = vt['hedge'], vt['bush']
        new, why = describe(k, cen, h, cnt, hv, bv, ground, force=shape, raise_=raise_)
        if new is None:
            raise VegetationError(f'{ident}: {why}')
        moved = _keep_off(new, spec, run) if keep_off == 'sidewalk' else 0.0
        opts = ', '.join(x for x in (f'as {shape}', 'raised' if raise_ else '', f'kept off the {keep_off}' if keep_off else '') if x)
        new.update(id=ident, photo_share=round(float(on[keep].sum() / max(vt['seen'][keep].sum(), 1)), 2),
                   evidence=(f'astra vegetation --refit ({out_rel}): re-measured {opts} from {int(cnt[k].sum())} LiDAR points in '
                             f'{len(k)} voxels the photos call hedge or bush' + (f' ({dropped} low ones on the paving left out)' if dropped else '')
                             + (f'; moved {moved:.2f} m back so its ground part is off the paving' if moved else '')
                             + f'; replaces the earlier {old["kind"]} {ident}'),
                   confidence='lidar')
        for key in ('color', 'shades', 'leaf_m'):
            if old.get(key):
                new[key] = old[key]
        _refit_review(run, views, old, new, ground, review)
        report = {'producer': PRODUCER, 'refit': {'id': ident, 'from': street_rel, 'shape': shape, 'raise': raise_, 'keep_off': keep_off,
                                                  'voxels': len(k), 'dropped_on_paving': dropped},
                  'objects': [new], 'replaces': old, 'review': review.name, 'moved_back_m': round(moved, 2)}
        write_new_json(out, report)
        log('specs', 'vegetation_refit_complete', out=out_rel, id=ident, kind=new['kind'], voxels=len(k), dropped=dropped)
        return report
    except Exception as e:
        log('specs', 'vegetation_refit_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def refit_lines(rep, out_rel):
    o, r = rep['objects'][0], rep['refit']
    size = (f'{len(o["line_xy"])} points, {o["depth_m"]:g} m deep, heights {min(o["heights"]):g}-{max(o["heights"]):g} m'
            + (f', leaves from {min(o["bottoms"]):g}-{max(o["bottoms"]):g} m' if o.get('bottoms') else '') if o.get('line_xy') else
            f'r {o["radius"]:g} m, {o["height"]:g} m' if o['kind'] == 'shrub' else f'{o.get("area_m2")} m2, {o["height"]:g} m')
    return [f'{r["id"]} re-measured as a {o["kind"]} ({size}) from {r["voxels"]} voxels'
            + (f'; {r["dropped_on_paving"]} low voxels on the paving left out' if r['dropped_on_paving'] else '')
            + (f'; moved {rep["moved_back_m"]:g} m back off the paving' if rep.get('moved_back_m') else '') + f' -> {out_rel}',
            f'check {rep["review"]} (red: before, green: refit), then put its object in the street spec in place of {r["id"]}, '
            'rebuild and audit again']


def main():
    ap = argparse.ArgumentParser(description='Hedges, shrubs and grass from the LiDAR and the photos\' masks, as street objects')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/static/vegetation_v001.json')
    ap.add_argument('--reach', type=float, default=REACH_M, help=f'metres from the drive (default {REACH_M:g})')
    ap.add_argument('--every', type=int, default=1, help='every n-th keyframe photo (default 1)')
    ap.add_argument('--gains', help='camera gains file (astra camera-gains), to compare photos fairly')
    ap.add_argument('--sun', help='the sun file the recipe names (astra sun), for the light the leaves get')
    ap.add_argument('--refit', metavar='ID', help='re-measure one hedge or shrub of --spec with the shape you choose')
    ap.add_argument('--spec', help='with --refit: the street spec that holds it')
    ap.add_argument('--as', dest='shape', choices=('hedge', 'shrub'), help='with --refit: the shape the photos show')
    ap.add_argument('--raise', dest='raise_', action='store_true', help='with --refit: it starts where its leaves are seen (over a fence or wall)')
    ap.add_argument('--keep-off', choices=('sidewalk',), help='with --refit: no low leaves on the road or paved sidewalks')
    a = ap.parse_args()
    require_project(a.run)
    try:
        if a.refit:
            if not a.spec:
                raise VegetationError('--refit needs --spec <street spec>')
            rep = refit(pathlib.Path(a.run).resolve(), a.out, a.spec, a.refit, a.shape, a.raise_, a.keep_off, a.every, a.gains)
            print('\n'.join(refit_lines(rep, a.out)))
            return
        rep = vegetation(pathlib.Path(a.run).resolve(), a.out, a.reach, a.every, a.gains, a.sun)
    except VegetationError as e:
        raise SystemExit(f'astra vegetation: {e}')
    print('\n'.join(lines(rep, a.out)))


if __name__ == '__main__':
    main()
