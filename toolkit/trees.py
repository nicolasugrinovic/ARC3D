"""trees: every tree crown in the LiDAR along the drive, measured, as tree specs (feature lidar_trees).

    astra trees --run RUN_DIR --out derived/static/trees_v001.json [--reach 30] [--every 4]

The canopy: the fused static LiDAR CANOPY_M above the ground (toolkit.ground) within --reach of the drive (the ego path
extended 45 m behind and 60 m ahead, toolkit.street_candidates.drive_corridor), in VOXEL_M voxels; a voxel is foliage
when its neighbourhood (NEIGHBOURS nearest voxels) is scattered (smallest over largest covariance eigenvalue at least
SCATTER_MIN) and not a line (a pole, a wire): walls, roofs and poles drop out. The crowns: the canopy height model
(CHM_M cells, the highest foliage, smoothed) split at its tops (local maxima over TOP_WINDOW_M, at least MIN_TOP_M
high) by watershed; two crowns whose saddle lies within MERGE_DROP_M of the lower top, their tops within MERGE_DIST_M,
are one tree; canopy narrower than OPEN_M is no crown (wall tops, fences, wires), a crown segment more than
MAX_ELONGATION times longer than wide is cut into pieces as long as it is wide when at least SPLIT_WIDTH_M wide (a row of
touching crowns), else dropped (under `not_crowns`). Per crown: its
centre (the median of its foliage), top (98th percentile), base (3rd), radius (88th percentile of the distance to the
centre), the radius by height in PROFILE_M slices (`crown_profile`, [[height above the ground, radius], ...]) and a
shape class from that profile (round, conical, columnar, spreading); the trunk under it (a vertical LiDAR column within
the crown below its base), else the centre (assumed). Each crown is projected into every --every-th keyframe photo that
sees it within PHOTO_RANGE_M and scored against outdoor3D's tree masks (`photo_tree_share`); crowns the photos see
but do not call tree (under DROP_SHARE in MIN_VIEWS views or more) are listed apart, not as trees. Photo tree regions
that no crown covers (a tree beyond the LiDAR, or one it missed) are listed per view for the agent.
Writes the JSON (summary, `trees` ready for the street spec's objects, `not_trees`, `photo_trees_without_crown`), a .png
top view (the canopy height, crowns and ids) and a _review.jpg sheet of photos with each crown's outline (green: the
photos agree, red: they do not); never overwrites; logs.
"""
import argparse
import json
import math
import pathlib
import re

import numpy as np

from toolkit import photo_stats as ps
from toolkit.ground import Ground
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.trees'
FEATURE = 'lidar_trees'
CANOPY_M = (1.5, 25.0)
REACH_M = 30.0
VOXEL_M, NEIGHBOURS = 0.25, 16
SCATTER_MIN, LINEAR_MAX = 0.06, 0.85
CHM_M, TOP_WINDOW_M, MIN_TOP_M, MERGE_DROP_M, MERGE_DIST_M = 0.5, 4.0, 3.0, 0.4, 3.0
OPEN_M, MAX_ELONGATION, SPLIT_WIDTH_M = 1.5, 2.5, 2.5  # canopy this narrow is no crown; a crown this elongated is a row or a wall
MIN_POINTS, MIN_AREA_M2, MIN_FOLIAGE_M = 60, 2.0, 1.2
PROFILE_M, RADIUS_PCT = 0.5, 88
PHOTO_RANGE_M, DROP_SHARE, KEEP_SHARE, MIN_VIEWS = 45.0, 0.15, 0.3, 3
PHOTO_GAP_SHARE = 0.004  # a photo tree region without a crown worth listing: this share of the view or more


class TreesError(RuntimeError):
    pass


# ---------- the canopy ----------

def _foliage(xyz):
    """Per voxel centroid: scattering (smallest/largest eigenvalue) and linearity of its NEIGHBOURS nearest voxels."""
    from scipy.spatial import cKDTree
    k = min(NEIGHBOURS, len(xyz))
    _, idx = cKDTree(xyz).query(xyz, k=k)
    nb = xyz[idx]
    c = nb - nb.mean(1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', c, c) / k
    ev = np.linalg.eigvalsh(cov)  # ascending
    big = np.maximum(ev[:, 2], 1e-12)
    return ev[:, 0] / big, (ev[:, 2] - ev[:, 1]) / big


def canopy(run, w, ground, reach):
    """Foliage voxels near the drive: (centroids (n, 3), height above the ground (n,), points per voxel (n,)), and the
    canopy's point count before the foliage test."""
    from scipy.spatial import cKDTree
    from toolkit.street_candidates import drive_corridor
    q = np.load(pathlib.Path(run) / 'derived/geometry/static_fused_v001.npz')['points']
    dz = q[:, 2] - ground.z(q[:, 0], q[:, 1])
    keep = (dz >= CANOPY_M[0]) & (dz <= CANOPY_M[1])
    q, dz = q[keep], dz[keep]
    d, _ = cKDTree(drive_corridor(w)).query(q[:, :2])
    q, dz = q[d <= reach], dz[d <= reach]
    if not len(q):
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int), 0
    v = np.floor(q / VOXEL_M).astype(np.int64)
    _, inv, cnt = np.unique(v, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    cen = np.zeros((len(cnt), 3))
    np.add.at(cen, inv, q)
    cen /= cnt[:, None]
    h = np.zeros(len(cnt))
    np.add.at(h, inv, dz)
    h /= cnt
    scat, lin = _foliage(cen)
    leafy = (scat >= SCATTER_MIN) & (lin <= LINEAR_MAX)
    return cen[leafy], h[leafy], cnt[leafy], len(q)


def _chm(cen, h, lo, shape):
    """The canopy height model: per CHM_M cell the highest foliage, smoothed where measured."""
    from scipy.ndimage import gaussian_filter
    ij = np.floor(cen[:, :2] / CHM_M).astype(int) - lo
    top = np.full(shape, -np.inf)
    np.maximum.at(top, (ij[:, 0], ij[:, 1]), h)
    has = np.isfinite(top)
    t0 = np.where(has, top, 0.0)
    w = gaussian_filter(has.astype(float), 1.0)
    sm = gaussian_filter(t0, 1.0) / np.maximum(w, 1e-9)
    return np.where(has, sm, 0.0), has, ij


def crowns(cen, h, cnt):
    """Crown segments of the foliage voxels: per voxel its crown label (0 none), the label count, CHM, grid info."""
    from scipy.ndimage import binary_dilation, binary_opening, label, maximum_filter, watershed_ift
    lo = np.floor(cen[:, :2].min(0) / CHM_M).astype(int) - 3
    shape = tuple(np.floor(cen[:, :2].max(0) / CHM_M).astype(int) - lo + 4)
    chm, has, ij = _chm(cen, h, lo, shape)
    # canopy narrower than OPEN_M (a wall's top, a fence, a roof edge, a wire) is not a crown
    k = max(1, int(round(OPEN_M / CHM_M)))
    has = binary_opening(has, structure=np.ones((k, k), bool))
    chm = np.where(has, chm, 0.0)
    win = int(round(TOP_WINDOW_M / CHM_M)) | 1
    peaks = has & (chm >= MIN_TOP_M) & (chm >= maximum_filter(chm, size=win) - 1e-6)
    mk, n = label(peaks)
    # one marker per peak region; the background (no canopy) its own marker so it is not flooded into crowns
    region = binary_dilation(has, iterations=1)
    markers = mk.astype(np.int32)
    markers[~region] = n + 1
    inv = (65535 * (1 - chm / max(chm.max(), 1e-9))).astype(np.uint16)
    seg = watershed_ift(inv, markers)
    seg[~region] = 0
    seg[seg == n + 1] = 0
    seg = _split(_merge(seg, chm, n))
    vox = seg[ij[:, 0], ij[:, 1]]
    return vox, seg, chm, lo


def _merge(seg, chm, n):
    """Crowns whose shared border (the saddle) lies within MERGE_DROP_M of the lower top are one tree."""
    tops = {k: float(chm[seg == k].max()) for k in range(1, n + 1) if (seg == k).any()}
    parent = {k: k for k in tops}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    saddle = {}
    for a_sl, b_sl in (((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                       ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
        a, b = seg[a_sl], seg[b_sl]
        m = (a > 0) & (b > 0) & (a != b)
        hv = np.minimum(chm[a_sl], chm[b_sl])[m]
        for x, y, v in zip(a[m], b[m], hv):
            key = (min(x, y), max(x, y))
            saddle[key] = max(saddle.get(key, 0.0), float(v))
    peak = {k: np.argwhere((seg == k) & (chm >= tops[k] - 1e-6))[0] * CHM_M for k in tops}
    for (x, y), v in sorted(saddle.items(), key=lambda kv: -kv[1]):
        if v >= min(tops[x], tops[y]) - MERGE_DROP_M and np.hypot(*(peak[x] - peak[y])) <= MERGE_DIST_M:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx
    out = np.zeros_like(seg)
    for k in tops:
        out[seg == k] = find(k)
    return out


def _split(seg):
    """A crown segment longer than MAX_ELONGATION times its width but at least SPLIT_WIDTH_M wide is a row of crowns the
    canopy height model could not part (touching crowns of one height): cut into pieces about as long as it is wide."""
    out = seg.copy()
    nxt = int(seg.max()) + 1
    for k in np.unique(seg[seg > 0]):
        cells = np.argwhere(seg == k).astype(float)
        if len(cells) < 8:
            continue
        mu = cells.mean(0)
        ev, vec = np.linalg.eigh(np.cov(cells.T))
        length, width = np.sqrt(12 * max(ev[1], 1e-9)) * CHM_M, np.sqrt(12 * max(ev[0], 1e-9)) * CHM_M
        if length / max(width, 1e-6) <= MAX_ELONGATION or width < SPLIT_WIDTH_M:
            continue
        n = int(np.clip(round(length / width), 2, 12))
        a = (cells - mu) @ vec[:, 1]
        bins = np.minimum(((a - a.min()) / max(np.ptp(a), 1e-9) * n).astype(int), n - 1)
        for b in range(1, n):
            sel = cells[bins == b].astype(int)
            out[sel[:, 0], sel[:, 1]] = nxt
            nxt += 1
    return out


# ---------- one crown ----------

def _profile(d, hh, base, top):
    """[[height, radius], ...] every PROFILE_M from the base to the top: the RADIUS_PCT percentile of the slice's
    distances (slices with too few voxels interpolated), lightly smoothed, closing at the top."""
    edges = np.arange(base, top + 1e-6, PROFILE_M)
    if len(edges) < 2:
        edges = np.array([base, top])
    mids, rs = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (hh >= a) & (hh < b)
        mids.append((a + b) / 2)
        rs.append(float(np.percentile(d[m], RADIUS_PCT)) if m.sum() >= 4 else np.nan)
    rs = np.array(rs)
    if np.isfinite(rs).sum() == 0:
        rs[:] = float(np.percentile(d, RADIUS_PCT))
    ok = np.isfinite(rs)
    rs = np.interp(mids, np.array(mids)[ok], rs[ok])
    if len(rs) >= 3:
        rs = np.convolve(np.r_[rs[0], rs, rs[-1]], np.ones(3) / 3, 'valid')
    prof = [[round(float(base), 2), round(float(rs[0]) * 0.85, 2)]] + [[round(float(z), 2), round(float(r), 2)] for z, r in zip(mids, rs)]
    prof.append([round(float(top), 2), round(float(max(rs[-1] * 0.25, 0.15)), 2)])
    return prof


def shape_class(prof):
    z = np.array([p[0] for p in prof])
    r = np.array([p[1] for p in prof])
    base, top = z[0], z[-1]
    rmax = r.max()
    f = (z[int(r.argmax())] - base) / max(top - base, 1e-6)
    r_hi = np.interp(base + 0.8 * (top - base), z, r)
    if top - base > 2.4 * 2 * rmax:
        return 'columnar'
    if f < 0.4 and r_hi < 0.5 * rmax:
        return 'conical'
    if f > 0.55 and rmax > 0.45 * (top - base) + 0.5:
        return 'spreading'
    return 'round'


def _trunk(q, dz, centre, base, radius):
    """The trunk under the crown: the densest vertical 0.3 m column of LiDAR between 0.4 m and the crown's base within
    the crown's inner half, nearest the centre; None when the LiDAR shows none."""
    lim = max(base - 0.2, 1.0)
    d = np.hypot(*(q[:, :2] - centre).T)
    m = (dz > 0.4) & (dz < lim) & (d < max(0.5 * radius, 1.0))
    if m.sum() < 5:
        return None
    c = np.floor(q[m, :2] / 0.3).astype(int)
    u, inv, cnt = np.unique(c, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    best = None
    for k in np.argsort(-cnt)[:12]:
        sel = inv == k
        zz = dz[m][sel]
        if cnt[k] >= 5 and np.ptp(zz) >= min(1.0, 0.5 * lim):
            xy = np.median(q[m][sel, :2], axis=0)
            score = cnt[k] / (1.0 + np.hypot(*(xy - centre)))
            if best is None or score > best[0]:
                best = (score, xy)
    return None if best is None else best[1]


# ---------- the photos ----------

def _silhouette(t, ground):
    """Points on the crown's surface (rings of its profile) in world coordinates, for projection."""
    c = np.array(t['crown_xy'])
    g = float(ground.z(*c))
    pts = []
    for z, r in t['crown_profile']:
        for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            pts.append([c[0] + r * math.cos(a), c[1] + r * math.sin(a), g + z])
    return np.array(pts)


def _project(frame, xyz):
    T = np.array(frame['world_from_cv'], float)
    K = np.array(frame['K'], float)
    cc = (xyz - T[:3, 3]) @ T[:3, :3]
    ok = cc[:, 2] > 0.5
    uv = (cc @ K.T)[:, :2] / np.maximum(cc[:, 2:], 1e-9)
    return uv, ok, cc[:, 2]


def _hull_mask(uv, shape):
    """The filled convex hull of image points (at the masks' STEP) as a bool array."""
    from PIL import Image, ImageDraw
    from scipy.spatial import ConvexHull
    p = uv / ps.STEP
    im = Image.new('L', (shape[1], shape[0]), 0)
    if len(p) >= 3:
        try:
            hull = p[ConvexHull(p).vertices]
            ImageDraw.Draw(im).polygon([tuple(x) for x in hull], fill=1)
        except Exception:
            pass
    return np.asarray(im, bool)


def photo_check(run, trees, ground, views):
    """Each crown's share of its projected outline on the photos' tree masks (views where its centre is within
    PHOTO_RANGE_M and in frame), and the photo tree regions no crown covers."""
    from scipy.ndimage import label
    sil = {t['id']: _silhouette(t, ground) for t in trees}
    centre = {t['id']: np.r_[t['crown_xy'], float(ground.z(*t['crown_xy'])) + t['height'] * 0.6] for t in trees}
    stats = {t['id']: [] for t in trees}
    gaps = []
    for cam, frame, step in views:
        tm = ps.mask(run, cam, step, ('tree',))
        if tm is None:
            continue
        H, W = tm.shape
        covered = np.zeros_like(tm)
        order = []
        for t in trees:
            uv, ok, depth = _project(frame, centre[t['id']][None])
            if not ok[0] or depth[0] > PHOTO_RANGE_M:
                continue
            u, v = uv[0] / ps.STEP
            if not (-W * 0.1 < u < W * 1.1 and -H * 0.1 < v < H * 1.1):
                continue
            uvs, oks, _ = _project(frame, sil[t['id']])
            if oks.sum() < 3:
                continue
            m = _hull_mask(uvs[oks], tm.shape)
            if m.sum() < 30:
                continue
            order.append((depth[0], t['id'], m))
        for depth, tid, m in sorted(order):  # nearest first: a nearer crown hides what lies behind it
            vis = m & ~covered
            if vis.sum() >= 30:
                stats[tid].append(float((tm & vis).sum() / vis.sum()))
            covered |= m
        rest = tm & ~covered
        lab, n = label(rest)
        if n:
            sizes = np.bincount(lab.ravel())[1:]
            for k in np.flatnonzero(sizes >= PHOTO_GAP_SHARE * tm.size):
                ys, xs = np.nonzero(lab == k + 1)
                gaps.append({'view': f'{cam}/{frame["index"]:03d}', 'share': round(float(sizes[k] / tm.size), 4),
                             'bbox_px': [int(xs.min() * ps.STEP), int(ys.min() * ps.STEP), int((xs.max() + 1) * ps.STEP),
                                         int((ys.max() + 1) * ps.STEP)]})
    return stats, sorted(gaps, key=lambda g: -g['share'])


# ---------- pictures ----------

def _top_view(chm, seg, lo, trees, dropped, path):
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(3)
    cols = rng.integers(60, 230, (seg.max() + 1, 3)).astype(np.uint8)
    g = (np.clip(chm / max(chm.max(), 1e-6), 0, 1) * 200 + 40).astype(np.uint8)
    img = np.stack([g, g, g], -1)
    img[seg > 0] = (0.5 * img[seg > 0] + 0.5 * cols[seg[seg > 0]]).astype(np.uint8)
    img[chm <= 0] = 255
    sc = max(1, int(1200 / max(seg.shape)))
    im = Image.fromarray(img.transpose(1, 0, 2)[::-1]).resize((seg.shape[0] * sc, seg.shape[1] * sc), Image.NEAREST)
    d = ImageDraw.Draw(im)
    H = seg.shape[1]

    def px(xy):
        i, j = np.asarray(xy) / CHM_M - lo
        return float(i * sc), float((H - j) * sc)
    for t, col in [(t, (0, 150, 0)) for t in trees] + [(t, (220, 0, 0)) for t in dropped]:
        x, y = px(t['crown_xy'])
        r = t['radius'] / CHM_M * sc
        d.ellipse((x - r, y - r, x + r, y + r), outline=col, width=2)
        tx, ty = px(t['location'][:2])
        d.line([(tx, ty), (x, y)], fill=(0, 0, 0), width=1)
        d.text((x + 3, y + 3), t['id'].replace('Tree_', ''), fill=col)
    d.text((4, 4), f'astra trees: canopy height (grey), crowns (colours), kept green, dropped red; {CHM_M} m cells; x right, y up',
           fill=(0, 0, 0))
    im.save(path)


def _review(run, views, trees, dropped, ground, path):
    from PIL import Image, ImageDraw
    from scipy.spatial import ConvexHull
    by_cam = {}
    for cam, frame, step in views:
        by_cam.setdefault(cam, []).append((frame, step))
    tiles = []
    for cam in sorted(by_cam):
        fr = by_cam[cam]
        for frame, step in (fr[len(fr) // 4], fr[(3 * len(fr)) // 4]):
            im = Image.open(pathlib.Path(run) / 'data' / frame['filename']).convert('RGB')
            sc = 640 / im.width
            im = im.resize((640, int(im.height * sc)))
            tm = ps.mask(run, cam, step, ('tree',))
            if tm is not None:
                tint = Image.fromarray((tm * 255).astype(np.uint8)).resize(im.size)
                im = Image.composite(Image.blend(im, Image.new('RGB', im.size, (40, 200, 40)), 0.35), im, tint)
            d = ImageDraw.Draw(im)
            for group, col in ((trees, (255, 255, 0)), (dropped, (255, 40, 40))):
                for t in group:
                    uv, ok, depth = _project(frame, _silhouette(t, ground))
                    if ok.sum() < 3 or np.median(depth[ok]) > PHOTO_RANGE_M:
                        continue
                    p = uv[ok] * sc
                    if not ((p[:, 0] > -100).any() and (p[:, 0] < 740).any()):
                        continue
                    try:
                        hull = p[ConvexHull(p).vertices]
                    except Exception:
                        continue
                    d.line([tuple(x) for x in np.r_[hull, hull[:1]]], fill=col, width=2)
                    c = p.mean(0)
                    if 0 <= c[0] < 640 and 0 <= c[1] < im.height:
                        d.text(tuple(c), t['id'].replace('Tree_', ''), fill=col)
            d.rectangle([0, 0, 300, 14], fill=(0, 0, 0))
            d.text((3, 2), f'{cam} {frame["index"]:03d}: photo trees tinted green', fill=(255, 255, 0))
            tiles.append(im)
    if not tiles:
        return
    h = max(t.height for t in tiles)
    sheet = Image.new('RGB', (1280, h * math.ceil(len(tiles) / 2)), (255, 255, 255))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 2) * 640, (k // 2) * h))
    sheet.save(path, quality=85)


# ---------- the command ----------

def measure(run, w, ground, reach):
    """The crowns as tree specs: (trees, crown grid facts)."""
    cen, h, cnt, raw = canopy(run, w, ground, reach)
    if not len(cen):
        raise TreesError(f'no canopy LiDAR within {reach} m of the drive')
    vox, seg, chm, lo = crowns(cen, h, cnt)
    q = np.load(pathlib.Path(run) / 'derived/geometry/static_fused_v001.npz')['points']
    dzq = q[:, 2] - ground.z(q[:, 0], q[:, 1])
    out, rejected = [], []
    for k in np.unique(vox[vox > 0]):
        m = vox == k
        if cnt[m].sum() < MIN_POINTS or (seg == k).sum() * CHM_M ** 2 < MIN_AREA_M2:
            continue
        c3, hh = cen[m], h[m]
        cells = np.argwhere(seg == k).astype(float)
        ev = np.linalg.eigvalsh(np.cov(cells.T)) if len(cells) >= 3 else np.ones(2)
        elong = float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))
        if elong > MAX_ELONGATION:
            rejected.append({'crown_xy': np.round(np.median(c3[:, :2], axis=0), 2).tolist(), 'elongation': round(elong, 1),
                             'reason': f'its crown is {elong:.1f} times longer than wide (a wall, fence, roof edge or a row '
                                       'of crowns the LiDAR cannot split)'})
            continue
        centre = np.median(c3[:, :2], axis=0)
        top = float(np.percentile(hh, 98))
        base = float(max(np.percentile(hh, 3), CANOPY_M[0]))
        if top - base < MIN_FOLIAGE_M or top < MIN_TOP_M:
            continue
        d = np.hypot(*(c3[:, :2] - centre).T)
        radius = float(np.clip(np.percentile(d, RADIUS_PCT), 0.5, 12))
        prof = _profile(d, hh, base, top)
        near = np.hypot(*(q[:, :2] - centre).T) < radius + 0.5
        trunk = _trunk(q[near], dzq[near], centre, base, radius)
        loc = trunk if trunk is not None else centre
        rmax_z = prof[int(np.argmax([p[1] for p in prof]))][0]
        shape = shape_class(prof)
        area = float((seg == k).sum() * CHM_M ** 2)
        out.append({'kind': 'tree', 'location': [round(float(loc[0]), 3), round(float(loc[1]), 3), round(float(ground.z(*loc)), 3)],
                    'height': round(top, 2), 'radius': round(radius, 2),
                    'crown_xy': [round(float(centre[0]), 3), round(float(centre[1]), 3)], 'crown_profile': prof,
                    'crown_shape': shape,
                    'foliage': {'mode': 'conifer' if shape in ('conical', 'columnar') else 'broadleaf',
                                'branch_count': int(np.clip(round(radius * 6), 12, 40)),
                                'leaf_count': int(np.clip(round(area * 260), 2500, 14000)),
                                'leaf_length_m': 0.22, 'leaf_width_m': 0.12,
                                'crown_bottom_fraction': round(base / top, 3), 'crown_center_fraction': round(rmax_z / top, 3)},
                    'point_count': int(cnt[m].sum()), 'crown_area_m2': round(area, 1),
                    'trunk': 'lidar' if trunk is not None else 'assumed (the crown centre)',
                    'trunk_offset_m': round(float(np.hypot(*(centre - loc))), 2)})
    out.sort(key=lambda t: (t['location'][0], t['location'][1]))
    return out, {'canopy_points': int(raw), 'foliage_voxels': int(len(cen)), 'crowns': int(len(np.unique(vox[vox > 0]))),
                 'seg': seg, 'chm': chm, 'lo': lo, 'rejected': rejected}


def trees(run_dir, out_rel, reach=REACH_M, every=4):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'trees_start', out=out_rel, reach=reach, every=every)
    try:
        if not feature_enabled(FEATURE, run):
            raise TreesError(f'`astra trees` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        out = run / out_rel
        if not re.search(r'_v\d+\.json$', out.name):
            raise TreesError('--out must be a versioned .json, e.g. derived/static/trees_v001.json')
        png, review = out.with_suffix('.png'), out.with_name(out.stem + '_review.jpg')
        if any(p.exists() for p in (out, png, review)):
            raise TreesError(f'{out_rel} exists; trees never overwrite: choose a new version')
        w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
        ground = Ground.load(run, w)
        found, facts = measure(run, w, ground, reach)
        for k, t in enumerate(found):
            t['id'] = f'Tree_L{k + 1:02d}'
        views = [v for v in ps.keyframes(run, every)]
        stats, gaps = photo_check(run, found, ground, views)
        kept, dropped = [], []
        for t in found:
            s = stats[t['id']]
            t['photo_views'] = len(s)
            t['photo_tree_share'] = round(float(np.median(s)), 2) if s else None
            if len(s) >= MIN_VIEWS and t['photo_tree_share'] < DROP_SHARE:
                t['reason'] = f'the photos see it in {len(s)} views but call {t["photo_tree_share"]:.0%} of its outline tree'
                dropped.append(t)
                continue
            seen = (f'{t["photo_tree_share"]:.0%} of its outline on the photos\' tree masks in {len(s)} views' if s
                    else 'no photo sees it within range')
            t['evidence'] = (f'astra trees ({out_rel}): LiDAR crown of {t["point_count"]} points, {t["crown_shape"]}, '
                             f'trunk {t["trunk"]}; {seen}')
            t['confidence'] = 'lidar' if (t['photo_tree_share'] or 0) >= KEEP_SHARE or not s else 0.5  # photos unsure
            kept.append(t)
        out.parent.mkdir(parents=True, exist_ok=True)
        _top_view(facts['chm'], facts['seg'], facts['lo'], kept, dropped, png)
        _review(run, views, kept, dropped, ground, review)
        summary = {'reach_m': reach, 'canopy_points': facts['canopy_points'], 'foliage_voxels': facts['foliage_voxels'],
                   'crowns': len(found), 'trees': len(kept), 'not_trees': len(dropped),
                   'trunks_from_lidar': sum(t['trunk'] == 'lidar' for t in kept),
                   'median_photo_tree_share': round(float(np.median([t['photo_tree_share'] for t in kept if t['photo_tree_share'] is not None])), 2)
                   if any(t['photo_tree_share'] is not None for t in kept) else None,
                   'shapes': {s: sum(t['crown_shape'] == s for t in kept) for s in ('round', 'conical', 'columnar', 'spreading')},
                   'photo_trees_without_crown': len(gaps), 'photos': len(views)}
        report = {'producer': PRODUCER, 'method': __doc__.split('\n\n')[2].strip(),
                  'parameters': {'canopy_m': CANOPY_M, 'reach_m': reach, 'voxel_m': VOXEL_M, 'scatter_min': SCATTER_MIN,
                                 'chm_m': CHM_M, 'top_window_m': TOP_WINDOW_M, 'merge_drop_m': MERGE_DROP_M,
                                 'radius_percentile': RADIUS_PCT, 'profile_m': PROFILE_M, 'photo_range_m': PHOTO_RANGE_M},
                  'summary': summary, 'trees': kept, 'not_trees': dropped, 'not_crowns': facts['rejected'],
                  'photo_trees_without_crown': gaps[:40],
                  'top_view': png.name, 'review': review.name}
        write_new_json(out, report)
        log('specs', 'trees_complete', out=out_rel, **{k: v for k, v in summary.items() if k != 'shapes'})
        return report
    except Exception as e:
        log('specs', 'trees_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def lines(report, out_rel):
    s = report['summary']
    out = [f'tree crowns in the LiDAR within {s["reach_m"]:g} m of the drive -> {out_rel} (+ .png top view, _review.jpg)',
           f'{s["trees"]} trees ({s["trunks_from_lidar"]} with a LiDAR trunk; shapes ' +
           ', '.join(f'{k} {v}' for k, v in s['shapes'].items() if v) + f'), median {s["median_photo_tree_share"]} of their '
           f'outline on the photos\' tree masks; {s["not_trees"]} crowns the photos do not call tree (under `not_trees`)',
           'trees (height, radius, shape, crown centre from the trunk, photo share):']
    for t in report['trees'][:15]:
        out.append(f'  {t["id"]}: {t["height"]:g} m, r {t["radius"]:g} m, {t["crown_shape"]}, crown {t["trunk_offset_m"]:g} m '
                   f'from the trunk ({t["trunk"]}), photos {t["photo_tree_share"] if t["photo_tree_share"] is not None else "-"}')
    if len(report['trees']) > 15:
        out.append(f'  ... {len(report["trees"]) - 15} more in the JSON')
    out.append(f'{s["photo_trees_without_crown"]} photo tree regions no crown covers (under `photo_trees_without_crown`: '
               'trees beyond the LiDAR or missed; place them yourself)')
    out.append(f'check {report["review"]}; copy the `trees` you keep into the street spec\'s objects (they carry crown_xy, '
               'crown_profile and crown_shape)')
    return out


def main():
    ap = argparse.ArgumentParser(description='Every tree crown in the LiDAR along the drive, measured, as tree specs')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/static/trees_v001.json')
    ap.add_argument('--reach', type=float, default=REACH_M, help=f'metres from the drive (default {REACH_M:g})')
    ap.add_argument('--every', type=int, default=4, help='every n-th keyframe photo for the check (default 4)')
    a = ap.parse_args()
    require_project(a.run)
    try:
        rep = trees(pathlib.Path(a.run).resolve(), a.out, a.reach, a.every)
    except TreesError as e:
        raise SystemExit(f'astra trees: {e}')
    print('\n'.join(lines(rep, a.out)))


if __name__ == '__main__':
    main()
