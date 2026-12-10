"""walls: the street walls the LiDAR sees along the drive, the open ground between them (side streets, driveways,
plazas) and a proposed building front on each wall (features lidar_openings and lidar_fronts).

    python -m toolkit.walls --run RUN_DIR --planes derived/buildings/facade_planes_vNNN.json --out derived/buildings/walls_vNNN.json

Openings (lidar_openings). From every metre of the drive (the cameras' path, continued EXTEND_M past its ends), a ray
goes out to each side over the fused LiDAR in CELL_M cells (heights above the measured ground). Along a ray a cell is
*tall* (a return TALL_M or higher), *ground* (returns, none above GROUND_MAX_M) or neither. The ray's wall is its first
tall cell with no ground seen in the BEHIND_M window beyond it (the LiDAR cannot see the ground behind a wall; it can
behind a tree, a pole or a sign). The street wall line on each side is the running median of those walls over
FRONT_WINDOW_M. A metre is *open* where the ray's wall lies more than OPEN_BEYOND_M past the line (or there is none)
and the LiDAR saw ground at least SEEN_BEYOND_M past the line; *not seen* where it saw no such ground (never open).
Every stretch of open metres (one-metre holes merged, single metres dropped as noise) is an opening: its side, its
start and end along the drive (s, metres from the first camera), width, the wall line's distance, how deep it stays
open, its direction against the street's perpendicular, the ground polygon it covers (polygon_xy, OPENING_EDGE_M in
from its ends) and the fronts beside it. There is no minimum width: which openings are streets the photos decide
(astra photo-check).

Fronts (lidar_fronts). Every wall segment of the facade planes (astra facade-planes splits each plane where the LiDAR
sees no wall) that runs along the drive (within PARALLEL_DEG) between FRONT_DIST_M from it becomes a proposed building
front: its start and end (in drive order), width, the inward direction, a depth where a side wall (a segment across
it) starts at one of its ends (else null: from the photos, else common sense), and the highest wall return above the
ground (a lower bound: the roof can be above the LiDAR's view). `behind` names a nearer front that hides most of it.
`in_front_of` names a longer wall more than 2 m behind it over most of its stretch (a tree row, a kiosk, an awning:
look before building on it). A segment is a front only where at least WALL_SUPPORT of the rays along it end at it (the LiDAR sees no ground behind
a wall; it does behind a tree crown); of parallel fronts within DUPLICATE_M, the one with most points stays. An open
stretch with a front across THROUGH_SHARE of its mouth is not an opening (the LiDAR saw through glass or an open ground
floor): it is listed under `through_walls`.

The gate (gate(), feature lidar_openings): the build and specs check refuse a building whose footprint stands in an
opening (more than OVERLAP_M2 and OVERLAP_ALONG_M along the street) unless that opening's photo-check verdict is
`not_open`; with photo_check, also an opening without a verdict and a building on a LiDAR front without a
`confirmed` verdict of its current footprint. The audit (check(), feature lidar_fronts) reports per building its
LiDAR wall share and the openings it stands in, and every LiDAR front stretch no building stands on.
"""
import argparse
import hashlib
import json
import math
import pathlib
import sys

import numpy as np

from toolkit.runtime import CAMERA_SPECS, RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.walls'
OPENINGS_FEATURE, FRONTS_FEATURE, PHOTO_FEATURE = 'lidar_openings', 'lidar_fronts', 'photo_check'
CELL_M = 0.5
TALL_M, GROUND_MAX_M = 3.0, 1.2
RAY_MIN_M, RAY_MAX_M, RAY_STEP_M = 1.5, 45.0, 0.5
LANES_M = (-0.5, 0.0, 0.5)
BEHIND_M = (1.0, 6.0)
FRONT_WINDOW_M, FRONT_MIN_RAYS = 20.0, 4
OPEN_BEYOND_M, SEEN_BEYOND_M = 4.0, 6.0  # a recess (an entrance, a forecourt step) is shallower than SEEN_BEYOND_M
EXTEND_M = 15.0
OPENING_EDGE_M, OPENING_DEPTH_CAP_M = 0.5, 15.0
PARALLEL_DEG, CROSS_DEG = 30.0, 70.0
FRONT_DIST_M, FRONT_MIN_LEN_M = (2.0, 45.0), 3.0
SIDE_JOIN_M = 2.5
WALL_SUPPORT = 0.25        # a front: at least this share of the rays along it end at it (no ground seen behind)
WALL_SUPPORT_M = 1.5
DUPLICATE_M = 1.5          # parallel fronts this close over most of their length: one wall
THROUGH_SHARE = 0.6        # an open stretch with a front across this much of its mouth: seen through (glass, arcades)
OVERLAP_M2, OVERLAP_ALONG_M = 5.0, 1.0
MATCH_DEG, MATCH_DIST_M = 15.0, 2.0
UNCOVERED_M = 3.0


class WallsError(RuntimeError):
    pass


# -- geometry ---------------------------------------------------------------------------------------------------------

def poly_area(p):
    p = np.asarray(p, float)
    if len(p) < 3:
        return 0.0
    return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))


def _ccw(p):
    p = np.asarray(p, float)
    s = float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    return p if s >= 0 else p[::-1]


def clip(subject, convex):
    """Sutherland-Hodgman: the part of polygon `subject` inside the convex polygon `convex` (both [[x, y], ...])."""
    out = [tuple(v) for v in np.asarray(subject, float)]
    c = _ccw(convex)
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        inside = lambda q: (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) >= -1e-9  # noqa: E731
        inp, out = out, []
        if not inp:
            break
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            if inside(q):
                if not inside(p):
                    out.append(_cross(p, q, a, b))
                out.append(q)
            elif inside(p):
                out.append(_cross(p, q, a, b))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 2))


def _cross(p, q, a, b):
    x1, y1, x2, y2, x3, y3, x4, y4 = *p, *q, *a, *b
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        return q
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def footprint(spec):
    """A building spec's footprint corners (world xy): footprint_xy when it has one, else its box (as the build)."""
    if isinstance(spec.get('footprint_xy'), list) and len(spec['footprint_xy']) >= 4:
        return np.array(spec['footprint_xy'], float)
    st, t, n = (np.array(spec[k], float) for k in ('front_start_xy', 'front_tangent_xy', 'inward_xy'))
    return np.array([st, st + t * spec['width_m'], st + t * spec['width_m'] + n * spec['depth_m'], st + n * spec['depth_m']])


def footprint_key(spec):
    """What a photo-check verdict of a building is bound to: its footprint and height, rounded to 10 cm."""
    fp = np.round(footprint(spec), 1).tolist()
    return hashlib.sha256(json.dumps([fp, round(float(spec.get('height_m', 0)), 1)]).encode()).hexdigest()[:16]


def buildings(run, inventory_rel):
    """[(id, spec, footprint)] of an inventory's buildings (specs that cannot be read are left to specs check)."""
    out = []
    try:
        inv = json.loads((run / inventory_rel).read_text()).get('objects', [])
    except (OSError, ValueError, AttributeError):
        return out
    for o in inv:
        try:
            spec = json.loads((run / o['path']).read_text())
            out.append((o['id'], spec, footprint(spec)))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


# -- the LiDAR and the drive ------------------------------------------------------------------------------------------

class Heights:
    """The fused LiDAR as CELL_M cells: the highest return above the measured ground and the return count per cell."""

    def __init__(self, run):
        from toolkit.ground import Ground
        p = np.load(run / 'derived/geometry/static_fused_v001.npz')['points']
        h = p[:, 2] - Ground.load(run).z(p[:, 0], p[:, 1])
        self.points, self.h = p, h
        self.lo = np.floor(p[:, :2].min(0) / CELL_M).astype(int) - 2
        ij = np.floor(p[:, :2] / CELL_M).astype(int) - self.lo
        shape = tuple(ij.max(0) + 3)
        self.maxh = np.full(shape, -np.inf, np.float32)
        np.maximum.at(self.maxh, (ij[:, 0], ij[:, 1]), h.astype(np.float32))
        self.count = np.zeros(shape, np.int32)
        np.add.at(self.count, (ij[:, 0], ij[:, 1]), 1)

    def at(self, xy):
        """(max height, count) at world points (..., 2); outside the grid: (-inf, 0)."""
        ij = np.floor(np.asarray(xy, float) / CELL_M).astype(int) - self.lo
        ok = (ij[..., 0] >= 0) & (ij[..., 1] >= 0) & (ij[..., 0] < self.maxh.shape[0]) & (ij[..., 1] < self.maxh.shape[1])
        i, j = np.where(ok, ij[..., 0], 0), np.where(ok, ij[..., 1], 0)
        return np.where(ok, self.maxh[i, j], -np.inf), np.where(ok, self.count[i, j], 0)


def drive(run, step=1.0):
    """The drive as stations every `step` m: positions (n, 2), unit tangents, left normals, s (m from the first camera;
    EXTEND_M before and after it continue along the end tangents)."""
    cams = json.loads((run / CAMERA_SPECS).read_text())
    fr = sorted(cams['cameras'][cams['camera_order'][0]]['frames'], key=lambda f: f['timestamp_us'])
    xy = np.array([np.array(f['world_from_cv'], float)[:2, 3] for f in fr])
    keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 0.05]
    xy = xy[keep]
    if len(xy) < 2:
        raise WallsError('the cameras do not move: no drive to look along')
    k = min(5, len(xy))  # light smoothing of the path, ends kept
    sm = np.array([xy[max(0, i - k // 2):i + k // 2 + 1].mean(0) for i in range(len(xy))])
    sm[0], sm[-1] = xy[0], xy[-1]
    seg = np.linalg.norm(np.diff(sm, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    s = np.arange(-EXTEND_M, cum[-1] + EXTEND_M + 1e-6, step)
    t0 = (sm[1] - sm[0]) / max(seg[0], 1e-9)
    t1 = (sm[-1] - sm[-2]) / max(seg[-1], 1e-9)
    pos = np.c_[np.interp(s, cum, sm[:, 0]), np.interp(s, cum, sm[:, 1])]
    pos[s < 0] = sm[0] + np.outer(s[s < 0], t0)
    pos[s > cum[-1]] = sm[-1] + np.outer(s[s > cum[-1]] - cum[-1], t1)
    tan = np.gradient(pos, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    normal = np.c_[-tan[:, 1], tan[:, 0]]
    return pos, tan, normal, s


def scan(heights, pos, normal, tan):
    """Per station and side (0 left, 1 right): the ray's wall distance W (inf: none) and farthest ground G (nan: none)."""
    d = np.arange(RAY_MIN_M, RAY_MAX_M + 1e-6, RAY_STEP_M)
    W = np.full((len(pos), 2), np.inf)
    G = np.full((len(pos), 2), np.nan)
    lo, hi = int(BEHIND_M[0] / RAY_STEP_M), int(BEHIND_M[1] / RAY_STEP_M)
    for side, sign in enumerate((1.0, -1.0)):
        pts = (pos[:, None, None, :] + sign * normal[:, None, None, :] * d[None, :, None, None]
               + tan[:, None, None, :] * np.array(LANES_M)[None, None, :, None])
        mh, cnt = heights.at(pts)
        seen = cnt > 0
        tall = (mh >= TALL_M).any(axis=2)
        ground = seen.any(axis=2) & ~((mh >= GROUND_MAX_M) & seen).any(axis=2)
        cg = np.c_[np.zeros(len(pos)), np.cumsum(ground, axis=1)]
        n = len(d)
        for k in range(n):  # wall: tall, and no ground seen just beyond it
            a, b = min(n, k + lo + 1), min(n, k + hi + 1)
            behind = cg[:, b] - cg[:, a]
            hit = tall[:, k] & (behind == 0) & np.isinf(W[:, side])
            W[hit, side] = d[k]
        for i in range(len(pos)):
            g = np.flatnonzero(ground[i] & (d < W[i, side]))
            if len(g):
                G[i, side] = d[g[-1]]
    return W, G


def wall_line(W, s):
    """The street wall's distance per station and side: the running median of the rays' walls (nan: no street wall)."""
    F = np.full(W.shape, np.nan)
    for side in range(2):
        w = W[:, side]
        fin = np.isfinite(w) & (w < RAY_MAX_M)
        if fin.sum() < FRONT_MIN_RAYS:
            continue
        overall = float(np.median(w[fin]))
        for i in range(len(s)):
            m = fin & (np.abs(s - s[i]) <= FRONT_WINDOW_M)
            F[i, side] = float(np.median(w[m])) if m.sum() >= FRONT_MIN_RAYS else overall
    return F


def _runs(flag):
    """[(a, b)] index runs of True (b inclusive): one-station holes merged, single stations dropped."""
    f = flag.copy()
    for i in range(1, len(f) - 1):
        if not f[i] and f[i - 1] and f[i + 1]:
            f[i] = True
    out, a = [], None
    for i, v in enumerate(np.r_[f, False]):
        if v and a is None:
            a = i
        elif not v and a is not None:
            if i - a >= 2:
                out.append((a, i - 1))
            a = None
    return out


# -- openings and fronts ----------------------------------------------------------------------------------------------

def openings(heights, pos, tan, normal, s, W, G, F):
    out = []
    for side, sign, name in ((0, 1.0, 'left'), (1, -1.0, 'right')):
        f = F[:, side]
        ok = np.isfinite(f)
        far = ~np.isfinite(W[:, side]) | (W[:, side] > f + OPEN_BEYOND_M)
        seen_past = np.nan_to_num(G[:, side], nan=-1) >= f + SEEN_BEYOND_M
        is_open = ok & far & seen_past
        for a, b in _runs(is_open):
            line = float(np.median(f[a:b + 1]))
            reach = np.minimum(np.where(np.isfinite(W[a:b + 1, side]), W[a:b + 1, side], RAY_MAX_M), G[a:b + 1, side])
            depth = float(np.median(reach - f[a:b + 1]))
            dcap = min(max(depth, 2.0), OPENING_DEPTH_CAP_M)
            ia, ib = a, b  # station k stands for the metre [s_k - 0.5, s_k + 0.5]; the polygon ends OPENING_EDGE_M inside
            ea = pos[ia] + tan[ia] * (OPENING_EDGE_M - 0.5)
            eb = pos[ib] - tan[ib] * (OPENING_EDGE_M - 0.5)
            na, nb = sign * normal[ia], sign * normal[ib]
            poly = [ea + na * (line - 1.5), eb + nb * (line - 1.5), eb + nb * (line + dcap), ea + na * (line + dcap)]
            mid = (a + b) // 2
            into = sign * normal[mid]
            angle = _angle(heights, pos[a:b + 1], tan[a:b + 1], sign * normal[a:b + 1], line, dcap)
            if angle is not None:
                c, sn = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                into = np.array([c * into[0] - sn * into[1], sn * into[0] + c * into[1]])
            out.append({'side': name, 's_range': [round(float(s[a]) - 0.5, 1), round(float(s[b]) + 0.5, 1)],
                        'width_m': round(float(s[b] - s[a]) + 1.0, 1), 'wall_line_m': round(line, 1),
                        'open_depth_m': round(depth, 1), 'angle_deg': None if angle is None else round(angle, 0),
                        'center_xy': np.round(pos[mid] + sign * normal[mid] * (line + dcap / 2), 2).tolist(),
                        'into_xy': np.round(into, 3).tolist(),
                        'polygon_xy': np.round(np.array(poly), 2).tolist()})
    out.sort(key=lambda o: (o['s_range'][0], o['side']))
    for k, o in enumerate(out):
        o['id'] = f'O{k + 1}'
    return [{'id': o.pop('id'), **o} for o in out]


def _angle(heights, pos, tan, out_n, line, depth):
    """The opening's direction against the street's perpendicular (deg, + towards the drive's direction): from where
    its ground lies near the wall line and deeper in."""
    if depth < 4:
        return None
    rows = []
    for dd in (line + 1.0, line + depth * 0.9):
        pts = pos + out_n * dd
        _, cnt = heights.at(pts)
        mh, _ = heights.at(pts)
        g = (cnt > 0) & (mh < GROUND_MAX_M)
        if g.sum() < 2:
            return None
        rows.append(float(np.mean(np.flatnonzero(g))))
    shift = rows[1] - rows[0]  # stations (m) along the drive
    return math.degrees(math.atan2(shift, depth * 0.9 - 1.0))


def _station(pos, xy):
    return int(np.argmin(np.linalg.norm(pos - np.asarray(xy, float)[None], axis=1)))


def _s_of(pos, tan, s, xy):
    i = _station(pos, xy)
    return float(s[i] + (np.asarray(xy, float) - pos[i]) @ tan[i])


def fronts(run, planes, heights, pos, tan, normal, s, W):
    from toolkit.ground import Ground
    ground = Ground.load(run)
    segs = [g for p in planes for g in p.get('segments', [])]
    rows = []
    for g in segs:
        e = np.array(g['endpoints_xy'], float)
        length = float(np.linalg.norm(e[1] - e[0]))
        if length < FRONT_MIN_LEN_M:
            continue
        mid = e.mean(0)
        i = _station(pos, mid)
        u = (e[1] - e[0]) / length
        if abs(float(u @ tan[i])) < math.cos(math.radians(PARALLEL_DEG)):
            continue
        off = float((mid - pos[i]) @ normal[i])
        if not FRONT_DIST_M[0] <= abs(off) <= FRONT_DIST_M[1]:
            continue
        sign = 1.0 if off > 0 else -1.0
        sa, sb = _s_of(pos, tan, s, e[0]), _s_of(pos, tan, s, e[1])
        rays = (s >= min(sa, sb)) & (s <= max(sa, sb))
        wcol = W[rays, 0 if sign > 0 else 1]
        support = float((np.abs(wcol - abs(off)) <= WALL_SUPPORT_M).mean()) if rays.any() else 0.0
        if support < WALL_SUPPORT:
            continue
        start, end = (e[0], e[1]) if sa <= sb else (e[1], e[0])
        t = (end - start) / length
        inward = np.array([-t[1], t[0]])
        if inward @ (sign * normal[i]) < 0:
            inward = -inward
        depth, side_walls = None, []
        for h in segs:
            if h is g:
                continue
            f2 = np.array(h['endpoints_xy'], float)
            l2 = float(np.linalg.norm(f2[1] - f2[0]))
            if l2 < 2.0:
                continue
            v = (f2[1] - f2[0]) / l2
            if abs(float(v @ t)) > math.cos(math.radians(CROSS_DEG)):
                continue
            for corner in (start, end):
                near = min(np.linalg.norm(f2 - corner, axis=1))
                along = (f2 - corner) @ inward
                lat = (f2 - corner) @ t
                touches = near <= SIDE_JOIN_M or (abs(float(np.mean(lat))) <= SIDE_JOIN_M and along.min() <= SIDE_JOIN_M)
                if touches and along.max() >= 3.0:
                    depth = max(depth or 0.0, float(along.max()))
                    side_walls.append(h['id'])
        z_top = g['z_percentile'][3]
        h_seen = float(z_top - ground.z(float(mid[0]), float(mid[1])))
        rows.append({'segment': g['id'], 'side': 'left' if sign > 0 else 'right',
                     's_range': [round(float(min(sa, sb)), 1), round(float(max(sa, sb)), 1)],
                     'start_xy': np.round(start, 2).tolist(), 'end_xy': np.round(end, 2).tolist(),
                     'tangent_xy': np.round(t, 4).tolist(), 'inward_xy': np.round(inward, 4).tolist(),
                     'width_m': round(length, 2), 'distance_m': round(abs(off), 1),
                     'depth_m': None if depth is None else round(depth, 1), 'depth_from': sorted(set(side_walls)),
                     'height_seen_m': round(h_seen, 1), 'point_count': g['point_count'], 'wall_support': round(support, 2)})
    keep = []
    for r in sorted(rows, key=lambda r: -r['point_count']):  # parallel duplicates of one wall: the best-supported stays
        a, b = r['s_range']
        if any(q['side'] == r['side'] and abs(q['distance_m'] - r['distance_m']) <= DUPLICATE_M
               and min(b, q['s_range'][1]) - max(a, q['s_range'][0]) > 0.6 * max(b - a, 1e-6) for q in keep):
            continue
        keep.append(r)
    rows = keep
    rows.sort(key=lambda r: (r['s_range'][0], r['side']))
    for k, r in enumerate(rows):
        r['id'] = f'F{k + 1}'
    for r in rows:  # a nearer front over most of this one's stretch hides it
        a, b = r['s_range']
        r['behind'] = next((q['id'] for q in rows if q is not r and q['side'] == r['side'] and q['distance_m'] < r['distance_m'] - 3
                            and min(b, q['s_range'][1]) - max(a, q['s_range'][0]) > 0.5 * (b - a)), None)
        r['in_front_of'] = next((q['id'] for q in rows if q is not r and q['side'] == r['side'] and q['distance_m'] > r['distance_m'] + 2
                                 and q['width_m'] > r['width_m'] and min(b, q['s_range'][1]) - max(a, q['s_range'][0]) > 0.8 * (b - a)), None)
    return [{'id': r.pop('id'), **r} for r in rows]


def through(ops, frs):
    """(openings, through_walls): open stretches with a LiDAR front across most of their mouth are not openings."""
    keep, gone = [], []
    for o in ops:
        a, b = o['s_range']
        cover = sum(max(0.0, min(b, r['s_range'][1]) - max(a, r['s_range'][0])) for r in frs
                    if r['side'] == o['side'] and not r.get('behind') and abs(r['distance_m'] - o['wall_line_m']) <= 3.0)
        (gone if cover >= THROUGH_SHARE * (b - a) else keep).append(o)
    for k, o in enumerate(keep):
        o['id'] = f'O{k + 1}'
    for o in keep:
        a, b = o['s_range']
        o['fronts_beside'] = [r['id'] for r in frs if r['side'] == o['side'] and not r.get('behind')
                              and (abs(r['s_range'][1] - a) <= 3 or abs(r['s_range'][0] - b) <= 3)]
    for r in frs:
        a, b = r['s_range']
        r['openings_beside'] = [o['id'] for o in keep if o['side'] == r['side']
                                and (abs(o['s_range'][0] - b) <= 3 or abs(o['s_range'][1] - a) <= 3)]
    return keep, [{'side': o['side'], 's_range': o['s_range'], 'width_m': o['width_m']} for o in gone]


def plan_view(heights, pos, s, ops, frs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p, h = heights.points, heights.h
    lo, hi = pos.min(0) - RAY_MAX_M, pos.max(0) + RAY_MAX_M
    m = (p[:, 0] > lo[0]) & (p[:, 0] < hi[0]) & (p[:, 1] > lo[1]) & (p[:, 1] < hi[1])
    span = hi - lo
    fig, ax = plt.subplots(figsize=(14, max(6, 14 * span[1] / max(span[0], 1))))
    o = np.argsort(h[m])
    ax.scatter(p[m][o, 0], p[m][o, 1], c=np.clip(h[m][o], -1, 15), s=.3, cmap='turbo', vmin=-1, vmax=15)
    ax.plot(pos[:, 0], pos[:, 1], 'k-', lw=1)
    for k in range(0, len(s), 20):
        ax.text(pos[k, 0], pos[k, 1], f'{s[k]:.0f}', fontsize=7)
    box = dict(fc='black', alpha=.7, pad=1, ec='none')
    for q in ops:
        poly = np.array(q['polygon_xy'] + q['polygon_xy'][:1])
        ax.plot(poly[:, 0], poly[:, 1], color='yellow', lw=2, ls='--')
        ax.text(*q['center_xy'], q['id'], color='yellow', fontsize=10, weight='bold', bbox=box, ha='center')
    for r in frs:
        e = np.array([r['start_xy'], r['end_xy']])
        ax.plot(e[:, 0], e[:, 1], color='magenta', lw=2.5)
        ax.text(*e.mean(0), r['id'], color='magenta', fontsize=9, weight='bold', bbox=box, ha='center')
    ax.set_aspect('equal')
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_title('LiDAR heights; drive (black, s every 20 m); openings (yellow O); proposed fronts (magenta F)')
    fig.savefig(path, dpi=80, bbox_inches='tight')
    plt.close(fig)


def walls(run_dir, planes_rel, out_rel):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    if not feature_enabled(OPENINGS_FEATURE, run):
        raise WallsError(f'`astra walls` is not part of this trial\'s toolkit version ({OPENINGS_FEATURE} is off)')
    out = run / out_rel
    if out.exists():
        raise WallsError(f'{out_rel} exists; never overwrite: choose a new version')
    planes = json.loads((run / planes_rel).read_text())
    if not any('segments' in p for p in planes):
        raise WallsError(f'{planes_rel} has no wall segments: run astra facade-planes again (it splits each plane where '
                         f'the LiDAR sees no wall)')
    log('specs', 'walls_start', planes=planes_rel, out=out_rel)
    heights = Heights(run)
    pos, tan, normal, s = drive(run)
    W, G = scan(heights, pos, normal, tan)
    F = wall_line(W, s)
    ops = openings(heights, pos, tan, normal, s, W, G, F)
    frs = fronts(run, planes, heights, pos, tan, normal, s, W)
    ops, seen_through = through(ops, frs)
    if not feature_enabled(FRONTS_FEATURE, run):
        frs = []
    sheet = out.with_name(out.stem + '_plan.png')
    plan_view(heights, pos, s, ops, frs, sheet)
    seen = {name: {'street_wall_m': int(np.isfinite(F[:, k]).sum()),
                   'not_seen_m': int((np.isfinite(F[:, k]) & ~(np.nan_to_num(G[:, k], nan=-1) >= F[:, k] + SEEN_BEYOND_M)
                                      & (~np.isfinite(W[:, k]) | (W[:, k] > F[:, k] + OPEN_BEYOND_M))).sum())}
            for k, name in enumerate(('left', 'right'))}
    report = {'producer': PRODUCER, 'planes': planes_rel, 'drive_m': [round(float(s[0]), 1), round(float(s[-1]), 1)],
              'sides': seen, 'openings': ops, 'fronts': frs, 'through_walls': seen_through, 'plan_view': sheet.name,
              'note': 'openings: no minimum width; the photos decide what each one is (astra photo-check). fronts: '
                      'depth null where no side wall is seen; height_seen_m is a lower bound.'}
    write_new_json(out, report)
    log('specs', 'walls_complete', out=out_rel, openings=len(ops), fronts=len(frs))
    return report


# -- the gate and the audit -------------------------------------------------------------------------------------------

def overlap(fp, opening):
    """(area m2, length along the street m) of a footprint inside an opening's polygon."""
    part = clip(fp, opening['polygon_xy'])
    if not len(part):
        return 0.0, 0.0
    poly = np.array(opening['polygon_xy'], float)
    along = poly[1] - poly[0]
    if np.linalg.norm(along) < 1e-6:
        along = poly[2] - poly[3]
    along /= max(np.linalg.norm(along), 1e-9)
    proj = part @ along
    return poly_area(part), float(proj.max() - proj.min())


def match_front(spec, frs):
    """The proposed LiDAR front a building's front lies on (same line, overlapping), and the overlap (m)."""
    a = np.array(spec['front_start_xy'], float)
    t = np.array(spec['front_tangent_xy'], float)
    b = a + t * float(spec['width_m'])
    best = (None, 0.0)
    for r in frs:
        u = np.array(r['tangent_xy'], float)
        if abs(float(u @ t)) < math.cos(math.radians(MATCH_DEG)):
            continue
        p0 = np.array(r['start_xy'], float)
        nrm = np.array([-u[1], u[0]])
        if abs(float(((a + b) / 2 - p0) @ nrm)) > MATCH_DIST_M:
            continue
        lo, hi = sorted([float((a - p0) @ u), float((b - p0) @ u)])
        ov = min(hi, r['width_m']) - max(lo, 0.0)
        if ov > best[1]:
            best = (r, ov)
    return best if best[1] >= 1.0 else (None, 0.0)


def _walls_file(run, recipe):
    rel = recipe.get('walls')
    if not rel or not (run / rel).is_file():
        return rel, None
    return rel, json.loads((run / rel).read_text())


def gate(run, recipe):
    """What stops a build (lidar_openings; photo_check): [problem, ...]."""
    run = pathlib.Path(run)
    if not feature_enabled(OPENINGS_FEATURE, run):
        return ['walls: not part of this trial\'s toolkit version (lidar_openings is off)'] if recipe.get('walls') else []
    rel, W = _walls_file(run, recipe)
    if not rel:
        return ['walls missing: run astra walls (after astra facade-planes) and name its file in the recipe as "walls"']
    if W is None:
        return [f'walls: {rel} not found']
    from toolkit import photo_check as pc
    photo = feature_enabled(PHOTO_FEATURE, run)
    out = []
    blds = buildings(run, recipe['buildings']) if recipe.get('buildings') else []
    for o in W['openings']:
        v = pc.verdict(run, pc.opening_key(rel, o['id']))
        if photo and v is None:
            out.append(f'opening {o["id"]} ({o["side"]}, {o["s_range"][0]:g}-{o["s_range"][1]:g} m along the drive): no photo '
                       f'check: astra photo-check --run <project> --walls {rel} --item {o["id"]}, then record what the '
                       f'photos show (--verdict street|driveway|plaza|not_open)')
        if v is not None and v['verdict'] == 'not_open':
            continue
        for bid, spec, fp in blds:
            area, along = overlap(fp, o)
            if area > OVERLAP_M2 and along > OVERLAP_ALONG_M:
                out.append(f'{bid} stands in opening {o["id"]} ({o["side"]}, {o["s_range"][0]:g}-{o["s_range"][1]:g} m along the '
                           f'drive{", verdict " + v["verdict"] if v else ""}): {along:.1f} m along the street, {area:.0f} m2. '
                           f'End it at the opening\'s edge, or, if the photos show a building there, record verdict '
                           f'not_open for {o["id"]} with astra photo-check')
    if photo:
        for bid, spec, fp in blds:
            if not all(k in spec for k in ('front_start_xy', 'front_tangent_xy', 'width_m')):
                continue
            r, _ = match_front(spec, W.get('fronts', []))
            if r is None:
                continue
            v = pc.verdict(run, pc.building_key(bid))
            if v is None or v['verdict'] != 'confirmed' or v.get('footprint_key') != footprint_key(spec):
                why = ('no photo check' if v is None else f'its last verdict is {v["verdict"]}' if v['verdict'] != 'confirmed'
                       else 'its footprint changed since it was confirmed')
                out.append(f'{bid} (on LiDAR front {r["id"]}): {why}: astra photo-check --run <project> --walls {rel} '
                           f'--building {bid}, then --verdict confirmed (or change the spec and check it again)')
    return out


def check(run, recipe_rel, inventory_rel, out_rel, log=None):
    """The audit's LiDAR-walls report (lidar_fronts): per building its LiDAR wall share, its LiDAR front and how far its
    ends are from that front's, the openings it stands in; every LiDAR front stretch no building stands on."""
    run = pathlib.Path(run)
    recipe = json.loads((run / recipe_rel).read_text()) if recipe_rel else {}
    rel, W = _walls_file(run, recipe)
    if W is None:
        raise WallsError('the recipe names no walls file (astra walls)')
    from toolkit import photo_check as pc
    heights = Heights(run)
    blds = buildings(run, inventory_rel)
    frs, ops = W.get('fronts', []), W.get('openings', [])
    rows, problems = [], []
    covered = {r['id']: [] for r in frs}
    for bid, spec, fp in blds:
        row = {'building': bid}
        if all(k in spec for k in ('front_start_xy', 'front_tangent_xy', 'width_m')):
            a = np.array(spec['front_start_xy'], float)
            t = np.array(spec['front_tangent_xy'], float)
            n = np.array(spec.get('inward_xy', [-t[1], t[0]]), float)
            L = float(spec['width_m'])
            u = np.arange(0.25, max(L, 0.5), 0.5)
            samples = a[None] + np.outer(u, t)
            near = [heights.at(samples + n[None] * o) for o in (-0.5, 0.0, 0.5)]
            wall = np.any([mh >= TALL_M for mh, _ in near], axis=0)
            seen = np.any([heights.at(samples + n[None] * o)[1] > 0 for o in (-3, -1.5, 0, 1.5, 3)], axis=0)
            row['front_m'] = round(L, 1)
            row['lidar_wall_share'] = round(float(wall.mean()), 2) if seen.any() else None
            if not seen.any():
                row['photo_only'] = True
            r, ov = match_front(spec, frs)
            if r is not None:
                p0, uu = np.array(r['start_xy'], float), np.array(r['tangent_xy'], float)
                lo, hi = sorted([float((a - p0) @ uu), float((a + t * L - p0) @ uu)])
                covered[r['id']].append((max(lo, 0.0), min(hi, r['width_m'])))
                row.update(lidar_front=r['id'], beyond_front_m=round(max(0.0, -lo) + max(0.0, hi - r['width_m']), 1))
                if row['beyond_front_m'] > 2.0:
                    problems.append({'building': bid, 'text': f'`{bid}` runs {row["beyond_front_m"]:g} m past the ends of its LiDAR front '
                                     f'{r["id"]} ({r["side"]}, {r["s_range"][0]:g}-{r["s_range"][1]:g} m along the drive)',
                                     'fix': f'start and end it where {r["id"]} does (split a front between buildings at the photos\' seams)'})
            elif row.get('lidar_wall_share') is not None and row['lidar_wall_share'] < 0.5 and not row.get('photo_only'):
                problems.append({'building': bid, 'text': f'`{bid}`: only {row["lidar_wall_share"]:.0%} of its front has a LiDAR wall '
                                 f'behind it and it is on no LiDAR front', 'fix': 'move it onto the wall the LiDAR sees '
                                 '(astra walls fronts) or check it on the photos (astra photo-check --building)'})
        ins = []
        for o in ops:
            v = pc.verdict(run, pc.opening_key(rel, o['id']))
            area, along = overlap(fp, o)
            if area > OVERLAP_M2 and along > OVERLAP_ALONG_M and not (v and v['verdict'] == 'not_open'):
                ins.append({'opening': o['id'], 'along_m': round(along, 1), 'area_m2': round(area, 1)})
                problems.append({'building': bid, 'text': f'`{bid}` stands in opening {o["id"]} ({o["side"]}, {o["s_range"][0]:g}-'
                                 f'{o["s_range"][1]:g} m along the drive): {along:.1f} m along the street',
                                 'fix': f'end it at the opening\'s edge, or record verdict not_open for {o["id"]} if the photos show a building'})
        row['in_openings'] = ins
        rows.append(row)
    bare = []
    for r in frs:
        if r.get('behind') or r.get('in_front_of'):  # hidden, or in front of a longer wall (trees, kiosks, awnings)
            continue
        iv = sorted(covered[r['id']])
        gaps, x = [], 0.0
        for lo, hi in iv:
            if lo - x >= UNCOVERED_M:
                gaps.append((x, lo))
            x = max(x, hi)
        if r['width_m'] - x >= UNCOVERED_M:
            gaps.append((x, r['width_m']))
        for lo, hi in gaps:
            bare.append({'front': r['id'], 'from_m': round(lo, 1), 'to_m': round(hi, 1)})
            problems.append({'building': None, 'text': f'LiDAR front {r["id"]} ({r["side"]}, {r["s_range"][0]:g}-{r["s_range"][1]:g} m '
                             f'along the drive) has no building on {hi - lo:.0f} m of it ({lo:.0f}-{hi:.0f} m from its start)',
                             'fix': f'build the building whose wall it is there (astra photo-check --item {r["id"]})'})
    summary = {'buildings': len(rows), 'in_openings': sum(bool(r['in_openings']) for r in rows),
               'past_their_front': sum(1 for r in rows if (r.get('beyond_front_m') or 0) > 2.0),
               'bare_front_m': round(sum(b['to_m'] - b['from_m'] for b in bare), 1), 'walls': rel}
    report = {'producer': PRODUCER, 'summary': summary, 'buildings': rows, 'bare_fronts': bare, 'problems': problems}
    write_new_json(run / out_rel, report)
    if log:
        log('audit', 'lidar_walls', out=out_rel, **{k: v for k, v in summary.items() if k != 'walls'})
    return report


def main():
    ap = argparse.ArgumentParser(description='Street walls in the LiDAR, the open ground between them and a proposed front per wall')
    ap.add_argument('--run', required=True)
    ap.add_argument('--planes', required=True, help='astra facade-planes output (with wall segments)')
    ap.add_argument('--out', required=True, help='e.g. derived/buildings/walls_v001.json')
    a = ap.parse_args()
    require_project(a.run)
    try:
        r = walls(a.run, a.planes, a.out)
    except WallsError as e:
        sys.exit(f'astra walls: {e}')
    short = {'out': a.out, 'plan_view': r['plan_view'],
             'openings': [f'{o["id"]} {o["side"]} s {o["s_range"][0]:g}-{o["s_range"][1]:g} m, {o["width_m"]:g} m wide, open '
                          f'{o["open_depth_m"]:g} m deep' for o in r['openings']],
             'fronts': [f'{f["id"]} {f["side"]} s {f["s_range"][0]:g}-{f["s_range"][1]:g} m, {f["width_m"]:g} m, depth '
                        f'{f["depth_m"] if f["depth_m"] is not None else "not seen"}, LiDAR top {f["height_seen_m"]:g} m'
                        + (f', behind {f["behind"]}' if f['behind'] else '') + (f', in front of {f["in_front_of"]}' if f['in_front_of'] else '')
                        for f in r['fronts']]}
    print(json.dumps(short, indent=1))


if __name__ == '__main__':
    main()
