"""sidewalks: the raised ground the photos show (sidewalks, medians, islands) in street coordinates (feature
sidewalk_outlines).

    python -m toolkit.sidewalks --run RUN_DIR --out derived/static/sidewalk_outlines_v001.json [--every 4]
                                [--cameras CAM_FRONT ...] [--frames 0 4 8]

In every --every-th keyframe photo of every camera (default 4: 10 keyframes each), SAM3's "sidewalk" and "median" masks
(astra segment: computed once, then reused) are raised ground and outdoor3D's road mask is road; a pixel of any object
mask (a car, a pole, a barrier) is neither. Each pixel's ray meets the ground the LiDAR measured (a height map: per
DEM_CELL_M cell the 20 % height of the fused static LiDAR, smoothed over DEM_SMOOTH_M, so curbs, cross slope and gutters
are in it; empty cells filled from their neighbours, then from ingest's plane corrected along the street by its ground
profile) and counts only within RANGE_M of the camera: on nuScenes the photos' edges lay within 0.25 m (p90) of the
LiDAR's curb steps up to 15 m away, 2.4 m at 15-20 m (grazing rays, mask edges). Per STATION_M station along the street
and BIN_M bin across it, each photo votes once: raised or road. A bin is raised (road) with MIN_VIEWS votes or more, at least SHARE of them
raised (road).
Per station, the raised intervals across the street (MIN_WIDTH_M or wider). An edge against road moves to the LiDAR's
curb step where there is one (the 30 % height line of the fused static LiDAR rising by STEP_M or more within SNAP_M):
`source` lidar; else it stays where the photos put it: `source` photos. An interval whose inside the LiDAR measures less
than STEP_M above the photo-road beside it (FLUSH_SIDE_M on each side) is flush (a construction pad, a flush sidewalk):
listed under `flush`, not raised. Intervals that continue from station to station form strips.
A strip with road on both sides (a median, an island) is also written as one composite object (islands()): each edge a
straight line fitted along the street (bending or stepping only where BREAK_N or more stations in a row stay BREAK_M off
it), STATION_M pieces sharing their edges, the top at the street plane plus the LiDAR's curb rise.
Writes the JSON (summary, strips, islands, stations), an .npz beside it with the vote grid (read by the audit's check),
a .png top view (s to the right, t up: raised amber, road grey, edges at a LiDAR step black) and <out>_composites.json
(the medians and islands); never overwrites; logs.

check(): the audit's comparison (same feature). blender_modules/sidewalk_heights_v001 sampled the built
scene's top surface at the bins the photos label; a bin is raised in the scene RAISED_DZ above the scene's own road
nearby. Stretches where the two differ (MIN_STRETCH_W wide, MIN_STRETCH_L long, away from the photos' edges), with the
photos that see them -> outputs/validation/sidewalk_check_<tag>.json and .png. Reported, not pass/fail.
"""
import argparse
import json
import pathlib
import re
import sys

import numpy as np

from toolkit import ground as measured_ground
from toolkit import photo_stats as ps
from toolkit.runtime import NoGPUError, RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.sidewalks'
FEATURE = 'sidewalk_outlines'
PROMPTS = ('sidewalk', 'median')
CURB_M = 0.145  # the street spec's default curb height
RANGE_M = 15.0
DEM_CELL_M, DEM_SMOOTH_M, DEM_DZ_M, MARCH_M = 0.5, 1.0, 1.0, 0.25
STATION_M, BIN_M = 2.0, 0.25
MIN_VIEWS, SHARE, MIN_WIDTH_M = 2, 0.7, 0.5
STEP_M, SNAP_M, LIDAR_DZ_M, FLUSH_SIDE_M = 0.06, 1.0, 0.6, 2.0
RAISED_DZ = (0.07, 0.40)  # check: a scene bin this far above its road is raised; higher is an object's top
EDGE_TOL_M, MIN_STRETCH_W, MIN_STRETCH_L, ROAD_WINDOW_M = 0.5, 0.75, 4.0, 4.0
ISLAND_SHARE = 0.4  # a strip whose each edge meets road in this share of its stations is a median or island
BREAK_M, BREAK_N = 0.3, 3  # an edge bends or steps only where its measurements stay this far off its line this many stations
EDGE_WEIGHT = {'lidar': 1.0, 'photos': 0.5, 'unseen': 0.1}  # an edge at a LiDAR step, seen against road, hidden
ISLAND_CURB_M, EMBED_M, ISLAND_COLOR = (0.08, 0.25), 0.05, (0.45, 0.45, 0.43)


class SidewalksError(RuntimeError):
    pass


class Ground:
    """Road height: ingest's plane, corrected along the street by its ground profile (LiDAR heights on the ego path); the
    measured surface instead when ingest wrote one (measured_ground)."""

    def __init__(self, run):
        w = json.loads((pathlib.Path(run) / 'derived/geometry/world_v001.json').read_text())
        self.axis, self.lateral = np.array(w['street_axis_xy'], float), np.array(w['street_lateral_xy'], float)
        self.plane = np.array(w['ground_plane_z_from_local_xy'], float)
        self.surface = measured_ground.Ground.load(run, w)
        prof = sorted((p['x'] * self.axis[0] + p['y'] * self.axis[1], p['z'] - self.flat(p['x'], p['y']))
                      for p in w.get('ground_profile', []))
        self.ps, self.pz = (np.array([p[0] for p in prof]), np.array([p[1] for p in prof])) if prof else (np.zeros(1), np.zeros(1))

    def flat(self, x, y):
        return self.plane[0] * x + self.plane[1] * y + self.plane[2]

    def z(self, x, y):
        if self.surface.measured:
            return self.surface.z(x, y)
        return self.flat(x, y) + np.interp(x * self.axis[0] + y * self.axis[1], self.ps, self.pz)

    def st(self, xy):
        return xy @ np.stack([self.axis, self.lateral], 1)

    def xy(self, s, t):
        return s[..., None] * self.axis + t[..., None] * self.lateral


class Surface:
    """The ground the cameras see, from the fused static LiDAR: per DEM_CELL_M cell the 20 % height of its points within
    DEM_DZ_M of the ground model, smoothed over the measured cells (Gaussian of DEM_SMOOTH_M: single cells are noisy);
    empty cells filled from their neighbours (normalised Gaussian, growing), then from the ground model, which also holds
    outside the map."""

    def __init__(self, run, ground):
        from scipy.ndimage import gaussian_filter
        self.ground = ground
        xyz = np.load(pathlib.Path(run) / 'derived/geometry/static_fused_v001.npz')['points']
        xyz = xyz[np.abs(xyz[:, 2] - ground.z(xyz[:, 0], xyz[:, 1])) < DEM_DZ_M]
        self.lo = xyz[:, :2].min(0) - 1
        ij = np.floor((xyz[:, :2] - self.lo) / DEM_CELL_M).astype(int)
        self.shape = tuple(ij.max(0) + 2)
        g, z = ij[:, 0] * self.shape[1] + ij[:, 1], xyz[:, 2]
        order = np.lexsort((z, g))
        g, z = g[order], z[order]
        cells, start, count = np.unique(g, return_index=True, return_counts=True)
        dem = np.full(self.shape[0] * self.shape[1], np.nan)
        ok = count >= 3
        dem[cells[ok]] = z[start[ok] + ((count[ok] - 1) * 0.2).astype(int)]
        dem = dem.reshape(self.shape)
        self.measured = ~np.isnan(dem)
        sigma = DEM_SMOOTH_M / DEM_CELL_M
        w = gaussian_filter(self.measured.astype(float), sigma)
        dem = np.where(self.measured, gaussian_filter(np.where(self.measured, dem, 0.0), sigma) / np.maximum(w, 1e-9), np.nan)
        for sigma in (1, 2, 4, 8):
            hole = np.isnan(dem)
            if not hole.any():
                break
            w = gaussian_filter((~hole).astype(float), sigma)
            v = gaussian_filter(np.where(hole, 0.0, dem), sigma)
            dem = np.where(hole & (w > 0.05), v / np.maximum(w, 1e-9), dem)
        X, Y = (self.lo[:, None, None] + (np.indices(self.shape) + .5) * DEM_CELL_M)
        self.z = np.where(np.isnan(dem), ground.z(X, Y), dem)

    def at(self, x, y):
        i = ((x - self.lo[0]) / DEM_CELL_M).astype(np.int32)
        j = ((y - self.lo[1]) / DEM_CELL_M).astype(np.int32)
        inside = (x >= self.lo[0]) & (i < self.shape[0]) & (y >= self.lo[1]) & (j < self.shape[1])
        out = self.z[np.clip(i, 0, self.shape[0] - 1), np.clip(j, 0, self.shape[1] - 1)]
        if not inside.all():
            out[~inside] = self.ground.z(x[~inside], y[~inside])
        return out

    def hit(self, o, d, reach):
        """Where rays from o along d first meet the surface within `reach` metres (horizontal): (points, found)."""
        h = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
        steps = np.arange(int(reach / MARCH_M) + 1) * MARCH_M
        pts, found = np.full((len(d), 3), np.nan), np.zeros(len(d), bool)
        for a in range(0, len(d), 4096):
            dd = d[a:a + 4096]
            r = steps[None, :] / h[a:a + 4096, None]
            x, y, zr = o[0] + r * dd[:, :1], o[1] + r * dd[:, 1:2], o[2] + r * dd[:, 2:]
            f = zr - self.at(x, y)
            below = f <= 0
            k = below.argmax(1)
            hit = below.any(1) & (k > 0)
            n = np.flatnonzero(hit)
            k = k[hit]
            f0, f1 = f[n, k - 1], f[n, k]
            rr = r[n, k - 1] + f0 / (f0 - f1) * (r[n, k] - r[n, k - 1])
            pts[a + n] = o + rr[:, None] * dd[n]
            found[a + n] = True
        return pts, found


def _views(run, every, cameras, frames):
    return [(c, f, k) for c, f, k in ps.keyframes(run, every if not frames else 1)
            if (not cameras or c in cameras) and (not frames or f['index'] in frames)]


def _votes(run, views, ground, surface):
    """Per view, the (station, bin) cells it saw raised and road (integer indices anchored at s = t = 0)."""
    cell = np.array([STATION_M, BIN_M])
    out = []
    for cam, frame, step in views:
        raised, road = ps.mask(run, cam, step, PROMPTS), ps.mask(run, cam, step, ('road',))
        if raised is None and road is None:
            continue
        shape = (raised if raised is not None else road).shape
        blocked = ps.mask(run, cam, step, ps.OBJECTS)
        blocked = blocked if blocked is not None else np.zeros(shape, bool)
        raised = raised & ~blocked if raised is not None else np.zeros(shape, bool)
        road = road & ~blocked & ~raised if road is not None else np.zeros(shape, bool)
        d, o = ps.rays(frame, shape)
        cells = {}
        for name, m in (('raised', raised), ('road', road)):
            p, ok = surface.hit(o, d[m], RANGE_M)
            cells[name] = np.unique(np.floor(ground.st(p[ok, :2]) / cell).astype(int), axis=0).reshape(-1, 2)
        out.append((f'{cam}/{frame["index"]:03d}', cells))
    return out


def _lidar_line(run, ground, s0, t0, shape):
    """Per cell, the 30 % height of the fused static LiDAR above the ground model (NaN under 3 points)."""
    xyz = np.load(pathlib.Path(run) / 'derived/geometry/static_fused_v001.npz')['points']
    st = ground.st(xyz[:, :2])
    dz = xyz[:, 2] - ground.z(xyz[:, 0], xyz[:, 1])
    i = np.floor(st[:, 0] / STATION_M).astype(int) - s0
    j = np.floor(st[:, 1] / BIN_M).astype(int) - t0
    keep = (np.abs(dz) < LIDAR_DZ_M) & (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    g, dz = i[keep] * shape[1] + j[keep], dz[keep]
    order = np.lexsort((dz, g))
    g, dz = g[order], dz[order]
    cells, start, count = np.unique(g, return_index=True, return_counts=True)
    line = np.full(shape[0] * shape[1], np.nan)
    ok = count >= 3
    line[cells[ok]] = dz[start[ok] + ((count[ok] - 1) * 0.3).astype(int)]
    return line.reshape(shape)


def labels(raised_v, road_v):
    """0 unknown, 1 raised, 2 road."""
    tot = raised_v + road_v
    lab = np.zeros(raised_v.shape, np.int8)
    lab[(tot >= MIN_VIEWS) & (raised_v >= SHARE * tot)] = 1
    lab[(tot >= MIN_VIEWS) & (road_v >= SHARE * tot)] = 2
    return lab


def _runs(flag):
    """[(start, end)) of the True runs of a 1-D bool array."""
    e = np.flatnonzero(np.diff(np.r_[0, flag.astype(np.int8), 0]))
    return list(zip(e[::2], e[1::2]))


def _snap(line, k, rising_up):
    """The LiDAR curb step nearest to bin boundary k within SNAP_M: (boundary, rise) or None."""
    n, best = int(SNAP_M / BIN_M), None
    for b in range(max(2, k - n), min(len(line) - 1, k + n + 1)):
        hi, lo = line[b:b + 2], line[b - 2:b]
        if np.isnan(hi).all() or np.isnan(lo).all():
            continue
        rise = (np.nanmean(hi) - np.nanmean(lo)) * (1 if rising_up else -1)
        if STEP_M <= rise <= RAISED_DZ[1] and (best is None or rise > best[1]):
            best = (b, float(rise))
    return best


def _flush(line, row, a, b):
    """How far the LiDAR puts the inside of interval [a, b) above the photo-road beside it (FLUSH_SIDE_M on each side),
    or None where it measures too little of either."""
    side = int(FLUSH_SIDE_M / BIN_M)
    inner = line[a + 1:b - 1] if b - a >= 4 else line[a:b]
    around = np.r_[line[max(0, a - side):a][row[max(0, a - side):a] == 2], line[b:b + side][row[b:b + side] == 2]]
    if (~np.isnan(inner)).sum() < 2 or (~np.isnan(around)).sum() < 2:
        return None
    return float(np.nanmedian(inner) - np.nanmedian(around))


def outlines(run, lab, raised_v, s0, t0, line, top_views):
    """Per station the raised intervals, their edges (snapped to a LiDAR step where there is one), and the strips.
    An interval the LiDAR measures as no higher than the road beside it is flush: listed apart, its bins unlabelled."""
    near = int(1.0 / BIN_M)
    stations, deltas = [], []
    for i in range(lab.shape[0]):
        row = lab[i]
        flag = row == 1
        gap = (row[1:-1] == 0) & flag[:-2] & flag[2:]  # one unknown bin between raised bins
        flag[1:-1] |= gap
        ivs, flush = [], []
        for a, b in _runs(flag):
            if (b - a) * BIN_M < MIN_WIDTH_M:
                continue
            rise = _flush(line[i], row, a, b)
            if rise is not None and rise < STEP_M:
                flush.append({'t': [round((t0 + a) * BIN_M, 2), round((t0 + b) * BIN_M, 2)], 'lidar_rise_m': round(rise, 3)})
                row[a:b][row[a:b] == 1] = 0
                continue
            edges = []
            for k, up in ((a, True), (b, False)):
                side = row[max(0, k - near):k] if up else row[k:k + near]
                against = 'road' if (side == 2).any() else 'unseen'
                photo_t = (t0 + k) * BIN_M
                snap = _snap(line[i], k, up) if against == 'road' else None
                lidar_t = (t0 + snap[0]) * BIN_M if snap else None
                if snap:
                    deltas.append(abs(photo_t - lidar_t))
                edges.append({'t': round(lidar_t if snap else photo_t, 2), 'photos_t': round(photo_t, 2),
                              'lidar_t': None if lidar_t is None else round(lidar_t, 2),
                              'lidar_rise_m': None if not snap else round(snap[1], 3), 'against': against,
                              'source': 'lidar' if snap else 'photos'})
            ivs.append({'t': [edges[0]['t'], edges[1]['t']], 'votes': int(np.median(raised_v[i, a:b])), 'edges': edges,
                        'lidar_rise_m': None if rise is None else round(rise, 3)})
        if ivs or flush:
            stations.append({'s': [round((s0 + i) * STATION_M, 1), round((s0 + i + 1) * STATION_M, 1)], 'raised': ivs,
                             **({'flush': flush} if flush else {}), 'views': top_views.get(s0 + i, [])})
    return stations, deltas


def _linked(stations):
    """Intervals that continue from station to station (one station missing at most, 0.5 m of overlap), longest first:
    per strip its rows (s0, s1, interval)."""
    out = []
    for st in stations:
        for iv in st['raised']:
            best = None
            for sp in out:
                last_s, _, last = sp[-1]
                ov = min(last['t'][1], iv['t'][1]) - max(last['t'][0], iv['t'][0])
                if 0 < st['s'][0] - last_s <= 2 * STATION_M + 1e-6 and ov >= 0.5 and (best is None or ov > best[0]):
                    best = (ov, sp)
            if best:
                best[1].append((st['s'][0], st['s'][1], iv))
            else:
                out.append([(st['s'][0], st['s'][1], iv)])
    out.sort(key=lambda rows: -(rows[-1][1] - rows[0][0]))
    return out


def strips(stations):
    res = []
    for k, rows in enumerate(_linked(stations)):
        ts = np.array([iv['t'] for _, _, iv in rows])
        edges = [e for _, _, iv in rows for e in iv['edges']]
        res.append({'s': [rows[0][0], rows[-1][1]], 'stations': len(ts),
                    't_start': [float(x) for x in ts[0]], 't_end': [float(x) for x in ts[-1]],
                    'width_m': round(float(np.median(ts[:, 1] - ts[:, 0])), 2),
                    'edges_at_lidar_step': sum(e['source'] == 'lidar' for e in edges), 'edges': len(edges), 'id': k + 1})
    return res


def _line(s, t, w):
    """Weighted straight line t = a + b s, refitted without the samples more than BREAK_M off it: (a, b)."""
    use = w > 0
    for _ in range(3):
        if use.sum() < 2 or np.ptp(s[use]) == 0:
            return np.array([np.average(t[w > 0], weights=w[w > 0]), 0.0])
        r = np.sqrt(w[use])
        coef = np.linalg.lstsq(np.c_[np.ones(use.sum()), s[use]] * r[:, None], t[use] * r, rcond=None)[0]
        near = (w > 0) & (np.abs(t - coef[0] - coef[1] * s) <= BREAK_M)
        if near.sum() < 2 or (near == use).all():
            break
        use = near
    return coef


def _pieces(s, t, w, depth=0):
    """Straight pieces [(i0, i1, coef)] over the samples (in s order): one line, split only where BREAK_N or more
    trusted samples in a row lie more than BREAK_M off it (a real bend or step)."""
    coef = _line(s, t, w)
    off = (w >= EDGE_WEIGHT['photos']) & (np.abs(t - coef[0] - coef[1] * s) > BREAK_M)
    runs = [(a, b) for a, b in _runs(off) if b - a >= BREAK_N]
    if depth >= 4 or not runs:
        return [(0, len(s), coef)]
    a, b = max(runs, key=lambda r: r[1] - r[0])
    cut = a if a >= BREAK_N else b
    if cut < BREAK_N or len(s) - cut < BREAK_N:
        return [(0, len(s), coef)]
    return _pieces(s[:cut], t[:cut], w[:cut], depth + 1) + [
        (i0 + cut, i1 + cut, c) for i0, i1, c in _pieces(s[cut:], t[cut:], w[cut:], depth + 1)]


def _edge(rows, side):
    """One edge of a strip as straight pieces: per piece [s_from, s_to, t_from, t_to], joined where the two lines
    meet within BREAK_M of each other (a bend), else left as a step."""
    s = np.array([(a + b) / 2 for a, b, _ in rows])
    t = np.array([iv['edges'][side]['t'] for _, _, iv in rows])
    w = np.array([EDGE_WEIGHT['unseen' if e['against'] == 'unseen' else e['source']]
                  for e in (iv['edges'][side] for _, _, iv in rows)])
    out = []
    for i0, i1, c in _pieces(s, t, w):
        a = rows[0][0] if i0 == 0 else rows[i0][0]
        b = rows[-1][1] if i1 == len(rows) else rows[i1][0]
        out.append([a, b, c[0] + c[1] * a, c[0] + c[1] * b])
    for p, q in zip(out, out[1:]):
        if abs(p[3] - q[2]) <= BREAK_M:
            p[3] = q[2] = (p[3] + q[2]) / 2
    return out


def _at(edge, s0, s1):
    """The edge's t at s0 and s1 (both inside one of its pieces)."""
    for a, b, ta, tb in edge:
        if a - 1e-6 <= (s0 + s1) / 2 <= b + 1e-6:
            return [ta + (tb - ta) * (x - a) / (b - a) if b > a else ta for x in (s0, s1)]
    raise ValueError(f'no piece of the edge at s {s0}-{s1}')


def islands(stations, ground, out_rel=''):
    """The strips with road on both sides (medians, islands) as one-piece composites: both edges straight lines fitted
    along the street (_edge), STATION_M pieces that share their edges, the top at the street plane (the road the street
    build makes) plus the curb rise the LiDAR measured. Returns (summaries, composite objects)."""
    summaries, objects = [], []
    heading = float(np.degrees(np.arctan2(ground.axis[1], ground.axis[0])))
    for k, rows in enumerate(_linked(stations)):
        road = [sum(iv['edges'][k]['against'] == 'road' for _, _, iv in rows) for k in (0, 1)]
        if len(rows) < BREAK_N or min(road) < ISLAND_SHARE * len(rows):
            continue
        lo, hi = _edge(rows, 0), _edge(rows, 1)
        rises = [iv['lidar_rise_m'] for _, _, iv in rows if iv.get('lidar_rise_m') is not None]
        curb = float(np.clip(np.median(rises), *ISLAND_CURB_M)) if rises else CURB_M
        parts, widths = [], []
        bounds = np.arange(rows[0][0], rows[-1][1] + 1e-6, STATION_M)
        for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
            (la, lb), (ha, hb) = _at(lo, a, b), _at(hi, a, b)
            widths.append(min(ha - la, hb - lb))
            xy = ground.xy(np.array([(a + b) / 2]), np.array([(la + lb + ha + hb) / 4]))[0]
            top = float(ground.flat(xy[0], xy[1])) + curb
            parts.append({'id': f'piece{i:03d}', 'shape': 'extrude', 'height_m': round(curb + EMBED_M, 3),
                          'footprint_m': [[float(a), round(la, 3)], [float(b), round(lb, 3)], [float(b), round(hb, 3)],
                                          [float(a), round(ha, 3)]],
                          'at_m': [0, 0, round(top - curb - EMBED_M, 4)], 'color': list(ISLAND_COLOR)})
        if min(widths) < MIN_WIDTH_M:
            continue
        edges = [e for _, _, iv in rows for e in iv['edges']]
        name = f'Raised_median_{k + 1}'
        objects.append({
            'id': name, 'category': 'static', 'kind': 'composite', 'origin_xy': [0.0, 0.0], 'base_z': 0.0,
            'heading_deg': round(heading, 4), 'parts': parts,
            'evidence': {
                'position': {'source': f'astra sidewalks {out_rel}: strip {k + 1}, {sum(e["source"] == "lidar" for e in edges)} '
                                       f'of {len(edges)} edges at a LiDAR curb step; local frame x = s, y = t',
                             'confidence': 'LiDAR'},
                'shape': {'source': f'each edge a straight line fitted along the street ({len(lo)} and {len(hi)} pieces); '
                                    f'{STATION_M:g} m pieces sharing their edges', 'confidence': 'LiDAR'},
                'height': {'source': f'top {curb:.3f} m above the street plane ({"LiDAR curb rise" if rises else "default curb"}); '
                                     f'{EMBED_M:g} m below it', 'confidence': 'LiDAR' if rises else 'assumed'},
                'materials': {'source': 'default concrete: set its colour from the photos', 'confidence': 'assumed'}}})
        summaries.append({'strip': k + 1, 'composite': name, 's': [rows[0][0], rows[-1][1]], 'pieces': len(parts),
                          'edge_lines': [len(lo), len(hi)], 'curb_m': round(curb, 3),
                          'width_m': [round(min(widths), 2), round(max(widths), 2)]})
    return summaries, objects


def _top_view(lab, extra, path, s0, t0):
    """Top view at one pixel per 0.25 m: s to the right, t up."""
    from PIL import Image, ImageDraw
    k = int(STATION_M / BIN_M)
    colours = np.array([[245, 245, 245], [232, 160, 32], [128, 128, 128]], np.uint8)
    img = np.repeat(colours[lab], k, axis=0).transpose(1, 0, 2)[::-1].copy()  # rows: t descending
    for (i, j), c in extra:
        if 0 <= i < lab.shape[0] and 0 <= j < lab.shape[1]:
            img[lab.shape[1] - 1 - j, i * k:(i + 1) * k] = c
    pad = 18
    im = Image.new('RGB', (img.shape[1], img.shape[0] + pad), (255, 255, 255))
    im.paste(Image.fromarray(img), (0, 0))
    d = ImageDraw.Draw(im)
    for s in range(int(np.ceil(s0 * STATION_M / 20) * 20), int((s0 + lab.shape[0]) * STATION_M) + 1, 20):
        x = int((s / STATION_M - s0) * k)
        d.line([(x, img.shape[0]), (x, img.shape[0] + 4)], fill=(0, 0, 0))
        d.text((x + 2, img.shape[0] + 4), f's {s}', fill=(0, 0, 0))
    y0 = lab.shape[1] - 1 + t0  # t = 0
    if 0 <= y0 < img.shape[0]:
        d.text((2, y0 - 10), 't 0', fill=(0, 0, 0))
    im.save(path)


def sidewalks(run_dir, out_rel, every=4, cameras=None, frames=None):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'sidewalks_start', out=out_rel, every=every, cameras=cameras, frames=frames)
    try:
        if not feature_enabled(FEATURE, run):
            raise SidewalksError(f'`astra sidewalks` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        out = run / out_rel
        if not re.search(r'_v\d+\.json$', out.name):
            raise SidewalksError('--out must be a versioned .json, e.g. derived/static/sidewalk_outlines_v001.json')
        grid_path, png_path = out.with_suffix('.npz'), out.with_suffix('.png')
        comp_path = out.with_name(out.stem + '_composites.json')
        if any(p.exists() for p in (out, grid_path, png_path, comp_path)):
            raise SidewalksError(f'{out_rel} exists; outlines never overwrite: choose a new version')
        views = _views(run, every, cameras, frames)
        if not views:
            raise SidewalksError('no keyframe photos match --cameras / --frames')
        from toolkit.segment import segment
        seg = segment(run, list(PROMPTS), sorted({c for c, _, _ in views}), sorted({f['index'] for _, f, _ in views}))
        ground = Ground(run)
        voted = _votes(run, views, ground, Surface(run, ground))
        allc = np.concatenate([c for _, cells in voted for c in cells.values()] or [np.zeros((0, 2), int)])
        if not len(allc):
            raise SidewalksError('no raised or road pixels within range in these photos')
        s0, t0 = allc.min(0)
        shape = tuple(allc.max(0) - (s0, t0) + 1)
        raised_v, road_v = np.zeros(shape, np.int16), np.zeros(shape, np.int16)
        seen = {}
        for name, cells in voted:
            for grid, key in ((raised_v, 'raised'), (road_v, 'road')):
                c = cells[key]
                np.add.at(grid, (c[:, 0] - s0, c[:, 1] - t0), 1)
            st, n = np.unique(np.concatenate([cells['raised'][:, 0], cells['road'][:, 0]]), return_counts=True)
            for a, b in zip(st.tolist(), n.tolist()):
                seen.setdefault(a, []).append((b, name))
        top = {s: [v for _, v in sorted(x, reverse=True)[:3]] for s, x in seen.items()}
        lab = labels(raised_v, road_v)
        line = _lidar_line(run, ground, s0, t0, shape)
        stations, deltas = outlines(run, lab, raised_v, s0, t0, line, top)
        sp = strips(stations)
        isl, comps = islands(stations, ground, out_rel)
        edges = [e for st in stations for iv in st['raised'] for e in iv['edges']]
        summary = {'photos': len(voted), 'stations': int(shape[0]), 'stations_with_raised': sum(bool(x['raised']) for x in stations),
                   'flush_intervals': sum(len(x.get('flush', [])) for x in stations),
                   's_range': [float(s0 * STATION_M), float((s0 + shape[0]) * STATION_M)],
                   'strips': len(sp), 'islands': len(isl), 'edges': len(edges), 'edges_against_road': sum(e['against'] == 'road' for e in edges),
                   'edges_at_lidar_step': len(deltas),
                   'photos_vs_lidar_m': {'median': round(float(np.median(deltas)), 3), 'p90': round(float(np.quantile(deltas, .9)), 3)}
                   if deltas else None}
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(grid_path, raised_votes=raised_v, road_votes=road_v, labels=lab, s0=s0, t0=t0,
                            station_m=STATION_M, bin_m=BIN_M)
        marks = [((i, round(e['t'] / BIN_M) - t0 - (0 if e is iv['edges'][0] else 1)), (0, 0, 0))
                 for i, st in ((round(st['s'][0] / STATION_M) - s0, st) for st in stations)
                 for iv in st['raised'] for e in iv['edges'] if e['source'] == 'lidar']
        _top_view(lab, marks, png_path, s0, t0)
        if comps:
            write_new_json(comp_path, {'producer': PRODUCER, 'source': out_rel, 'objects': comps})
        report = {'producer': PRODUCER, 'method': __doc__.split('\n\n')[2].strip(),
                  'parameters': {'prompts': list(PROMPTS), 'dem_cell_m': DEM_CELL_M, 'range_m': RANGE_M, 'station_m': STATION_M,
                                 'bin_m': BIN_M, 'min_views': MIN_VIEWS, 'share': SHARE, 'step_m': STEP_M, 'snap_m': SNAP_M},
                  'masks': seg, 'views': [v for v, _ in voted], 'summary': summary, 'strips': sp, 'islands': isl,
                  'composites': comp_path.name if comps else None, 'stations': stations,
                  'grid': grid_path.name, 'top_view': png_path.name}
        write_new_json(out, report)
        log('specs', 'sidewalks_complete', out=out_rel, **{k: v for k, v in summary.items() if k != 'photos_vs_lidar_m'})
        return report
    except Exception as e:
        log('specs', 'sidewalks_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def lines(report, out_rel):
    s = report['summary']
    pv = s['photos_vs_lidar_m']
    out = [f'raised ground (sidewalks, medians) from {s["photos"]} photos -> {out_rel} (+ .npz grid, .png top view)',
           f'raised in {s["stations_with_raised"]} of {s["stations"]} stations of {STATION_M:g} m (s {s["s_range"][0]:g} to '
           f'{s["s_range"][1]:g}); {s["edges_against_road"]} edges seen against road, {s["edges_at_lidar_step"]} at a LiDAR curb step'
           + (f' (photos vs LiDAR: median {pv["median"]} m, p90 {pv["p90"]} m)' if pv else ''),
           f'{s["flush_intervals"]} intervals the photos call sidewalk but the LiDAR measures flush with the road (under `flush`)',
           'strips (s, t across at start -> end, width):']
    for r in report['strips'][:8]:
        out.append(f'  {r["id"]}: s {r["s"][0]:g} to {r["s"][1]:g}, t {r["t_start"][0]:g}..{r["t_start"][1]:g} -> '
                   f'{r["t_end"][0]:g}..{r["t_end"][1]:g}, {r["width_m"]:g} m, {r["edges_at_lidar_step"]} of {r["edges"]} edges at LiDAR')
    if len(report['strips']) > 8:
        out.append(f'  ... {len(report["strips"]) - 8} more in the JSON')
    if report.get('composites'):
        out.append(f'medians and islands (road on both sides) as one-piece composites -> '
                   f'{str(pathlib.Path(out_rel).with_name(report["composites"]))} (copy into your composites file):')
        for i in report['islands']:
            out.append(f'  {i["composite"]} (strip {i["strip"]}): s {i["s"][0]:g} to {i["s"][1]:g}, straight edges '
                       f'({i["edge_lines"][0]} + {i["edge_lines"][1]} lines), width {i["width_m"][0]:g}-{i["width_m"][1]:g} m, '
                       f'curb {i["curb_m"]:g} m')
    return out


# ---------- the audit's check ----------

def newest(run):
    """The project's newest sidewalk outlines (relative path) or None."""
    found = sorted(pathlib.Path(run).glob('derived/static/sidewalk_outlines_v*.json'),
                   key=lambda p: int(re.search(r'_v(\d+)\.json$', p.name).group(1)) if re.search(r'_v(\d+)\.json$', p.name) else -1)
    return str(found[-1].relative_to(run)) if found else None


def _scene_classes(ground, grid, z, labs):
    """Scene class per bin (0 not sampled or no surface, 1 raised, 2 road, 3 an object's top) from the sampled heights,
    each against the scene's own road nearby (10 % height of the bins the photos call road within ROAD_WINDOW_M: a raised
    strip the photos call road must not lift it)."""
    s0, t0 = int(grid['s0']), int(grid['t0'])
    nS, nT = labs.shape
    S, T = np.meshgrid((s0 + np.arange(nS) + .5) * STATION_M, (t0 + np.arange(nT) + .5) * BIN_M, indexing='ij')
    xy = ground.xy(S, T)
    model = ground.z(xy[..., 0], xy[..., 1])
    rel = z - model
    road_ref = np.full(labs.shape, np.nan)
    w = int(ROAD_WINDOW_M / BIN_M)
    for i in range(nS):
        cand = np.where((labs[i] == 2) & (np.abs(rel[i]) < 0.25), rel[i], np.nan)
        for j in np.flatnonzero(~np.isnan(z[i])):
            near = cand[max(0, j - w):j + w + 1]
            if (~np.isnan(near)).sum() >= 3:
                road_ref[i, j] = np.nanquantile(near, .1)
    dz = rel - np.where(np.isnan(road_ref), 0.0, road_ref)
    cls = np.zeros(labs.shape, np.int8)
    ok = ~np.isnan(z) & (dz > -0.3)
    cls[ok & (dz < RAISED_DZ[0])] = 2
    cls[ok & (dz >= RAISED_DZ[0]) & (dz <= RAISED_DZ[1])] = 1
    cls[ok & (dz > RAISED_DZ[1])] = 3
    return cls, dz


def _near(labs, value, n):
    """Bins within n bins across the street of a bin labelled value."""
    m = labs == value
    out = m.copy()
    for k in range(1, n + 1):
        out[:, k:] |= m[:, :-k]
        out[:, :-k] |= m[:, k:]
    return out


def check(run_dir, tag, outlines_rel, log=None):
    run = pathlib.Path(run_dir).resolve()
    val = run / 'outputs' / 'validation'
    log = log or RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    rep = json.loads((run / outlines_rel).read_text())
    grid = np.load((run / outlines_rel).with_suffix('.npz'))
    labs = grid['labels']
    z = np.load(val / f'sidewalk_heights_{tag}.npz')['z']
    cls, dz = _scene_classes(Ground(run), grid, z, labs)
    s0, t0 = int(grid['s0']), int(grid['t0'])
    n = int(round(EDGE_TOL_M / BIN_M))
    compared = ((labs == 1) & ~_near(labs, 2, n) | (labs == 2) & ~_near(labs, 1, n)) & np.isin(cls, (1, 2))
    kinds = {'missing_raised': compared & (labs == 1) & (cls == 2), 'extra_raised': compared & (labs == 2) & (cls == 1)}
    views = {round(st['s'][0] / STATION_M) - s0: st['views'] for st in rep['stations']}
    stretches = []
    for kind, m in kinds.items():
        open_, done = [], []  # runs that continue from station to station (one station missing at most)
        for i in range(m.shape[0]):
            row = m[i].copy()
            row[1:-1] |= ~m[i][1:-1] & m[i][:-2] & m[i][2:]
            for a, b in _runs(row):
                if (b - a) * BIN_M < MIN_STRETCH_W:
                    continue
                hit = next((g for g in open_ if g['last'] < i and min(g['b'], b) > max(g['a'], a)), None)
                area = int(m[i, a:b].sum())
                if hit:
                    hit.update(last=i, a=min(hit['a'], a), b=max(hit['b'], b), area=hit['area'] + area)
                    hit['rows'].append(i)
                else:
                    open_.append({'first': i, 'last': i, 'a': a, 'b': b, 'area': area, 'rows': [i]})
            done += [g for g in open_ if g['last'] < i - 1]
            open_ = [g for g in open_ if g['last'] >= i - 1]
        for g in done + open_:
            length = (g['last'] - g['first'] + 1) * STATION_M
            if length < MIN_STRETCH_L:
                continue
            seen = {}
            for i in g['rows']:
                for v in views.get(i, []):
                    seen[v] = seen.get(v, 0) + 1
            stretches.append({'kind': kind, 's': [(s0 + g['first']) * STATION_M, (s0 + g['last'] + 1) * STATION_M],
                              't': [round((t0 + g['a']) * BIN_M, 2), round((t0 + g['b']) * BIN_M, 2)],
                              'area_m2': round(g['area'] * STATION_M * BIN_M, 1),
                              'look_at': [v for v, _ in sorted(seen.items(), key=lambda x: -x[1])[:3]]})
    stretches.sort(key=lambda x: -x['area_m2'])
    agree = int((compared & (labs == cls)).sum())
    summary = {'reported_only': True, 'outlines': outlines_rel, 'compared_bins': int(compared.sum()),
               'agreeing_share': round(agree / max(1, int(compared.sum())), 3), 'stretches': len(stretches),
               'missing_raised': sum(x['kind'] == 'missing_raised' for x in stretches),
               'extra_raised': sum(x['kind'] == 'extra_raised' for x in stretches)}
    shown = np.where(compared, labs, 0)
    marks = [((i, j), (214, 40, 40) if k == 'missing_raised' else (40, 90, 214))
             for k, m in kinds.items() for i, j in zip(*np.nonzero(m))]
    png = val / f'sidewalk_check_{tag}.png'
    _top_view(shown, marks, png, s0, t0)
    write_new_json(val / f'sidewalk_check_{tag}.json', {'producer': PRODUCER, 'audit': tag, 'summary': summary,
                                                         'stretches': stretches, 'top_view': png.name,
                                                         'legend': 'amber raised, grey road (both agreeing or not), '
                                                                   'red raised in the photos only, blue raised in the scene only'})
    log('audit', 'sidewalk_check', audit=tag, **{k: v for k, v in summary.items() if k != 'reported_only'})
    return {'summary': summary, 'stretches': stretches, 'disagree': compared & (labs != cls)}


def main():
    ap = argparse.ArgumentParser(description='The raised ground the photos show (sidewalks, medians), in street coordinates')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/static/sidewalk_outlines_v001.json')
    ap.add_argument('--every', type=int, default=4, help='every n-th keyframe (default 4)')
    ap.add_argument('--cameras', nargs='+')
    ap.add_argument('--frames', nargs='+', type=int, help='keyframe indices (instead of --every)')
    a = ap.parse_args()
    require_project(a.run)
    from toolkit.segment import SegmentError
    try:
        print('\n'.join(lines(sidewalks(a.run, a.out, a.every, a.cameras, a.frames), a.out)))
    except (SidewalksError, SegmentError, NoGPUError) as e:
        sys.exit(f'astra sidewalks: {e}')


if __name__ == '__main__':
    main()
