"""sidewalk_strips: the street spec's sidewalks as strips along any curve (feature
sidewalk_strips). numpy only (also inside Blender); scipy when present.

A strip is a curb line and the sidewalk beside it (`road.sidewalk_strips`, docs/spec_formats.md):

    {"id": "walk_north", "curb_xy": [[x, y], ...], "side": "left" | "right", "width_m": 2.5 (or "widths_m": [...], one
     per point), "curb_height_m": 0.145, "corner_radius_m": 6.0, "evidence": ..., "confidence": ...}

`curb_xy` is the curb's road-side edge in local metres; `surface` (optional) concrete (default) or grass (a raised
planted verge); `side` the side of that line, walking along its points, where
the sidewalk lies; `corner_radius_m` (optional) rounds each corner between the given points with an arc of that radius,
shortened where the neighbouring pieces are too short. Without `sidewalk_strips` the spec's
`curb_fits` sidewalks become strips: per side the curb line (with its `local_curb_adjustments`) over
`sidewalk_s_range` minus that side's `sidewalk_gaps`.

from_spec() gives each strip sampled every SAMPLE_M: curb points, the normal towards the sidewalk, the outer edge, the
width per point, the curb height and the root it is built under (Sidewalk_left or Sidewalk_right: the side of the ego
path it lies on). mesh() is its one continuous mesh: the top in columns of at most COLUMN_M (it follows the ground's
cross slope), at the ground plus the curb height; the curb face and the outer face down to BELOW_M under the ground;
the ends and the bottom closed. Index tells which strip a point lies on.
"""
import math

import numpy as np

SAMPLE_M = 0.5
COLUMN_M = 0.75
DEFAULT_CURB_M = 0.145
BELOW_M = 0.06
ARC_STEP_M = 0.25  # chord of the corner arcs
MIN_TURN_DEG = 2.0  # corners turning less are left as they are
CURVE_M = 2.0  # the bend radius from points this far before and after
STEP_M, SMOOTH_M, SLAB_STEP_M = 0.25, 5.0, 0.5  # edge_report
DEFAULT_GRASS = (0.06, 0.10, 0.035)
SURFACES = ('concrete', 'grass')  # a strip's top: a sidewalk, or a raised planted verge


class StripError(ValueError):
    pass


def _xy(points):
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 2:
        raise StripError('a curb line needs two or more [x, y] points')
    return p[:, :2]


def _dedup(p, w=None):
    keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]
    return (p[keep], None if w is None else w[keep])


def fillet(points, radius):
    """The polyline with each corner replaced by an arc of `radius` (shortened to half the neighbouring pieces)."""
    p = _dedup(_xy(points))[0]
    if radius <= 0 or len(p) < 3:
        return p
    out = [p[0]]
    for i in range(1, len(p) - 1):
        a, b, c = p[i - 1], p[i], p[i + 1]
        d1, d2 = b - a, c - b
        l1, l2 = np.hypot(*d1), np.hypot(*d2)
        d1, d2 = d1 / l1, d2 / l2
        turn = math.atan2(d1[0] * d2[1] - d1[1] * d2[0], float(d1 @ d2))
        if abs(math.degrees(turn)) < MIN_TURN_DEG:
            out.append(b)
            continue
        tan_len = min(radius * math.tan(abs(turn) / 2), 0.5 * l1, 0.5 * l2)
        r = tan_len / math.tan(abs(turn) / 2)
        t1 = b - d1 * tan_len
        left = np.array([-d1[1], d1[0]]) * (1 if turn > 0 else -1)
        centre = t1 + left * r
        a0 = math.atan2(*(t1 - centre)[::-1])
        n = max(2, int(math.ceil(abs(turn) * r / ARC_STEP_M)) + 1)
        for u in np.linspace(0, turn, n):
            out.append(centre + r * np.array([math.cos(a0 + u), math.sin(a0 + u)]))
    out.append(p[-1])
    return _dedup(np.array(out))[0]


def resample(points, step=SAMPLE_M):
    """(points every `step` or less along the polyline, each one's arc-length fraction)."""
    p = _dedup(_xy(points))[0]
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] <= 0:
        raise StripError('a curb line of zero length')
    # keep every given point (corners stay sharp where no radius rounds them), fill in between
    u = [0.0]
    for k in range(len(seg)):
        n = max(1, int(math.ceil(seg[k] / step)))
        u += list(np.linspace(s[k], s[k + 1], n + 1)[1:])
    u = np.array(u)
    return np.c_[np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])], u / s[-1]


def _fractions(points):
    p = _xy(points)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return s / s[-1] if s[-1] > 0 else np.linspace(0, 1, len(p))


def _normals(c, side):
    t = np.gradient(c, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    left = np.c_[-t[:, 1], t[:, 0]]
    return t, (left if side == 'left' else -left)


def _outer(c, n, w, side):
    """The outer edge; where the sidewalk lies inside a bend tighter than its width, the width shrinks to 90 % of the
    bend's radius (no folds). (outer, widths, how many points shrank)."""
    w = np.asarray(w, float).copy()
    shrunk = 0
    if len(c) >= 3:
        # signed curvature (> 0 turning left) of the circle through the points CURVE_M before and after each one:
        # robust to the small wiggles of a measured curb
        h = max(1, int(round(CURVE_M / SAMPLE_M)))
        idx = np.arange(len(c))
        a, b, d = c[np.maximum(idx - h, 0)], c, c[np.minimum(idx + h, len(c) - 1)]
        u, v, wv = b - a, d - b, d - a
        cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        den = np.hypot(*u.T) * np.hypot(*v.T) * np.hypot(*wv.T)
        k = np.where(den > 1e-9, 2 * cross / np.maximum(den, 1e-9), 0.0)
        inner = (k > 0) if side == 'left' else (k < 0)
        radius = 1 / np.maximum(np.abs(k), 1e-9)
        tight = inner & (w > 0.9 * radius)
        w[tight] = 0.9 * radius[tight]
        shrunk = int(tight.sum())
    return c + n * w[:, None], w, shrunk


def _root(c, side, ego):
    """Sidewalk_left or Sidewalk_right: the side of the ego path the strip's middle lies on (else its own side)."""
    if ego is None or len(ego) < 2:
        return 'Sidewalk_' + side
    m = c[len(c) // 2]
    i = int(np.argmin(np.hypot(*(ego - m).T)))
    j = min(i + 1, len(ego) - 1)
    d = ego[j] - ego[max(j - 1, 0)]
    v = m - ego[i]
    return 'Sidewalk_left' if d[0] * v[1] - d[1] * v[0] > 0 else 'Sidewalk_right'


def _strip(sid, curb_pts, side, widths, curb_h, radius, ego, source, evidence=None, confidence=None):
    if side not in ('left', 'right'):
        raise StripError(f'strip {sid}: side must be left or right (of its curb line, walking along its points)')
    raw = _xy(curb_pts)
    w_in = np.broadcast_to(np.asarray(widths, float), (len(raw),)).astype(float)
    raw, w_in = _dedup(raw, w_in)
    if len(raw) < 2:
        raise StripError(f'strip {sid}: its curb line needs two distinct points')
    frac_in = _fractions(raw)
    line = fillet(raw, radius) if radius else raw
    c, frac = resample(line)
    # widths along the line by arc length (the arcs shorten it a little; the fractions stay close)
    w = np.interp(frac, frac_in, w_in)
    t, n = _normals(c, side)
    outer, w, shrunk = _outer(c, n, w, side)
    return {'id': sid, 'side': side, 'surface': 'concrete', 'curb': c, 'tangent': t, 'normal': n, 'outer': outer, 'width': w,
            'curb_h': float(curb_h), 'root': _root(c, side, ego), 'source': source, 'shrunk_points': shrunk,
            'evidence': evidence, 'confidence': confidence}


def _legacy(spec, ego, curb_h):
    """The curb_fits sidewalks as strips: per side the curb line over sidewalk_s_range minus the spec's gaps."""
    road, w = spec['road'], spec['world']
    axis, lateral = np.array(w['street_axis_xy'], float), np.array(w['street_lateral_xy'], float)
    s0, s1 = road.get('sidewalk_s_range', [15, 220])
    gaps = road.get('sidewalk_gaps') or {}
    out = []
    for side in ('left', 'right'):
        fit = road['curb_fits'][side]
        cuts = sorted((max(s0, a), min(s1, b)) for a, b in gaps.get(side, []) if b > s0 and a < s1)
        pieces, start = [], s0
        for a, b in cuts:
            if a > start:
                pieces.append((start, a))
            start = max(start, b)
        if s1 > start:
            pieces.append((start, s1))
        for k, (a, b) in enumerate(pieces):
            if b - a < SAMPLE_M:
                continue
            s = np.linspace(a, b, max(2, int(math.ceil((b - a) / SAMPLE_M)) + 1))
            t = fit['intercept'] + fit['slope'] * s
            for adj in road.get('local_curb_adjustments', []):
                if adj.get('side') == side:
                    d = np.abs(s - adj['s_center']) / adj['half_length_m']
                    t = t + adj['offset_t_m'] * np.clip(1 - d * d, 0, None) ** 2
            xy = s[:, None] * axis + t[:, None] * lateral
            st = _strip(f'curb_fits.{side}.{k + 1}', xy, side, fit['sidewalk_width_m'], curb_h, 0, None, 'curb_fits',
                        fit.get('evidence'), fit.get('confidence'))
            st['root'] = 'Sidewalk_' + side
            out.append(st)
    return out


def from_spec(spec):
    """The spec's sidewalks as strips: `road.sidewalk_strips` when it has them, else its `curb_fits` sidewalks."""
    road = spec.get('road') or {}
    curb_h = float((spec.get('style') or {}).get('curb_height', DEFAULT_CURB_M))
    ego = (spec.get('world') or {}).get('ego_path_local')
    ego = np.asarray(ego, float)[:, :2] if ego else None
    if road.get('sidewalk_strips'):
        out = []
        for k, x in enumerate(road['sidewalk_strips']):
            sid = x.get('id') or f'strip_{k + 1}'
            widths = x['widths_m'] if x.get('widths_m') is not None else x.get('width_m')
            if widths is None:
                raise StripError(f'strip {sid}: width_m (or widths_m, one per curb point) missing')
            if np.ndim(widths) and len(widths) != len(x['curb_xy']):
                raise StripError(f'strip {sid}: widths_m has {len(widths)} values for {len(x["curb_xy"])} curb points')
            st = _strip(sid, x['curb_xy'], x.get('side'), widths, x.get('curb_height_m', curb_h),
                        float(x.get('corner_radius_m') or 0), ego, 'sidewalk_strips', x.get('evidence'), x.get('confidence'))
            st['surface'] = x.get('surface') or 'concrete'
            if st['surface'] not in SURFACES:
                raise StripError(f'strip {sid}: surface must be one of {SURFACES}')
            out.append(st)
        return out
    if road.get('curb_fits'):
        return _legacy(spec, ego, curb_h)
    return []


def grass_colour(project, spec):
    """Linear RGB for grass: the street style's grass_color, else the photos' (the ground_labels grid of astra curbs), else
    DEFAULT_GRASS."""
    style = (spec.get('style') or {}).get('grass_color')
    if style:
        return tuple(float(x) for x in style[:3])
    rel = spec.get('ground_labels')
    if rel:
        try:
            import pathlib
            c = np.load(pathlib.Path(project) / rel)['grass_rgb']
            if np.isfinite(c).all():
                return tuple(float(x) for x in c[:3])
        except (OSError, KeyError, ValueError):
            pass
    return DEFAULT_GRASS


def mesh(strip, zfun):
    """(vertices [(x, y, z)], faces) of one strip: a closed solid. `zfun(x, y)` the ground (arrays)."""
    c, o, h = strip['curb'], strip['outer'], strip['curb_h']
    n = len(c)
    k = max(1, int(math.ceil(float(np.max(strip['width'])) / COLUMN_M)))
    f = np.linspace(0, 1, k + 1)
    top = c[:, None, :] + (o - c)[:, None, :] * f[None, :, None]  # (n, k+1, 2)
    tz = zfun(top[..., 0].ravel(), top[..., 1].ravel()).reshape(n, k + 1) + h
    cb = zfun(c[:, 0], c[:, 1]) - BELOW_M
    ob = zfun(o[:, 0], o[:, 1]) - BELOW_M
    verts = [(float(x), float(y), float(z)) for (x, y), z in zip(top.reshape(-1, 2), tz.ravel())]
    base_c = len(verts)
    verts += [(float(x), float(y), float(z)) for (x, y), z in zip(c, cb)]
    base_o = len(verts)
    verts += [(float(x), float(y), float(z)) for (x, y), z in zip(o, ob)]

    def T(i, j):
        return i * (k + 1) + j
    flip = strip["side"] == "right"  # (i, j) quads wind counter-clockwise from above with the sidewalk on the left
    faces = []
    for i in range(n - 1):
        for j in range(k):
            q = (T(i, j), T(i + 1, j), T(i + 1, j + 1), T(i, j + 1))
            faces.append(q[::-1] if flip else q)
        cf = (T(i, 0), base_c + i, base_c + i + 1, T(i + 1, 0))  # the curb face
        of = (T(i, k), T(i + 1, k), base_o + i + 1, base_o + i)  # the outer face
        bf = (base_c + i, base_o + i, base_o + i + 1, base_c + i + 1)  # the bottom
        faces += [cf[::-1] if flip else cf, of[::-1] if flip else of, bf[::-1] if flip else bf]
    for i, rev in ((0, False), (n - 1, True)):  # the ends
        ring = [T(i, j) for j in range(k + 1)] + [base_o + i, base_c + i]
        faces.append(tuple(ring[::-1]) if (rev != flip) else tuple(ring))
    return verts, faces


class Index:
    """Which strip a point lies on: the quads between consecutive samples (curb, next curb, next outer, outer)."""

    def __init__(self, strips):
        self.strips = strips
        rows = []
        for k, s in enumerate(strips):
            c, o = s['curb'], s['outer']
            for i in range(len(c) - 1):
                rows.append((k, c[i], c[i + 1], o[i + 1], o[i]))
        self.k = np.array([r[0] for r in rows], int)
        self.q = np.array([[r[1], r[2], r[3], r[4]] for r in rows], float).reshape(-1, 4, 2)
        self.mid = self.q.mean(1) if len(rows) else np.zeros((0, 2))
        self.reach = float(np.max(np.hypot(*(self.q - self.mid[:, None, :]).reshape(-1, 2).T))) if len(rows) else 0.0
        self.tree = None
        if len(rows):
            try:
                from scipy.spatial import cKDTree
                self.tree = cKDTree(self.mid)
            except ImportError:
                pass

    @staticmethod
    def _inside(p, q):
        """p (m, 2) inside quads q (m, 4, 2), either winding (a fold counts as outside)."""
        s = []
        for a in range(4):
            e = q[:, (a + 1) % 4] - q[:, a]
            v = p - q[:, a]
            s.append(e[:, 0] * v[:, 1] - e[:, 1] * v[:, 0])
        s = np.stack(s, 1)
        return (s >= -1e-9).all(1) | (s <= 1e-9).all(1)

    def query(self, xy):
        """Per point (m, 2) the strip index it lies on, -1 on none."""
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        out = np.full(len(xy), -1, int)
        if not len(self.k):
            return out
        if self.tree is not None:
            cand = self.tree.query_ball_point(xy, self.reach + 1e-6)
            for i, ids in enumerate(cand):
                if ids:
                    ids = np.array(ids)
                    hit = self._inside(np.repeat(xy[i:i + 1], len(ids), 0), self.q[ids])
                    if hit.any():
                        out[i] = self.k[ids[hit.argmax()]]
            return out
        for i, p in enumerate(xy):  # numpy only (inside Blender): every quad near the point
            near = np.flatnonzero(np.hypot(*(self.mid - p).T) <= self.reach + 1e-6)
            if len(near):
                hit = self._inside(np.repeat(p[None], len(near), 0), self.q[near])
                if hit.any():
                    out[i] = self.k[near[hit.argmax()]]
        return out

    def at(self, x, y):
        """The strip a point lies on, or None."""
        k = int(self.query([[x, y]])[0])
        return self.strips[k] if k >= 0 else None


def _roughness(c):
    """(how many consecutive samples jump more than STEP_M against the line's smooth course, RMS off it in m)."""
    if len(c) < 5:
        return 0, 0.0
    half = max(1, int(round(SMOOTH_M / 2 / SAMPLE_M)))
    pad = np.r_[np.repeat(c[:1], half, 0), c, np.repeat(c[-1:], half, 0)]
    ker = np.ones(2 * half + 1) / (2 * half + 1)
    sm = np.c_[np.convolve(pad[:, 0], ker, 'valid'), np.convolve(pad[:, 1], ker, 'valid')]
    t, n = _normals(sm, 'left')
    dev = np.einsum('ij,ij->i', c - sm, n)
    steps = int((np.abs(np.diff(dev)) > STEP_M).sum())
    return steps, float(np.sqrt(np.mean(dev[half:-half] ** 2))) if len(dev) > 2 * half else 0.0


def edge_report(spec):
    """How jagged the sidewalks' curbs and the road's edges are (reported, never a pass or a fail)."""
    try:
        strips = from_spec(spec)
    except (StripError, KeyError, TypeError, ValueError) as e:
        return {'error': f'{type(e).__name__}: {e}'}
    rows = []
    for s in strips:
        steps, rms = _roughness(s['curb'])
        rows.append({'id': s['id'], 'source': s['source'], 'length_m': round(float(np.hypot(*np.diff(s['curb'], axis=0).T).sum()), 1),
                     'curb_steps': steps, 'curb_roughness_m': round(rms, 3), 'width_shrunk_points': s['shrunk_points']})
    slabs = [x for x in (spec.get('road') or {}).get('slabs', []) if 't_min' in x and not x.get('corridor_from_curbs')]
    slabs.sort(key=lambda x: x['s_start'])
    slab_steps = sum(int(abs(a['t_min'] - b['t_min']) > SLAB_STEP_M) + int(abs(a['t_max'] - b['t_max']) > SLAB_STEP_M)
                     for a, b in zip(slabs, slabs[1:]) if abs(a['s_end'] - b['s_start']) < 1e-6)
    return {'strips': len(rows), 'source': rows[0]['source'] if rows else None,
            'curb_steps': sum(r['curb_steps'] for r in rows),
            'curb_roughness_p90_m': round(float(np.quantile([r['curb_roughness_m'] for r in rows], .9)), 3) if rows else None,
            'road_slabs': len((spec.get('road') or {}).get('slabs', [])), 'road_edge_steps': slab_steps, 'per_strip': rows,
            'thresholds': {'curb_step_m': STEP_M, 'sample_m': SAMPLE_M, 'smooth_m': SMOOTH_M, 'slab_step_m': SLAB_STEP_M}}
