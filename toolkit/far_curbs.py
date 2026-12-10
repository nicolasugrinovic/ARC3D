"""far_curbs: curbs continued by the photos where the LiDAR stops, and the agent's edits of them (feature
far_curbs: the photos decide, through the agent, straight along the curb and at most 100 m the fallback).

extend(): from each end of each curb `astra curbs` found, STEP_M steps outwards. A step is tested in every keyframe photo
(their SAM3 sidewalk/median masks, computed for every keyframe, and outdoor3D road masks; object and building masks
block a pixel) that see it within FAR_M: points SIDE_OFFSETS_M into the strip's side of the step (at the sidewalk's
top) must fall on sidewalk pixels and points ROAD_OFFSETS_M into the other side (on the road) on road pixels, so the
curb line itself must lie on the masks' edge. A view agrees when at least AGREE of each side's unblocked points do, disagrees
when at least 1 - DISAGREE of the sidewalk side's points fall on road (a mask that misses a far sidewalk is no evidence
against it); a step needs MIN_AGREE agreeing views and SUPPORT of the views that
decide. Each step tries headings turned by TURNS_DEG from the last one and keeps the one most views agree with (the
photos' sidewalk-mask edge), straight on a tie or where no view tells them apart. It stops where no heading passes (a
crossing, a driveway, the photos' range), at MAX_EXT_M, near the drive (the road) or at another curb. Each extension is
listed with its length, its steps' support and the views that agree most; the strip keeps its LiDAR part as
`curb_core_xy`.

edit(): the agent's decision from the photos, with the tool's options only (never points typed by eye): --cut ID END M
(the extension at END kept to M metres), --extend ID END M (M metres more, straight on), --turn ID END DEG (the
extension at END redone straight, turned DEG from the curb's last direction, as long as before or --extend), and
--drop-extension ID END. END is start or end.
"""
import math

import numpy as np

from toolkit import photo_stats as ps

FEATURE = 'far_curbs'
STEP_M, FAR_M, MAX_EXT_M = 2.0, 100.0, 100.0
END_FIT_M = 10.0  # an extension's heading: the line through the curb's last metres
TURNS_DEG = (0.0, -3.0, 3.0, -6.0, 6.0, -10.0, 10.0, -15.0, 15.0)
AGREE, DISAGREE, MIN_AGREE, SUPPORT = 0.5, 0.25, 2, 0.6
TURN_EVIDENCE = 2  # a turned heading needs this much more support (agreeing views, the LiDAR's step counts 2)
RISE_M = (0.06, 0.35)  # the LiDAR's curb step across a continued line
SIDE_OFFSETS_M, ROAD_OFFSETS_M = (0.4, 1.0), (0.5, 1.2)  # either side of the curb line: the edge itself is tested
NEAR_DRIVE_M, NEAR_CURB_M = 2.0, 1.0
RAISED, ROAD = ('sidewalk', 'median'), ('road',)


class FarCurbsError(RuntimeError):
    pass


def _views(run, views):
    """The photos' masks per view: [(name, frame, raised, road, blocked)] at photo_stats.STEP."""
    out = []
    for cam, frame, step in views:
        raised, road = ps.mask(run, cam, step, RAISED), ps.mask(run, cam, step, ROAD)
        if raised is None or road is None:
            continue
        blocked = ps.mask(run, cam, step, ps.OBJECTS)
        blocked = blocked if blocked is not None else np.zeros(raised.shape, bool)
        out.append((f'{cam}/{frame["index"]:03d}', frame, raised & ~blocked, road & ~blocked & ~raised, blocked))
    return out


def _pixels(frame, xyz, shape):
    T, K = np.array(frame['world_from_cv'], float), np.array(frame['K'], float)
    c = (xyz - T[:3, 3]) @ T[:3, :3]
    ok = (c[:, 2] > 1.0) & (np.hypot(c[:, 0], c[:, 2]) <= FAR_M)
    uv = (c @ K.T)[:, :2] / np.maximum(c[:, 2:], 1e-9) / ps.STEP
    i, j = uv[:, 1].astype(int), uv[:, 0].astype(int)
    ok &= (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    return i, j, ok


class LidarSteps:
    """The LiDAR's curb step across a line, on the fine grid filled from coarse cells where the LiDAR thins out (0.5, 1,
    2 m cells of one surface): the side's height minus the road's just across the line, both against the same road
    model, so a road that rises away from the drive cancels out."""

    def __init__(self, dz, lo, cell, reach):
        self.dz, self.lo, self.cell, self.reach = dz, np.asarray(lo), cell, reach

    def _at(self, xy):
        ij = np.floor(np.asarray(xy) / self.cell).astype(int) - self.lo
        ok = (ij >= 0).all(1) & (ij[:, 0] < self.dz.shape[0]) & (ij[:, 1] < self.dz.shape[1])
        out = np.full(len(ij), np.nan)
        out[ok] = self.dz[ij[ok, 0], ij[ok, 1]]
        return out

    def step(self, p, q, n):
        """(rise across the step's line in m, or None where the LiDAR has too little on either side)."""
        t = np.linspace(0.2, 0.8, 4)
        base = p[None] + (q - p)[None] * t[:, None]
        side = self._at(np.concatenate([base + n * f for f in (0.4, 0.8, 1.2)]))
        road = self._at(np.concatenate([base - n * f for f in (0.4, 0.8, 1.2)]))
        if np.isfinite(side).sum() < 3 or np.isfinite(road).sum() < 3:
            return None
        return float(np.nanmedian(side) - np.nanmedian(road))


def score(masks, ground, p, q, n, width, curb_h):
    """(agreeing views, disagreeing views, [names of the agreeing]) for the step p -> q, the sidewalk on side n."""
    t = np.linspace(0.25, 0.75, 3)
    base = p[None] + (q - p)[None] * t[:, None]
    side = np.concatenate([base + n * min(f, 0.6 * width) for f in SIDE_OFFSETS_M])
    road = np.concatenate([base - n * f for f in ROAD_OFFSETS_M])
    side3 = np.c_[side, ground.z(side[:, 0], side[:, 1]) + curb_h]
    road3 = np.c_[road, ground.z(road[:, 0], road[:, 1])]
    agree, disagree, names = 0, 0, []
    for name, frame, raised, rd, blocked in masks:
        i, j, ok = _pixels(frame, side3, raised.shape)
        ir, jr, okr = _pixels(frame, road3, raised.shape)
        if ok.sum() < 4 or okr.sum() < 4:
            continue
        free = ok.copy()
        free[ok] = ~blocked[i[ok], j[ok]]
        freer = okr.copy()
        freer[okr] = ~blocked[ir[okr], jr[okr]]
        if free.sum() < 2 or freer.sum() < 2:
            continue
        s = raised[i[free], j[free]].mean()
        s_road = rd[i[free], j[free]].mean()  # road where the sidewalk would be: evidence against
        r = rd[ir[freer], jr[freer]].mean()
        if s >= AGREE and r >= AGREE:
            agree += 1
            names.append(name)
        elif s_road >= 1 - DISAGREE:
            disagree += 1  # a mask that misses a far sidewalk is no evidence; road on the strip's side is
    return agree, disagree, names


def _rot(d, deg):
    a = math.radians(deg)
    return np.array([d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a)])


def _grow(masks, ground, start, d, n_sign, width, curb_h, stop, lidar=None, max_m=MAX_EXT_M, turns=TURNS_DEG):
    """Steps from `start` along heading d (unit) while the LiDAR's curb step or the photos carry it: (points, steps
    info, why it stopped). A step passes with the LiDAR's step (RISE_M) and no more photos against it than for it, or
    with MIN_AGREE photos and SUPPORT of those that decide; the heading the evidence fits best, straight on a tie."""
    pts, info, p = [], [], np.asarray(start, float)
    while len(pts) * STEP_M < max_m:
        best = None
        for deg in turns:
            dd = _rot(d, deg)
            q = p + dd * STEP_M
            nn = np.array([-dd[1], dd[0]]) * n_sign
            a, b, names = score(masks, ground, p, q, nn, width, curb_h)
            rise = lidar.step(p, q, nn) if lidar is not None else None
            lid = rise is not None and RISE_M[0] <= rise <= RISE_M[1]
            ok = (lid and a >= b) or (a >= MIN_AGREE and a >= SUPPORT * (a + b))
            cand = ((ok, a - b + (2 if lid else 0), -abs(deg)), dd, q, a, b, names, deg, rise, lid)
            if deg == 0:
                straight = cand
            elif best is None or cand[0] > best[0]:
                best = cand
        # straight on unless a turn has clearly more support
        if best is None or not best[0][0] or (straight[0][0] and best[0][1] < straight[0][1] + TURN_EVIDENCE):
            best = straight
        (ok, _, _), dd, q, a, b, names, deg, rise, lid = best
        if not ok:
            return pts, info, 'neither the LiDAR nor the photos show a curb further'
        why = stop(q)
        if why:
            return pts, info, why
        pts.append(q)
        info.append({'agree': a, 'disagree': b, 'turn_deg': deg, 'views': names[:4], 'lidar': lid,
                     'rise_m': None if rise is None else round(rise, 3)})
        p, d = q, dd
    return pts, info, f'the {max_m:g} m limit'


def _stopper(ego, others):
    from scipy.spatial import cKDTree
    tree = cKDTree(ego) if len(ego) else None
    curb_tree = cKDTree(others) if len(others) else None

    def stop(q):
        if tree is not None and tree.query(q)[0] < NEAR_DRIVE_M:
            return 'it reaches the drive (the road)'
        if curb_tree is not None and curb_tree.query(q)[0] < NEAR_CURB_M:
            return 'it meets another curb'
        return None
    return stop


def _ends(xy):
    """((start point, outward heading), (end point, outward heading)) of a curb line: the heading of the least-squares
    line through its last END_FIT_M at each end (a few points' heading is noisy: a few degrees off is metres off 50 m
    further), the point on that line, so an extension continues the curb collinearly."""
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    out = []
    for pts, outward in ((xy[s <= END_FIT_M], xy[0] - xy[min(3, len(xy) - 1)]),
                         (xy[s >= s[-1] - END_FIT_M], xy[-1] - xy[max(0, len(xy) - 4)])):
        pts = pts if len(pts) >= 2 else xy
        c = pts.mean(0)
        u = np.linalg.svd(pts - c)[2][0]
        u = u if u @ outward >= 0 else -u
        end = pts[0] if outward is not None and np.allclose(pts[0], xy[0]) else pts[-1]
        out.append((c + u * ((end - c) @ u), u / max(np.hypot(*u), 1e-9)))
    return out[0], out[1]


def _sign(side, end):
    """+1 when the sidewalk lies to the left of the outward heading at this end."""
    left = side == 'left'
    return (1 if left else -1) * (1 if end == 'end' else -1)


def combine(strip):
    """curb_xy and widths_m of a strip from its LiDAR part and its extensions, regularized (straight lines and round
    corners, curbs.regularize)."""
    core = [list(map(float, p)) for p in strip['curb_core_xy']]
    w = list(strip['core_widths_m'])
    ext = {e['end']: e for e in strip.get('extensions', [])}
    s = [list(map(float, p)) for p in ext['start']['points']][::-1] if 'start' in ext else []
    e = [list(map(float, p)) for p in ext['end']['points']] if 'end' in ext else []
    from toolkit.curbs import REG_TOL_EXT_M, REG_TOL_M, regularize
    raw = np.array(s + core + e, float)
    tol = np.r_[np.full(len(s), REG_TOL_EXT_M), np.full(len(core), REG_TOL_M), np.full(len(e), REG_TOL_EXT_M)]
    verts, vw, radius = regularize(raw, [w[0]] * len(s) + w + [w[-1]] * len(e), tol)
    strip['curb_xy'] = [[round(float(x), 3), round(float(y), 3)] for x, y in verts]
    strip['widths_m'] = [round(float(x), 2) for x in vw]
    strip['corner_radius_m'] = round(radius, 1)
    strip['width_m'] = round(float(np.median(vw)), 2)
    strip['length_m'] = round(float(np.hypot(*np.diff(raw, axis=0).T).sum()), 1)
    strip['photo_extension_m'] = round(sum(x['length_m'] for x in strip.get('extensions', [])), 1)
    return strip


def extend(run, strips, views, ground, ego, lidar=None):
    """Every strip continued by the photos at both ends where they agree (in place); a summary."""
    masks = _views(run, views)
    total, made = 0.0, 0
    for k, s in enumerate(strips):
        s['curb_core_xy'] = s['curb_xy']
        s['core_widths_m'] = s['widths_m']
        s['extensions'] = []
        from toolkit.sidewalk_strips import resample  # (curbs already regularized are a few vertices: densify them)
        others = np.concatenate([resample(np.array(o['curb_xy'], float), 0.5)[0] for j, o in enumerate(strips) if j != k]
                                or [np.zeros((0, 2))])
        stop = _stopper(ego, others)
        xy = np.array(s['curb_xy'], float)
        for end, (p, d) in zip(('start', 'end'), _ends(xy)):
            width = s['widths_m'][0 if end == 'start' else -1]
            pts, info, why = _grow(masks, ground, p, d, _sign(s['side'], end), width, s['curb_height_m'], stop, lidar)
            if not pts:
                continue
            views_seen = sorted({v for i in info for v in i['views']})
            n_lid = sum(i['lidar'] for i in info)
            s['extensions'].append({'end': end, 'points': [[round(float(x), 3), round(float(y), 3)] for x, y in pts],
                                    'length_m': round(len(pts) * STEP_M, 1), 'steps': len(pts),
                                    'lidar_steps': n_lid, 'photo_only_steps': len(pts) - n_lid,
                                    'median_agreeing_views': int(np.median([i['agree'] for i in info])),
                                    'turn_deg': round(float(sum(i['turn_deg'] for i in info)), 1),
                                    'views': views_seen[:8], 'stopped': why,
                                    'confidence': 'lidar' if n_lid >= 0.5 * len(pts) else 'photos',
                                    'source': 'astra curbs: the LiDAR\'s step where it thins out, the photos beyond'})
            total += len(pts) * STEP_M
            made += 1
        combine(s)
    return {'extensions': made, 'extension_m': round(total, 1), 'photo_views': len(masks)}


# ---------- the agent's edits ----------

def _strip(rep, sid):
    for s in rep['strips']:
        if s['id'] == sid:
            return s
    raise FarCurbsError(f'no strip {sid!r} in this curbs file; strips: {[s["id"] for s in rep["strips"]]}')


def _end(end):
    if end not in ('start', 'end'):
        raise FarCurbsError(f'END must be start or end, not {end!r}')
    return end


def _straight(p, d, metres):
    n = max(1, int(round(metres / STEP_M)))
    return [[round(float(x), 3), round(float(y), 3)] for x, y in (p + d * STEP_M * (k + 1) for k in range(n))]


def edit(rep, cuts=(), extends=(), turns=(), drops=()):
    """Apply the agent's options to a curbs report (in place); a list of what changed."""
    done = []
    for sid, end in drops:
        s = _strip(rep, sid)
        before = len(s.get('extensions', []))
        s['extensions'] = [e for e in s.get('extensions', []) if e['end'] != _end(end)]
        combine(s)
        done.append(f'{sid} {end}: extension dropped' if before != len(s['extensions']) else f'{sid} {end}: no extension')
    for sid, end, metres in cuts:
        s = _strip(rep, sid)
        for e in s.get('extensions', []):
            if e['end'] == _end(end):
                keep = max(0, int(round(float(metres) / STEP_M)))
                e['points'] = e['points'][:keep]
                e['length_m'] = round(len(e['points']) * STEP_M, 1)
                e['edited'] = f'cut to {float(metres):g} m by the agent'
        s['extensions'] = [e for e in s.get('extensions', []) if e['points']]
        combine(s)
        done.append(f'{sid} {end}: extension cut to {float(metres):g} m')
    for sid, end, deg in turns:
        s = _strip(rep, sid)
        core = np.array(s['curb_core_xy'], float)
        (p, d) = _ends(core)[0 if _end(end) == 'start' else 1]
        old = next((e for e in s.get('extensions', []) if e['end'] == end), None)
        metres = old['length_m'] if old else 10.0
        pts = _straight(p, _rot(d, float(deg)), metres)
        s['extensions'] = [e for e in s.get('extensions', []) if e['end'] != end] + [
            {'end': end, 'points': pts, 'length_m': round(len(pts) * STEP_M, 1), 'steps': len(pts), 'turn_deg': float(deg),
             'confidence': 'image-review', 'source': f'turned {float(deg):g} degrees by the agent from the photos',
             'views': old['views'] if old else []}]
        combine(s)
        done.append(f'{sid} {end}: extension redone straight, turned {float(deg):g} degrees, {metres:g} m')
    for sid, end, metres in extends:
        s = _strip(rep, sid)
        xy = np.array(s['curb_xy'], float)
        line = xy if _end(end) == 'end' else xy[::-1]  # outwards at this end
        d = line[-1] - line[max(0, len(line) - 4)]
        d /= max(np.hypot(*d), 1e-9)
        more = _straight(line[-1], d, float(metres))
        e = next((x for x in s.get('extensions', []) if x['end'] == end), None)
        if e is None:
            e = {'end': end, 'points': [], 'turn_deg': 0.0, 'views': []}
            s.setdefault('extensions', []).append(e)
        e['points'] = e['points'] + more
        e['length_m'] = round(len(e['points']) * STEP_M, 1)
        e['steps'] = len(e['points'])
        e['edited'] = (e.get('edited', '') + f'; extended {float(metres):g} m straight by the agent').strip('; ')
        e['confidence'] = 'image-review'
        combine(s)
        done.append(f'{sid} {end}: extended {float(metres):g} m straight')
    return done
