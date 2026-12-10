"""motion: a moving vehicle's position at any time, its motion continued past its last pose (feature continued_motion).

Between its poses: linear, as the build's keyframes. Before its first pose: held there. After its last pose it drives on
at its last speed (from its last pose and the latest pose at least MIN_DT_S before it) to the scene's end, instead of
standing where its annotation ends. Slower than MIN_SPEED_MPS (a vehicle that stopped) it stays held.

Removed: with the cameras given, from the first camera timestamp after its last pose at which no camera sees it within
VIEW_M, or its road ends, it is gone for the rest of the scene (the build hides it and scales it to zero; the audit's
checks skip it).

Where: with the street spec, a vehicle moving within ALONG_DEG of the street's axis follows the street in its lane: its
place across the road kept as a fraction of the way between the two curbs (so it follows the curb lines), its heading
turning to the street's over TURN_S. Any other (crossing traffic), or with no street spec, goes straight on at its last
heading. Either stops, and stays, where its footprint would leave the modelled road (a corner on a sidewalk, or on no
surface: toolkit.ground_mesh.Support, the build's own layout); without a street spec, EDGE_M inside the measured
ground's edge. A straight line drifts.

Plain Python and numpy, no Blender: the build (blender_modules/continue_motion_v001.py), the footprint audit
(audit_vehicle_footprints_v022.py) and astra look's boxes share it, so all three see the same motion.
"""
import json
import math
import pathlib

import numpy as np

FEATURE = 'continued_motion'
MIN_DT_S = 0.4        # the speed is taken over at least this long (nuScenes keyframes: 0.5 s apart)
MIN_SPEED_MPS = 0.5   # slower than this at its last pose: a vehicle that stopped; it stays held
ALONG_DEG = 30.0      # moving within this of the street's axis: it follows the street
TURN_S = 1.0          # its heading turns to the street's over this long
EDGE_M = 2.0          # without a street spec, a continued vehicle stops this far inside the measured ground's edge
VIEW_M = 40.0         # a continued vehicle no camera sees within this far is removed (as the held-vehicle report's range)
LIFT_M = 0.8          # the height above the ground its footprint is seen at
STEP_M, MAX_M = 0.25, 400.0  # the road is checked every STEP_M along the path, at most MAX_M on
ROAD = 'Metric_ground_and_road'
_cache = {}


def _xy(p):
    return np.array(p['location'][:2], float)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def end_velocity(poses):
    """(vx, vy) m/s at the last pose: from the latest pose at least MIN_DT_S before it (else the earliest); None with
    fewer than two poses."""
    if len(poses) < 2:
        return None
    last = poses[-1]
    prev = next((p for p in reversed(poses[:-1]) if (last['timestamp_us'] - p['timestamp_us']) / 1e6 >= MIN_DT_S), poses[0])
    dt = (last['timestamp_us'] - prev['timestamp_us']) / 1e6
    return (_xy(last) - _xy(prev)) / dt if dt > 0 else None


def start_velocity(poses):
    """(vx, vy) m/s at the first pose, the same way (for reports: before its first pose a vehicle is held)."""
    if len(poses) < 2:
        return None
    first = poses[0]
    nxt = next((p for p in poses[1:] if (p['timestamp_us'] - first['timestamp_us']) / 1e6 >= MIN_DT_S), poses[-1])
    dt = (nxt['timestamp_us'] - first['timestamp_us']) / 1e6
    return (_xy(nxt) - _xy(first)) / dt if dt > 0 else None


def street_support(run, street_rel):
    """The street spec's support layout (toolkit.ground_mesh.Support), or None when there is none or it cannot be read."""
    if not street_rel:
        return None
    try:
        from toolkit.ground_mesh import Support
        return Support(json.loads((pathlib.Path(run) / street_rel).read_text()), run)
    except Exception:  # a scene without curb fits: the straight line and the ground's edge
        return None


def _bounds(ground):
    """(x0, y0, x1, y1) of the measured ground less EDGE_M; None without a measured ground (the plane: no edge)."""
    grid = getattr(ground, 'grid', None)
    if grid is None:
        return None
    ny, nx = np.asarray(grid.z).shape
    x0, y0 = (float(v) for v in grid.origin)
    return (x0 + EDGE_M, y0 + EDGE_M, x0 + (nx - 1) * grid.step - EDGE_M, y0 + (ny - 1) * grid.step - EDGE_M)


def _path(c, d):
    """(x, y, heading) d metres on along continuation c's path."""
    if c['mode'] == 'street':
        sup = c['street']
        s = c['s0'] + c['sign'] * d
        lo, hi = sup.edge('right', s), sup.edge('left', s)
        t = lo + c['frac'] * (hi - lo)
        s2 = s + c['sign'] * 0.5
        lo2, hi2 = sup.edge('right', s2), sup.edge('left', s2)
        t2 = lo2 + c['frac'] * (hi2 - lo2)
        ax, la = np.array(sup.axis, float), np.array(sup.lateral, float)
        p, p2 = s * ax + t * la, s2 * ax + t2 * la
        return float(p[0]), float(p[1]), math.atan2(p2[1] - p[1], p2[0] - p[0])
    p = c['xy'] + c['direction'] * d
    return float(p[0]), float(p[1]), c['yaw']


def _footprint(x, y, heading, dims):
    if not dims:
        return [(x, y)]
    hl, hw = dims[0] / 2, dims[1] / 2
    ch, sh = math.cos(heading), math.sin(heading)
    return [(x, y)] + [(x + a * ch - b * sh, y + a * sh + b * ch) for a, b in ((hl, hw), (hl, -hw), (-hl, hw), (-hl, -hw))]


def _reach(c, dims, ground):
    """How far it can go: the last STEP_M before its footprint leaves the road (only the points of it on the road at its
    last pose are checked: a vehicle ending half on a curb is not stopped by that), or the measured ground's edge."""
    sup = c['street']
    if sup is None:
        b = _bounds(ground)
        if b is None:
            return math.inf
        p, d = c['xy'], c['direction']
        if not (b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]):
            return 0.0
        s = math.inf
        for i, (lo, hi) in enumerate(((b[0], b[2]), (b[1], b[3]))):
            if d[i] > 1e-12:
                s = min(s, (hi - p[i]) / d[i])
            elif d[i] < -1e-12:
                s = min(s, (lo - p[i]) / d[i])
        return float(max(0.0, s))
    on = lambda pt: sup.at(*pt)['surface'] == ROAD  # noqa: E731
    keep = [k for k, pt in enumerate(_footprint(*_path(c, 0.0), dims)) if on(pt)]
    if not keep:
        return 0.0
    d = 0.0
    while d < MAX_M:
        pts = _footprint(*_path(c, d + STEP_M), dims)
        if not all(on(pts[k]) for k in keep):
            return d
        d += STEP_M
    return d


def _views(cams):
    """Per camera: sorted timestamps and (inverse pose, K, width, height) of its frames."""
    key = ('views', id(cams))
    if key not in _cache:
        out = []
        for c in cams['cameras'].values():
            fr = sorted(c['frames'], key=lambda f: f['timestamp_us'])
            out.append((np.array([f['timestamp_us'] for f in fr], float),
                        [(np.linalg.inv(np.array(f['world_from_cv'], float)), np.array(f['K'], float)) for f in fr],
                        c['width'], c['height']))
        _cache[key] = out
    return _cache[key]


def seen(cams, t_us, points):
    """Whether a camera (its frame nearest t_us) sees any of the world points within VIEW_M."""
    pts = np.c_[np.asarray(points, float), np.ones(len(points))]
    for tt, frames, w, h in _views(cams):
        inv, K = frames[int(np.abs(tt - t_us).argmin())]
        q = (inv @ pts.T).T
        q = q[(q[:, 2] > 0.5) & (q[:, 2] <= VIEW_M)]
        if len(q):
            u = (K @ q[:, :3].T).T
            u = u[:, :2] / u[:, 2:3]
            if ((u[:, 0] >= 0) & (u[:, 0] < w) & (u[:, 1] >= 0) & (u[:, 1] < h)).any():
                return True
    return False


def continuation(v, ground=None, street=None, cams=None):
    """How vehicle v (a spec entry: poses, dimensions_lwh_m) moves after its last pose: {t_us, xy, z, yaw, velocity,
    speed_mps, state, mode, reach_m}. state: 'continued' (it moves on), 'stopped' (slower than MIN_SPEED_MPS: held) or
    'one pose' (held). mode: 'street' (along the street, in its lane) or 'straight'."""
    poses = v['poses']
    key = (v.get('object_name'), id(poses), len(poses), poses[-1]['timestamp_us'], id(ground), id(street), id(cams))
    if key in _cache:
        return _cache[key]
    last = poses[-1]
    vel = end_velocity(poses)
    speed = float(np.hypot(*vel)) if vel is not None else 0.0
    state = 'one pose' if vel is None else 'stopped' if speed < MIN_SPEED_MPS else 'continued'
    c = {'t_us': int(last['timestamp_us']), 'xy': _xy(last), 'z': float(last['location'][2]), 'yaw': float(last['yaw']),
         'velocity': vel, 'speed_mps': speed, 'state': state, 'mode': 'straight', 'reach_m': 0.0, 'street': None,
         'removed_us': None}
    if state == 'continued':
        c['direction'] = vel / speed
        if street is not None:
            along = float(np.dot(c['direction'], street.axis))
            if abs(along) >= math.cos(math.radians(ALONG_DEG)):
                s0, t0 = street.st(*c['xy'])
                lo, hi = street.edge('right', s0), street.edge('left', s0)
                c.update(mode='street', s0=s0, sign=1.0 if along > 0 else -1.0, frac=(t0 - lo) / (hi - lo) if hi != lo else 0.5)
            c['street'] = street
        c['reach_m'] = _reach(c, v.get('dimensions_lwh_m'), ground)
        if cams is not None:  # removed at the first camera timestamp no camera sees it within VIEW_M, or its road ends
            times = sorted({f['timestamp_us'] for cam in cams['cameras'].values() for f in cam['frames']})
            for t in (t for t in times if t > c['t_us']):
                x, y, yaw, stopped = at(c, t)
                z = (float(ground.z(x, y)) if ground is not None else c['z']) + LIFT_M
                if stopped or not seen(cams, t, [(px, py, z) for px, py in _footprint(x, y, yaw, v.get('dimensions_lwh_m'))]):
                    c['removed_us'] = int(t)
                    break
    _cache[key] = c
    return c


def at(c, t_us):
    """(x, y, yaw, stopped) at t_us >= the last pose, for continuation c: yaw in the poses' convention (radians,
    counter-clockwise from +x), turning from the last pose's to the path's over TURN_S."""
    if c['state'] != 'continued' or t_us <= c['t_us']:
        return float(c['xy'][0]), float(c['xy'][1]), c['yaw'], False
    dist = c['speed_mps'] * (t_us - c['t_us']) / 1e6
    x, y, heading = _path(c, min(dist, c['reach_m']))
    w = min(1.0, (t_us - c['t_us']) / 1e6 / TURN_S) if c['mode'] == 'street' else 1.0
    return x, y, c['yaw'] + w * _wrap(heading - c['yaw']), bool(dist >= c['reach_m'])


def pose_at(v, t_us, ground=None, street=None, continued=True, cams=None):
    """(xyz, yaw, where) of vehicle v at t_us. where: 'track' (between its poses), 'before' (held at its first pose),
    'after' (past its last pose: continued, or held when `continued` is False or it had stopped) or, with the cameras,
    'removed' (from its removal on: the pose where it was removed). After its last pose z
    keeps the last pose's height above the ground (the ground's rise added) when a ground is given, else the last z."""
    poses = v['poses']
    tt = np.array([p['timestamp_us'] for p in poses], float)
    if t_us < tt[0]:
        return np.array(poses[0]['location'], float), float(poses[0]['yaw']), 'before'
    if t_us <= tt[-1]:
        xyz = np.array([p['location'] for p in poses], float)
        yaw = np.unwrap([p['yaw'] for p in poses])
        return np.array([np.interp(t_us, tt, xyz[:, i]) for i in range(3)]), float(np.interp(t_us, tt, yaw)), 'track'
    last = poses[-1]
    if not continued:
        return np.array(last['location'], float), float(last['yaw']), 'after'
    c = continuation(v, ground, street, cams)
    gone = c['removed_us'] is not None and t_us >= c['removed_us']
    x, y, yaw, _ = at(c, c['removed_us'] if gone else t_us)
    z = c['z'] + (float(ground.z(x, y)) - float(ground.z(*c['xy'])) if ground is not None else 0.0)
    return np.array([x, y, z]), yaw, 'removed' if gone else 'after'
