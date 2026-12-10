"""rigid_world: each LiDAR keyframe's height and tilt corrected so that every frame agrees on one world (feature
`rigid_world`, run by ingest).

    python -m toolkit.rigid_world --dataset <nuscenes scene dir> [--config config/ingest_defaults.json]   # report only

nuScenes ego poses always have z = 0 (the localization is 2D), so on a slope the same ground lands at different heights
depending on when it was seen: on a ramp the first keyframes' sweeps can lie up to a metre below the later ones.
Each sweep is accurate on its own; the pose that places it in the world is wrong. This module measures, from the
LiDAR alone, one correction per keyframe: a height offset and a tilt (the ground's gradient) about the ego position,
fitted so that the flat ground cells the sweeps share agree (least squares with one unknown height per cell, Huber
weights). The first keyframe stays fixed (z = 0 is still the road under the first ego pose), and the tilts are pulled
weakly towards zero (the poses' own pitch and roll decide the world's overall tilt, which relative heights cannot).

A correction maps a world point p (placed with the log's pose) to R p + (0, 0, c): a rotation about the world origin
that turns the vertical into the normal of z = gx x + gy y, plus a height offset, so z' ~= z + c + gx x + gy y. Camera
exposures between keyframes take the parameters interpolated in time. ingest writes
derived/geometry/pose_corrections_v001.json and derived/geometry/annotations_v001.json (every annotation in the
corrected world); Corrections.load(run) reads the corrections (the identity when the file is absent).
"""
import argparse
import json
import pathlib

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

CORRECTIONS = 'derived/geometry/pose_corrections_v001.json'
ANNOTATIONS = 'derived/geometry/annotations_v001.json'
FEATURE = 'rigid_world'


def _rot(q):
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _tilt(gx, gy):
    """The rotation turning (0, 0, 1) into the normal of z = gx x + gy y."""
    n = np.array([-gx, -gy, 1.0]) / np.sqrt(1 + gx * gx + gy * gy)
    axis = np.cross([0.0, 0.0, 1.0], n)
    s = np.linalg.norm(axis)
    if s < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(axis / s * np.arctan2(s, n[2])).as_matrix()


class Corrections:
    """Per-keyframe corrections (c, gx, gy at timestamps), interpolated in time; the identity without keyframes."""

    def __init__(self, times_us=(), c=(), gx=(), gy=()):
        self.t, self.c, self.gx, self.gy = (np.asarray(v, float) for v in (times_us, c, gx, gy))

    @classmethod
    def load(cls, run):
        f = pathlib.Path(run) / CORRECTIONS
        if not f.is_file():
            return cls()
        k = json.loads(f.read_text())['keyframes']
        return cls([r['timestamp_us'] for r in k], [r['c_m'] for r in k], [r['gx'] for r in k], [r['gy'] for r in k])

    def __bool__(self):
        return len(self.t) > 0

    def params(self, t_us):
        if not self:
            return 0.0, 0.0, 0.0
        return tuple(float(np.interp(t_us, self.t, v)) for v in (self.c, self.gx, self.gy))

    def matrix(self, t_us):
        """4 x 4: corrected world from log world, at time t_us."""
        c, gx, gy = self.params(t_us)
        m = np.eye(4)
        m[:3, :3] = _tilt(gx, gy)
        m[2, 3] = c
        return m

    def points(self, pts, t_us):
        m = self.matrix(t_us)
        return np.asarray(pts, float) @ m[:3, :3].T + m[:3, 3]

    def unpoints(self, pts, t_us):
        """Corrected world points back into the log's world (for projecting with the log's poses)."""
        m = self.matrix(t_us)
        return (np.asarray(pts, float) - m[:3, 3]) @ m[:3, :3]

    def quaternion(self, q_wxyz, t_us):
        """An orientation (w, x, y, z) in the log world turned into the corrected one."""
        x, y, z, w = Rotation.from_matrix(self.matrix(t_us)[:3, :3] @ _rot(q_wxyz)).as_quat()
        return [float(w), float(x), float(y), float(z)]


def _tables(data, names):
    meta = pathlib.Path(data) / 'v1.0-trainval'
    return {n: json.loads((meta / f'{n}.json').read_text()) for n in names}


def keyframe_sweeps(data, origin, cfg, samples=None):
    """The keyframe LIDAR_TOP sweeps in time order: [(sample_token, timestamp, static points in the log world, ego xyz)],
    annotated objects left out (with fusion's margin), as fuse_geometry reads them."""
    t = _tables(data, ['sample_data', 'calibrated_sensor', 'ego_pose', 'sample_annotation'])
    cal = {r['token']: r for r in t['calibrated_sensor']}
    pose = {r['token']: r for r in t['ego_pose']}
    ann = {}
    for a in t['sample_annotation']:
        ann.setdefault(a['sample_token'], []).append(a)
    lidar = sorted([r for r in t['sample_data'] if 'LIDAR_TOP' in r['filename'] and r.get('is_key_frame', True)
                    and (samples is None or r['sample_token'] in samples)], key=lambda r: r['timestamp'])
    margin = np.array(cfg['fusion']['annotation_margin_m'])
    out = []
    for r in lidar:
        raw = np.fromfile(pathlib.Path(data) / r['filename'], dtype=np.float32).reshape(-1, 5)[:, :3].astype(float)
        c, p = cal[r['calibrated_sensor_token']], pose[r['ego_pose_token']]
        pts = (raw @ _rot(c['rotation']).T + c['translation']) @ _rot(p['rotation']).T + p['translation'] - origin
        keep = np.isfinite(pts).all(1)
        for a in ann.get(r['sample_token'], []):
            local = (pts - (np.array(a['translation']) - origin)) @ _rot(a['rotation'])
            keep &= ~np.all(np.abs(local) < np.array([a['size'][1], a['size'][0], a['size'][2]]) / 2 + margin, axis=1)
        out.append((r['sample_token'], r['timestamp'], pts[keep], np.array(p['translation']) - origin))
    return out


def ground_cells(pts, ego, rc):
    """One sweep's flat ground cells: (cell keys, x, y, z). Per `cell_m` cell between `range_min_m` and `range_max_m` of
    the ego, the median of the returns within `flat_band_m` of the lowest (at least two of them), kept where it lies within
    `surface_keep_m` of a robust quadratic surface around the ego (roofs, walls' tops and kerbs' faces left out)."""
    d = np.linalg.norm(pts[:, :2] - ego[:2], axis=1)
    p = pts[(d > rc['range_min_m']) & (d < rc['range_max_m'])]
    cell = np.floor(p[:, :2] / rc['cell_m']).astype(np.int64)
    key = (cell[:, 0] + (1 << 20)) << 21 | (cell[:, 1] + (1 << 20))
    order = np.lexsort((p[:, 2], key))
    key, p = key[order], p[order]
    start = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
    zmin = np.repeat(p[start, 2], np.diff(np.r_[start, len(key)]))
    low = p[:, 2] < zmin + rc['flat_band_m']
    ukey, inv = np.unique(key[low], return_inverse=True)
    n = np.bincount(inv)
    zs = p[low, 2]
    # median of the low returns per cell: sort by (cell, z) is kept, so take the middle element
    first = np.r_[0, np.cumsum(n)[:-1]]
    z = zs[first + (n - 1) // 2]
    cx = ((ukey >> 21) - (1 << 20) + 0.5) * rc['cell_m']
    cy = ((ukey & ((1 << 21) - 1)) - (1 << 20) + 0.5) * rc['cell_m']
    ok = n >= 2
    ukey, cx, cy, z = ukey[ok], cx[ok], cy[ok], z[ok]
    u, v = cx - ego[0], cy - ego[1]
    A = np.c_[np.ones_like(u), u, v, u * u, u * v, v * v]
    keep = np.ones(len(z), bool)
    for _ in range(4):
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        res = z - A @ coef
        mad = np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) < max(rc['surface_keep_m'], 2.5 * 1.4826 * mad) if _ < 3 else np.abs(res) < rc['surface_keep_m']
    return ukey[keep], cx[keep], cy[keep], z[keep]


def _observations(cells):
    """Stack the sweeps' cells, keeping the cells seen by two sweeps or more: (sweep index, cell index, x, y, z)."""
    k = np.concatenate([np.full(len(c[0]), i) for i, c in enumerate(cells)])
    key, x, y, z = (np.concatenate([c[j] for c in cells]) for j in range(4))
    ukey, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    shared = cnt[inv] >= 2
    _, cidx = np.unique(inv[shared], return_inverse=True)
    return k[shared], cidx, x[shared], y[shared], z[shared]


def consistency(obs, n_sweeps, dz=None):
    """Per sweep: the median height of its cells against the mean of the other sweeps at the same cells (m), after adding
    `dz` (each observation's correction; None: as logged)."""
    k, c, _, _, z = obs
    z = z + (0 if dz is None else dz)
    s, n = np.bincount(c, weights=z), np.bincount(c)
    other = (s[c] - z) / (n[c] - 1)
    return [float(np.median((z - other)[k == i])) if np.any(k == i) else None for i in range(n_sweeps)]


def fit(sweeps, rc):
    """Corrections per keyframe from the sweeps' shared ground cells. Returns (per keyframe dicts, observations,
    per-observation fitted dz)."""
    egos = np.array([s[3] for s in sweeps])
    cells = [ground_cells(s[2], s[3], rc) for s in sweeps]
    obs = _observations(cells)
    k, c, x, y, z = obs
    K, C, N = len(sweeps), int(c.max()) + 1, len(z)
    u, v = x - egos[k, 0], y - egos[k, 1]
    tilt = rc['fit_tilt']
    # Unknowns: dz_k, then gx_k and gy_k (when fitting tilt), and one height h_c per cell, eliminated in closed form
    # (h_c is the weighted mean of its corrected observations), which leaves a small dense system in the keyframes.
    nk = 3 * K if tilt else K
    rows = np.arange(N)
    cols = [k] + ([K + k, 2 * K + k] if tilt else [])
    vals = [np.ones(N)] + ([u, v] if tilt else [])
    A = sparse.csr_matrix((np.concatenate(vals), (np.tile(rows, len(cols)), np.concatenate(cols))), shape=(N, nk))
    B = sparse.csr_matrix((np.ones(N), (rows, c)), shape=(N, C))
    prior = np.zeros(nk)
    prior[0] = 1e6  # gauge: dz of the first keyframe is 0
    if tilt:
        prior[K:] = (rc['sigma_obs_m'] / np.tan(np.radians(rc['tilt_sigma_deg']))) ** 2
    w = np.ones(N)
    for _ in range(rc['iterations']):
        WA, WB = A.multiply(w[:, None]).tocsr(), B.multiply(w[:, None]).tocsr()
        d = np.asarray(WB.sum(0)).ravel()
        dinv = np.where(d > 0, 1 / np.maximum(d, 1e-12), 0.0)
        AtWB = (A.T @ WB).tocsr()
        S = (A.T @ WA).toarray() - (AtWB @ sparse.diags(dinv) @ AtWB.T).toarray() + np.diag(prior)
        btz = WB.T @ z
        rhs = -(WA.T @ z) + AtWB @ (dinv * btz)
        theta = np.linalg.solve(S, rhs)
        h = dinv * (AtWB.T @ theta + btz)
        r = A @ theta - h[c] + z
        a = np.abs(r)
        w = np.where(a < rc['huber_m'], 1.0, rc['huber_m'] / np.maximum(a, 1e-9))
        w[a > rc['reject_m']] = 0.0
    sol = theta
    dz = sol[:K]
    gx, gy = (sol[K:2 * K], sol[2 * K:3 * K]) if tilt else (np.zeros(K), np.zeros(K))
    fitted = dz[k] + gx[k] * u + gy[k] * v
    used = np.bincount(k, weights=(w > 0).astype(float), minlength=K)
    out = []
    for i, s in enumerate(sweeps):
        out.append({'sample_token': s[0], 'timestamp_us': int(s[1]), 'ego_local': [round(float(e), 4) for e in s[3]],
                    'dz_m': round(float(dz[i]), 4), 'gx': round(float(gx[i]), 6), 'gy': round(float(gy[i]), 6),
                    'c_m': round(float(dz[i] - gx[i] * s[3][0] - gy[i] * s[3][1]), 4),
                    'tilt_deg': round(float(np.degrees(np.arctan(np.hypot(gx[i], gy[i])))), 3),
                    'ground_cells': int(len(cells[i][0])), 'shared_cells_used': int(used[i])})
    return out, obs, fitted, w


def measure(data, origin, cfg, samples=None):
    """Fit the corrections of a scene: {'keyframes': [...], 'before_m', 'after_m', 'summary'} plus Corrections."""
    rc = cfg['rigid_world']
    sweeps = keyframe_sweeps(data, np.asarray(origin, float), cfg, samples)
    keyframes, obs, fitted, w = fit(sweeps, rc)
    before = consistency(obs, len(sweeps))
    after = consistency(obs, len(sweeps), fitted)
    for r, b, a in zip(keyframes, before, after):
        r['offset_before_m'] = None if b is None else round(b, 4)
        r['offset_after_m'] = None if a is None else round(a, 4)
    absb = np.abs([b for b in before if b is not None])
    absa = np.abs([a for a in after if a is not None])
    flags = [f'keyframe {i}: only {r["shared_cells_used"]} shared ground cells' for i, r in enumerate(keyframes)
             if r['shared_cells_used'] < rc['min_cells']]
    flags += [f'keyframe {i}: still {r["offset_after_m"]:+.3f} m off the others after the correction'
              for i, r in enumerate(keyframes) if r['offset_after_m'] is not None and abs(r['offset_after_m']) > rc['flag_after_m']]
    summary = {'keyframes': len(keyframes), 'max_abs_offset_before_m': round(float(absb.max()), 4),
               'median_abs_offset_before_m': round(float(np.median(absb)), 4),
               'max_abs_offset_after_m': round(float(absa.max()), 4),
               'median_abs_offset_after_m': round(float(np.median(absa)), 4),
               'dz_range_m': [round(float(min(r['dz_m'] for r in keyframes)), 4), round(float(max(r['dz_m'] for r in keyframes)), 4)],
               'max_tilt_deg': round(float(max(r['tilt_deg'] for r in keyframes)), 3),
               'observations': int(len(obs[4])), 'rejected': int((w == 0).sum())}
    report = {'method': 'flat ground cells shared by the keyframe sweeps; one height and tilt per keyframe and one height per '
                        'cell, least squares with Huber weights; first keyframe fixed, tilts pulled towards the poses own',
              'parameters': rc, 'summary': summary, 'flags': flags, 'keyframes': keyframes}
    corr = Corrections([r['timestamp_us'] for r in keyframes], [r['c_m'] for r in keyframes],
                       [r['gx'] for r in keyframes], [r['gy'] for r in keyframes])
    return report, corr


def corrected_annotations(data, origin, corr):
    """Every sample annotation a photo shows (toolkit/seen.py: with a photo for every camera, all
    of them) in the corrected world (local coordinates, the correction of its keyframe's time)."""
    from toolkit.seen import seen_boxes
    t = _tables(data, ['sample_annotation', 'sample', 'instance', 'category', 'attribute'])
    seen = seen_boxes(data)
    unseen = sum(a['token'] not in seen for a in t['sample_annotation'])
    ts = {s['token']: s['timestamp'] for s in t['sample']}
    cat = {c['token']: c['name'] for c in t['category']}
    inst = {i['token']: cat[i['category_token']] for i in t['instance']}
    att = {a['token']: a['name'] for a in t['attribute']}
    rows = []
    for a in sorted(t['sample_annotation'], key=lambda a: (ts[a['sample_token']], a['instance_token'])):
        if a['token'] not in seen:
            continue
        tt = ts[a['sample_token']]
        p = corr.points(np.array(a['translation'], float) - origin, tt) if corr else np.array(a['translation']) - origin
        rows.append({'token': a['token'], 'instance_token': a['instance_token'], 'category': inst.get(a['instance_token']),
                     'attributes': [att[x] for x in a['attribute_tokens']], 'sample_token': a['sample_token'],
                     'timestamp_us': tt, 'translation_local': [round(float(v), 4) for v in p],
                     'rotation_wxyz': corr.quaternion(a['rotation'], tt) if corr else a['rotation'],
                     'size_wlh': a['size'], 'num_lidar_pts': a.get('num_lidar_pts')})
    return {'schema': 'astra-annotations-v001', 'frame': 'world_v001 local coordinates (nuScenes global minus origin), '
            'each keyframe corrected by derived/geometry/pose_corrections_v001.json' if corr else
            'world_v001 local coordinates (nuScenes global minus origin)',
            'fields': 'translation_local: box centre (m); rotation_wxyz: box orientation; size_wlh: nuScenes width, length, height',
            **({'boxes_in_no_photo': f'{unseen} annotation boxes no photo shows are left out: objects are placed only from '
                                     'what the photos show (specs check refuses the others)'} if unseen else {}),
            'annotations': rows}


def main():
    ap = argparse.ArgumentParser(description='Report the rigid-world corrections of a scene (no files written)')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--config')
    a = ap.parse_args()
    from toolkit.ingest import load_config
    cfg = load_config(a.config)
    t = _tables(a.dataset, ['sample_data', 'ego_pose'])
    pose = {r['token']: r for r in t['ego_pose']}
    first = min((r for r in t['sample_data'] if 'LIDAR_TOP' in r['filename']), key=lambda r: r['timestamp'])
    report, _ = measure(a.dataset, np.array(pose[first['ego_pose_token']]['translation']), cfg)
    print(json.dumps(report['summary'], indent=1))
    for i, r in enumerate(report['keyframes']):
        print(f'{i:2d} dz {r["dz_m"]:+.3f} m  tilt {r["tilt_deg"]:.3f} deg  offset {r["offset_before_m"]:+.3f} -> '
              f'{r["offset_after_m"]:+.3f} m  cells {r["shared_cells_used"]}')


if __name__ == '__main__':
    main()
