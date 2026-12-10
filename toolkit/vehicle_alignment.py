"""vehicle-alignment: every vehicle against the photos in many frames, with masks its own LiDAR confirms (feature
`frame_alignment`).

    astra alignment --run RUN_DIR --spec derived/agents/vehicle_specs_vNNN.json --out derived/agents/alignment_vNNN.json
                    [--frames 8] [--vehicles NAME ...]

Each vehicle of the spec is placed as the build places it (x, y and heading from its poses at the photo's time; the
height from the ground, toolkit.ground, plus `support_offset_m`; `static_orientation_euler` and `dynamic_support_poses`
as given) and projected through the exact cameras into the keyframe photos where it is in view: up to --frames per
vehicle, the largest views first, spread over the cameras. In each photo its own mask is found by its LiDAR returns of
that keyframe (inside its annotated box, above the ground, moved to the photo's time): the SAM3 vehicle mask (outdoor3D's,
or the project's astra segment masks) holding most of them, and at least half. A mask that two vehicles' returns both
claim, or no mask, is not used: a neighbour's mask cannot be. Nearer vehicles hide farther ones; the pixels of thin
objects' masks (poles, people, trees, signs) are left out of the comparison, since they may hide the vehicle in the photo.

Per vehicle and photo: IoU, the centroid's offset across and up (px; + is right and down), the bottom edge's offset (px)
and the height ratio (rendered over photo, when the mask does not touch the image border). Writes the report (never
overwrites) with a summary and the frames where a vehicle is off (IoU under OFF_IOU or the bottom edge more than OFF_PX
away), and a review sheet <out>.jpg of the worst vehicles (green: the photo's mask, magenta: the render).
`astra align` (toolkit/align.py) and `astra vehicle-fit` (toolkit/vehicle_fit.py) use the same placement and masks.
"""
import argparse
import json
import math
import pathlib

import numpy as np
from scipy.spatial.transform import Rotation

from toolkit import photo_stats as ps
from toolkit import rigid_world
from toolkit.ground import Ground
from toolkit.runtime import RunLog, require_project, write_new_json

PRODUCER = 'toolkit.vehicle_alignment'
FEATURE = 'frame_alignment'
VEHICLE_PROMPTS = ('car', 'truck', 'bus', 'trailer', 'van', 'vehicle', 'construction_vehicle', 'motorcycle')
THIN_PROMPTS = ('pole', 'traffic_light', 'tree', 'pedestrian', 'person', 'bicycle', 'traffic_cone', 'fence', 'sign',
                'traffic_sign', 'street_light')
MIN_AREA_PX, MAX_RANGE_M, MARGIN_PX = 1200, 45.0, 40
MIN_HITS, OFF_IOU, OFF_PX = 5, 0.5, 10.0


def rot(q):
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def simplify(verts, faces, cell=0.05):
    """Vertex clustering: a silhouette-faithful mesh with a few thousand faces."""
    key = np.floor(np.asarray(verts, float) / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    nv = np.zeros((inv.max() + 1, 3))
    np.add.at(nv, inv, verts)
    nv /= np.bincount(inv)[:, None]
    f = inv[np.asarray(faces)]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return nv, np.unique(np.sort(f, axis=1), axis=0)


def box_mesh(l, w, h):
    v = np.array([[x * l / 2, y * w / 2, z * h] for x in (-1, 1) for y in (-1, 1) for z in (0, 1)])
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6],
                  [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def raster(uv, faces, x0, y0, w, h):
    import cv2
    img = np.zeros((h, w), np.uint8)
    tri = np.round(uv[faces] - [x0, y0]).astype(np.int32)
    cv2.fillPoly(img, list(tri), 1)
    return img.astype(bool)


class Scene:
    """A project's cameras, ground, annotations, keyframe LiDAR (rigid world when it applies) and photo masks."""

    def __init__(self, run, spec):
        self.run = pathlib.Path(run)
        self.spec = spec
        self.cams = json.loads((self.run / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
        self.world = json.loads((self.run / 'derived/geometry/world_v001.json').read_text())
        self.ground = Ground.load(self.run, self.world)
        self.origin = np.array(self.world['origin_global'], float)
        self.corr = rigid_world.Corrections.load(self.run)
        meta = self.run / 'data' / 'v1.0-trainval'
        tab = lambda n: json.loads((meta / f'{n}.json').read_text())  # noqa: E731
        sd = tab('sample_data')
        self.cal, self.ego = {r['token']: r for r in tab('calibrated_sensor')}, {r['token']: r for r in tab('ego_pose')}
        self.lidar = {r['sample_token']: r for r in sd if 'LIDAR_TOP' in r['filename'] and r.get('is_key_frame', True)}
        corrected = self.run / rigid_world.ANNOTATIONS
        if corrected.is_file():
            rows = json.loads(corrected.read_text())['annotations']
            self.ann = {(r['sample_token'], r['instance_token']): (np.array(r['translation_local'], float), rot(r['rotation_wxyz']),
                                                                    np.array(r['size_wlh'], float), r['timestamp_us'])
                        for r in rows}
        else:
            ts = {s['token']: s['timestamp'] for s in tab('sample')}
            self.ann = {(a['sample_token'], a['instance_token']): (np.array(a['translation'], float) - self.origin, rot(a['rotation']),
                                                                    np.array(a['size'], float), ts[a['sample_token']])
                        for a in tab('sample_annotation')}
        self.track = {}
        for (st, inst), (c, _, _, t) in self.ann.items():
            self.track.setdefault(inst, []).append((t, c))
        for v in self.track.values():
            v.sort(key=lambda x: x[0])
        self.steps = {(c, f['index']): st for c, f, st in ps.keyframes(self.run)}
        self.seg = ps.segmentation(self.run)
        self._scans, self._meshes, self._masks = {}, {}, {}

    # -- inputs -------------------------------------------------------------------------------------------------------
    def scan(self, sample_token):
        if sample_token not in self._scans:
            r = self.lidar[sample_token]
            raw = np.fromfile(self.run / 'data' / r['filename'], dtype=np.float32).reshape(-1, 5)[:, :3].astype(float)
            c, e = self.cal[r['calibrated_sensor_token']], self.ego[r['ego_pose_token']]
            p = (raw @ rot(c['rotation']).T + c['translation']) @ rot(e['rotation']).T + e['translation'] - self.origin
            self._scans[sample_token] = (self.corr.points(p, r['timestamp']) if self.corr else p, r['timestamp'])
        return self._scans[sample_token]

    def mesh(self, v):
        key = v.get('metric_mesh_path') or ('box', tuple(v['dimensions_lwh_m']))
        if key not in self._meshes:
            if v.get('metric_mesh_path'):
                m = np.load(self.run / v['metric_mesh_path'])
                self._meshes[key] = simplify(m['vertices'], m['faces'])
            else:
                self._meshes[key] = box_mesh(*v['dimensions_lwh_m'])
        return self._meshes[key]

    def masks(self, camera, index):
        """[(name, prompt, path)] of the instance masks in this photo."""
        st = self.steps.get((camera, index))
        if st is None:
            return []
        out = []
        if self.seg and (self.seg / camera).is_dir():
            for d in sorted((self.seg / camera).iterdir()):
                f = d / f'{st}_{d.name}_mask.jpg'
                if d.is_dir() and f.is_file():
                    out.append((d.name, d.name.rsplit('_', 1)[0], f))
        for pdir in sorted((self.run / 'derived' / 'masks').glob('*')):
            for f in sorted((pdir / camera).glob(f'{st}_*.jpg')):
                out.append((f'{pdir.name}:{f.stem}', pdir.name, f))
        return out

    def load_mask(self, path):
        if path not in self._masks:
            from PIL import Image
            self._masks[path] = np.asarray(Image.open(path).convert('L')) > 127
        return self._masks[path]

    # -- the build's placement ----------------------------------------------------------------------------------------
    def placement(self, v, t_us, adjust=None):
        """(R, T): world from vehicle at time t_us, as the build places it; `adjust` (dx, dy, dyaw): in the vehicle's
        frame, applied on top (toolkit.align)."""
        if v.get('static'):
            p = v['poses'][len(v['poses']) // 2]
            x, y = p['location'][0], p['location'][1]
            eul = list(v.get('static_orientation_euler') or (0.0, 0.0, p['yaw']))
            z = None
        elif v.get('dynamic_support_poses'):
            q = v['dynamic_support_poses']
            tt = [r['timestamp_us'] for r in q]
            loc = [float(np.interp(t_us, tt, [r['location'][i] for r in q])) for i in range(3)]
            eu = np.unwrap(np.array([r['rotation_euler'] for r in q], float), axis=0)
            eul = [float(np.interp(t_us, tt, eu[:, i])) for i in range(3)]
            x, y, z = loc
        else:
            q = v['poses']
            tt = [r['timestamp_us'] for r in q]
            x, y = (float(np.interp(t_us, tt, [r['location'][i] for r in q])) for i in range(2))
            eul = [0.0, 0.0, float(np.interp(t_us, tt, np.unwrap([r['yaw'] for r in q])))]
            z = None
        if adjust is not None:
            dx, dy, dyaw = adjust
            c, s = math.cos(eul[2]), math.sin(eul[2])
            x, y, eul[2] = x + c * dx - s * dy, y + s * dx + c * dy, eul[2] + dyaw
        if z is None:
            z = self.ground.z(x, y) + (v.get('support_offset_m', 0.0) if v.get('static') else 0.0)
        return Rotation.from_euler('xyz', eul).as_matrix(), np.array([x, y, z], float)

    def project(self, cam, frame, verts, R, T):
        Tc, K = np.array(frame['world_from_cv']), np.array(frame['K'])
        c3 = (verts @ R.T + T - Tc[:3, 3]) @ Tc[:3, :3]
        if (c3[:, 2] < 0.3).any():
            return None, None
        uv = c3 @ K.T
        return uv[:, :2] / uv[:, 2:3], float(np.linalg.norm(T - Tc[:3, 3]))

    # -- own masks ----------------------------------------------------------------------------------------------------
    def lidar_hits(self, v, cam, frame):
        """Pixels of the vehicle's own LiDAR returns of this keyframe, moved to the photo's time; None if not annotated."""
        a = self.ann.get((frame['sample_token'], v['instance_token']))
        if a is None or frame['sample_token'] not in self.lidar:
            return None
        c, Rb, (w, l, h), _ = a
        pts, t_scan = self.scan(frame['sample_token'])
        loc = (pts - c) @ Rb
        inside = (np.abs(loc[:, 0]) < l / 2 + 0.1) & (np.abs(loc[:, 1]) < w / 2 + 0.1) & (loc[:, 2] > -h / 2 + 0.15) & \
            (loc[:, 2] < h / 2 + 0.1)
        p = pts[inside]
        tr = self.track.get(v['instance_token'], [])
        if not v.get('static') and len(tr) > 1:
            ts = np.array([x[0] for x in tr], float)
            cs = np.array([x[1] for x in tr])
            k = int(np.clip(np.searchsorted(ts, t_scan), 1, len(ts) - 1))
            vel = (cs[k] - cs[k - 1]) / max((ts[k] - ts[k - 1]) / 1e6, 1e-3)
            p = p + vel * (frame['timestamp_us'] - t_scan) / 1e6
        Tc, K = np.array(frame['world_from_cv']), np.array(frame['K'])
        c3 = (p - Tc[:3, 3]) @ Tc[:3, :3]
        c3 = c3[c3[:, 2] > 0.5]
        uv = c3 @ K.T
        uv = (uv[:, :2] / uv[:, 2:3]).astype(int)
        W, H = self.cams[cam]['width'], self.cams[cam]['height']
        return uv[(uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)]

    def own_masks(self, cam, frame, vehicles):
        """{object_name: (mask name, hits in it, hits in view)} for the vehicles whose own mask is unambiguous."""
        cands = [(n, f) for n, p, f in self.masks(cam, frame['index']) if p in VEHICLE_PROMPTS]
        claims = {}
        for v in vehicles:
            hits = self.lidar_hits(v, cam, frame)
            if hits is None or len(hits) < MIN_HITS:
                continue
            counts = [(int(self.load_mask(f)[hits[:, 1], hits[:, 0]].sum()), n) for n, f in cands]
            if not counts:
                continue
            counts.sort(reverse=True)
            best, name = counts[0]
            second = counts[1][0] if len(counts) > 1 else 0
            if best >= max(MIN_HITS, 0.5 * len(hits)) and second < 0.5 * best:
                claims.setdefault(name, []).append((v['object_name'], best, len(hits)))
        out = {}
        for name, who in claims.items():
            if len(who) == 1:  # a mask two vehicles' returns both claim is a merged or a neighbour's mask
                out[who[0][0]] = (name, who[0][1], who[0][2])
        return out

    def ignore(self, cam, index):
        out = None
        for n, p, f in self.masks(cam, index):
            if p in THIN_PROMPTS:
                m = self.load_mask(f)
                out = m if out is None else out | m
        return out


class Obs:
    """One vehicle in one photo: the crop window and, inside it, the photo's mask, the pixels left out and the nearer
    vehicles' silhouettes (which hide it wherever it is placed)."""

    def __init__(self, cam, frame, window, mask, ignore, hidden, mask_name, hits, cut):
        self.cam, self.frame, self.window = cam, frame, window
        self.mask, self.ignore, self.hidden = mask, ignore, hidden
        self.mask_name, self.hits, self.cut = mask_name, hits, cut


def render_in(scene, v, ob, R, T, scale=(1.0, 1.0, 1.0)):
    verts, faces = scene.mesh(v)
    uv, _ = scene.project(ob.cam, ob.frame, verts * np.asarray(scale), R, T)
    if uv is None:
        return None
    x0, y0, w, h = ob.window
    return raster(uv, faces, x0, y0, w, h) & ~ob.hidden


def compare(render, ob):
    valid = ~ob.ignore
    r, m = render & valid, ob.mask & valid
    union = (r | m).sum()
    if not r.any() or not m.any() or union == 0:
        return None
    ry, rx = np.nonzero(r)
    my, mx = np.nonzero(m)
    res = {'iou': float((r & m).sum() / union), 'dx_px': float(rx.mean() - mx.mean()), 'dy_px': float(ry.mean() - my.mean()),
           'bottom_px': float(np.percentile(ry, 98) - np.percentile(my, 98))}
    if not ob.cut:
        res['height_ratio'] = float((np.percentile(ry, 98) - np.percentile(ry, 2)) / max(np.percentile(my, 98) - np.percentile(my, 2), 1))
    return res


_SCENE = None  # the scene the worker processes read (fork)


def measurable(v):
    return 'bicycle' not in v.get('category', '')  # thin: no vehicle mask; left out


def collect(scene, vehicles=None, max_frames=8, workers=16):
    """{object_name: [Obs]}: each vehicle's photos with a confirmed own mask, the largest first, spread over cameras."""
    vs = [v for v in scene.spec['vehicles'] if measurable(v) and (vehicles is None or v['object_name'] in vehicles)]
    # rank the photos per vehicle by the projected size of its box
    cand = {v['object_name']: [] for v in vs}
    for cam, c in scene.cams.items():
        for frame in c['frames']:
            for v in vs:
                R, T = scene.placement(v, frame['timestamp_us'])
                l, w, h = v['dimensions_lwh_m']
                corners = np.array([[x * l / 2, y * w / 2, z * h] for x in (-1, 1) for y in (-1, 1) for z in (0, 1)])
                uv, dist = scene.project(cam, frame, corners, R, T)
                if uv is None or dist > MAX_RANGE_M:
                    continue
                lo, hi = np.maximum(uv.min(0), 0), np.minimum(uv.max(0), [c['width'], c['height']])
                area = float(np.prod(np.maximum(hi - lo, 0)))
                if area >= MIN_AREA_PX:
                    cand[v['object_name']].append((area, cam, frame['index']))
    wanted = {}
    for name, lst in cand.items():
        lst.sort(reverse=True)
        by_cam = {}
        for a, cam, i in lst:
            by_cam.setdefault(cam, []).append((a, cam, i))
        queues, picked = sorted(by_cam.values(), key=lambda q: -q[0][0]), []
        while len(picked) < 3 * max_frames and any(queues):
            for q in queues:
                if q:
                    picked.append(q.pop(0))
        for rank, (a, cam, i) in enumerate(picked[:3 * max_frames]):
            wanted.setdefault((cam, i), []).append((name, rank))
    global _SCENE
    _SCENE = scene
    jobs = [(cam, i, names) for (cam, i), names in sorted(wanted.items())]
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(workers, len(jobs))) as pool:
            done = pool.map(_frame_obs, jobs, chunksize=1)
    else:
        done = [_frame_obs(j) for j in jobs]
    out = {v['object_name']: [] for v in vs}
    for rows in done:
        for name, rank, ob in rows:
            out[name].append((rank, ob))
    return {name: [ob for _, ob in sorted(lst, key=lambda x: x[0])][:max_frames] for name, lst in out.items()}


def _frame_obs(job):
    """One photo: the Obs of each vehicle that wanted it and has its own mask there."""
    cam, i, names = job
    scene = _SCENE
    frame = scene.cams[cam]['frames'][i]
    W, H = scene.cams[cam]['width'], scene.cams[cam]['height']
    every = scene.spec['vehicles']
    by_name = {v['object_name']: v for v in every}
    sil = []  # every vehicle in view, far to near: who hides whom
    for v in every:
        R, T = scene.placement(v, frame['timestamp_us'])
        verts, faces = scene.mesh(v)
        uv, dist = scene.project(cam, frame, verts, R, T)
        if uv is None or dist > MAX_RANGE_M * 1.5:
            continue
        lo, hi = np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int)
        if hi[0] < 0 or hi[1] < 0 or lo[0] >= W or lo[1] >= H:
            continue
        sil.append((dist, v['object_name'], uv, faces))
    sil.sort(key=lambda x: -x[0])
    dist_of = {n: d for d, n, _, _ in sil}
    mine = scene.own_masks(cam, frame, [by_name[n] for n in dist_of if measurable(by_name[n])])
    ign_full = scene.ignore(cam, i)
    rows = []
    for name, rank in names:
        if name not in mine or name not in dist_of:
            continue
        mname, hits, n_hits = mine[name]
        mask_full = next(scene.load_mask(f) for n, p, f in scene.masks(cam, i) if n == mname)
        own = next(x for x in sil if x[1] == name)
        ys, xs = np.nonzero(mask_full)
        lo = np.minimum([xs.min(), ys.min()], np.floor(own[2].min(0))) - MARGIN_PX
        hi = np.maximum([xs.max(), ys.max()], np.ceil(own[2].max(0))) + MARGIN_PX
        lo, hi = np.maximum(lo, 0).astype(int), np.minimum(hi, [W, H]).astype(int)
        x0, y0, w, h = int(lo[0]), int(lo[1]), int(hi[0] - lo[0]), int(hi[1] - lo[1])
        if w <= 0 or h <= 0:
            continue
        hidden = np.zeros((h, w), bool)
        for d, n, uv, faces in sil:
            if d < own[0] and n != name:
                hidden |= raster(uv, faces, x0, y0, w, h)
        cut = bool(xs.min() <= 1 or ys.min() <= 1 or xs.max() >= W - 2 or ys.max() >= H - 2)
        crop = mask_full[y0:y0 + h, x0:x0 + w]
        ign = ign_full[y0:y0 + h, x0:x0 + w] & ~crop if ign_full is not None else np.zeros((h, w), bool)
        rows.append((name, rank, Obs(cam, frame, (x0, y0, w, h), crop.copy(), ign, hidden, mname, hits, cut)))
    scene._masks.clear()
    return rows


def score(scene, v, obs, adjust=None, scale=(1.0, 1.0, 1.0)):
    rows = []
    for ob in obs:
        R, T = scene.placement(v, ob.frame['timestamp_us'], adjust)
        r = render_in(scene, v, ob, R, T, scale)
        res = compare(r, ob) if r is not None else None
        if res:
            rows.append(dict(res, camera=ob.cam, index=ob.frame['index'], mask=ob.mask_name, lidar_hits=ob.hits))
    return rows


def summarize(per):
    pairs = [f for fr in per.values() for f in fr]
    med = {n: float(np.median([f['iou'] for f in fr])) for n, fr in per.items() if fr}
    off = [{'object_name': n, 'camera': f['camera'], 'index': f['index'], 'iou': round(f['iou'], 3),
            'bottom_px': round(f['bottom_px'], 1)}
           for n, fr in per.items() for f in fr if f['iou'] < OFF_IOU or abs(f['bottom_px']) > OFF_PX]
    hr = [f['height_ratio'] for f in pairs if 'height_ratio' in f]
    return {'vehicles': len(per), 'measured_vehicles': len(med), 'frames': len(pairs),
            'not_measured': sorted(n for n, fr in per.items() if not fr),
            'median_iou': round(float(np.median([f['iou'] for f in pairs])), 4) if pairs else None,
            'mean_iou': round(float(np.mean([f['iou'] for f in pairs])), 4) if pairs else None,
            'median_vehicle_iou': round(float(np.median(list(med.values()))), 4) if med else None,
            'median_abs_dx_px': round(float(np.median([abs(f['dx_px']) for f in pairs])), 1) if pairs else None,
            'median_abs_bottom_px': round(float(np.median([abs(f['bottom_px']) for f in pairs])), 1) if pairs else None,
            'median_height_ratio': round(float(np.median(hr)), 3) if hr else None, 'off_frames': len(off)}, off


def review_sheet(scene, per, obs, path, n=12):
    """The n worst vehicles, each in its worst photo: green the photo's mask, magenta the render."""
    import cv2
    from PIL import Image
    worst = sorted(((min(f['iou'] for f in fr), name) for name, fr in per.items() if fr))[:n]
    tiles = []
    for _, name in worst:
        v = next(x for x in scene.spec['vehicles'] if x['object_name'] == name)
        f = min(per[name], key=lambda r: r['iou'])
        ob = next(o for o in obs[name] if o.cam == f['camera'] and o.frame['index'] == f['index'])
        x0, y0, w, h = ob.window
        img = np.asarray(Image.open(scene.run / 'data' / ob.frame['filename']).convert('RGB'))[y0:y0 + h, x0:x0 + w].copy()
        R, T = scene.placement(v, ob.frame['timestamp_us'])
        r = render_in(scene, v, ob, R, T)
        for m, col in ((ob.mask, (40, 220, 60)), (r, (255, 40, 200))):
            if m is not None and m.any():
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(img, cs, -1, col, 2)
        cv2.putText(img, f'{name[:22]} {f["camera"][4:]} {f["index"]} IoU {f["iou"]:.2f}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (320, int(320 * h / w)) if w >= h else (int(240 * w / h), 240)))
    if not tiles:
        return 0
    side = 340
    sheet = np.full((side * math.ceil(len(tiles) / 4), side * 4, 3), 30, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, 4)
        th, tw = min(t.shape[0], side), min(t.shape[1], side)
        sheet[r * side:r * side + th, c * side:c * side + tw] = t[:th, :tw]
    Image.fromarray(sheet).save(path, quality=85)
    return len(tiles)


def measure(run, spec_rel, out=None, max_frames=8, vehicles=None, log=None, workers=16):
    run = pathlib.Path(run)
    spec = json.loads((run / spec_rel).read_text())
    scene = Scene(run, spec)
    obs = collect(scene, vehicles, max_frames, workers)
    by_name = {v['object_name']: v for v in spec['vehicles']}
    per = {name: score(scene, by_name[name], o) for name, o in obs.items()}
    summary, off = summarize(per)
    report = {'producer': PRODUCER, 'spec': spec_rel, 'ground': scene.ground.source, 'max_frames': max_frames,
              'summary': summary, 'off': off, 'vehicles': {n: fr for n, fr in per.items()},
              'method': 'each vehicle placed as the build places it, projected through the exact cameras; its own mask '
                        'per photo chosen by its LiDAR returns (unambiguous only); nearer vehicles hide farther ones; '
                        'thin objects\' mask pixels left out'}
    if out:
        write_new_json(run / out, report)
        sheet = (run / out).with_suffix('.jpg')
        report['review_sheet'] = str(sheet.relative_to(run)) if review_sheet(scene, per, obs, sheet) else None
    if log:
        log('alignment', 'measured', spec=spec_rel, out=out, **summary)
    return report


def main():
    ap = argparse.ArgumentParser(description='Every vehicle against the photos in many frames, with masks its own LiDAR confirms')
    ap.add_argument('--run', required=True)
    ap.add_argument('--spec', required=True, help='vehicle spec (derived/agents/vehicle_specs_vNNN.json)')
    ap.add_argument('--out', required=True, help='report (derived/agents/alignment_vNNN.json); never overwritten')
    ap.add_argument('--frames', type=int, default=8, help='photos per vehicle (largest views first, spread over cameras)')
    ap.add_argument('--vehicles', nargs='+', help='only these object names')
    a = ap.parse_args()
    require_project(a.run)
    run = pathlib.Path(a.run).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    rep = measure(run, a.spec, a.out, a.frames, a.vehicles, log)
    s = rep['summary']
    print(f'{s["measured_vehicles"]} of {s["vehicles"]} vehicles measured in {s["frames"]} photos (own masks only): median IoU '
          f'{s["median_iou"]}, bottom edge {s["median_abs_bottom_px"]} px, across {s["median_abs_dx_px"]} px, height ratio '
          f'{s["median_height_ratio"]}; {s["off_frames"]} photos off (IoU < {OFF_IOU} or bottom > {OFF_PX:.0f} px): see '
          f'"off" in {a.out} and {rep.get("review_sheet")}')


if __name__ == '__main__':
    main()
