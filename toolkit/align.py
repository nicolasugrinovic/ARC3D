"""align: small per-vehicle corrections fitted to the photos, bounded by the LiDAR (feature `astra_align`).

    astra align --run RUN_DIR --spec derived/agents/vehicle_specs_vNNN.json --out derived/agents/vehicle_specs_vMMM.json
                [--frames 8] [--vehicles NAME ...] [--exclude NAME ...] [--max-shift 0.6] [--max-yaw 8] [--max-scale 0.1]

For every vehicle with photos where its own mask is confirmed (toolkit.vehicle_alignment: masks chosen by its LiDAR
returns, nearer vehicles hiding farther ones), a shift along and across it, a turn and a footprint scale (length and
width; the height stays: the ground and the mesh set it) are searched (coordinate descent, steps halving) to raise its
mean IoU over all those photos. A candidate is refused when it would leave more of the vehicle's own LiDAR returns
(every annotated keyframe, above the ground) outside its footprint than before (plus LIDAR_SLACK): no correction moves a
vehicle off its returns. A correction is kept only if it raises the mean IoU by MIN_GAIN or more.
The out spec is the input with each kept correction applied to its poses (`static_orientation_euler` and
`dynamic_support_poses` too), a scaled copy of its mesh where the footprint changed (metric_meshes_<out version>/), and
`alignment` (shift, turn, scale, IoU before and after, photos, LiDAR outside before and after). Flags: a correction at a
bound (look before accepting it). Writes the report <out>_align.json and a review sheet <out>_align.jpg (green: the
photo's mask, magenta: before, cyan: after); never overwrites. Accept by building with the out spec; refuse one with
--exclude NAME, or limit with the bounds.
"""
import argparse
import copy
import json
import math
import pathlib
import re

import numpy as np

from toolkit import vehicle_alignment as va
from toolkit.runtime import RunLog, require_project, write_new_json

PRODUCER = 'toolkit.align'
FEATURE = 'astra_align'
MIN_GAIN, LIDAR_SLACK, LIDAR_MARGIN_M = 0.01, 0.02, 0.10
_JOB = None  # (scene, obs, bounds) for the worker processes (fork)


def lidar_points(scene, v):
    """[(scan time, points in the world)] of the vehicle's own returns in every keyframe it is annotated in."""
    out = []
    for st in scene.lidar:
        a = scene.ann.get((st, v['instance_token']))
        if a is None:
            continue
        c, Rb, (w, l, h), _ = a
        pts, t = scene.scan(st)
        loc = (pts - c) @ Rb
        keep = (np.abs(loc[:, 0]) < l / 2 + 0.3) & (np.abs(loc[:, 1]) < w / 2 + 0.3) & (loc[:, 2] > -h / 2 + 0.15) & \
            (loc[:, 2] < h / 2 + 0.2)
        if keep.any():
            out.append((t, pts[keep]))
    return out


def outside(scene, v, lidar, adjust, s):
    """Share of the vehicle's own returns outside its footprint (with LIDAR_MARGIN_M) at this correction."""
    l, w, _ = v['dimensions_lwh_m']
    n = bad = 0
    for t, p in lidar:
        R, T = scene.placement(v, t, adjust)
        loc = (p - T) @ R
        bad += int(((np.abs(loc[:, 0]) > l * s / 2 + LIDAR_MARGIN_M) | (np.abs(loc[:, 1]) > w * s / 2 + LIDAR_MARGIN_M)).sum())
        n += len(p)
    return bad / n if n else 0.0


def mean_iou(scene, v, obs, p):
    rows = va.score(scene, v, obs, adjust=tuple(p[:3]), scale=(p[3], p[3], 1.0))
    return float(np.mean([r['iou'] for r in rows])) if rows else 0.0, rows


def fit_one(name):
    scene, obs_all, b = _JOB
    v = next(x for x in scene.spec['vehicles'] if x['object_name'] == name)
    obs = obs_all[name]
    lidar = lidar_points(scene, v)
    p = np.array([0.0, 0.0, 0.0, 1.0])
    base, rows0 = mean_iou(scene, v, obs, p)
    out0 = outside(scene, v, lidar, (0, 0, 0), 1.0)
    limit = max(out0 + LIDAR_SLACK, out0)
    lo = np.array([-b['shift'], -b['shift'], -math.radians(b['yaw']), 1 - b['scale']])
    hi = -lo
    hi[3] = 1 + b['scale']
    step = np.array([0.2, 0.2, math.radians(2.0), 0.03])
    tiny = np.array([0.02, 0.02, math.radians(0.25), 0.005])
    best, evals = base, 1
    while (step >= tiny).any() and evals < 400:
        moved = False
        for k in range(4):
            if step[k] < tiny[k]:
                continue
            for sgn in (1, -1):
                q = p.copy()
                q[k] = np.clip(q[k] + sgn * step[k], lo[k], hi[k])
                if np.allclose(q, p):
                    continue
                val, _ = mean_iou(scene, v, obs, q)
                evals += 1
                if val > best + 1e-4 and outside(scene, v, lidar, tuple(q[:3]), q[3]) <= limit:
                    p, best, moved = q, val, True
                    break
        if not moved:
            step = step / 2
    after, rows1 = mean_iou(scene, v, obs, p)
    keep = after - base >= MIN_GAIN
    at_bound = [k for k, x, l_, h_ in zip(('shift_along', 'shift_across', 'turn', 'scale'), p, lo, hi) if
                abs(x - l_) < 1e-9 or abs(x - h_) < 1e-9]
    return {'object_name': name, 'kept': bool(keep), 'dx_m': round(float(p[0]), 3), 'dy_m': round(float(p[1]), 3),
            'dyaw_deg': round(math.degrees(p[2]), 2), 'scale': round(float(p[3]), 3), 'iou_before': round(base, 4),
            'iou_after': round(after, 4), 'photos': len(obs), 'lidar_outside_before': round(out0, 4),
            'lidar_outside_after': round(outside(scene, v, lidar, tuple(p[:3]), p[3]), 4), 'lidar_returns': int(sum(len(x[1]) for x in lidar)),
            'at_bound': at_bound, 'evaluations': evals, 'rows_before': rows0, 'rows_after': rows1}


def apply(v, r, run, mesh_dir):
    """The vehicle with the correction applied to its poses (and a scaled mesh when the footprint changed)."""
    dx, dy, dyaw, s = r['dx_m'], r['dy_m'], math.radians(r['dyaw_deg']), r['scale']

    def moved(loc, yaw):
        c, sn = math.cos(yaw), math.sin(yaw)
        return [loc[0] + c * dx - sn * dy, loc[1] + sn * dx + c * dy] + list(loc[2:])
    v = copy.deepcopy(v)
    for p in v['poses']:
        p['location'] = moved(p['location'], p['yaw'])
        p['yaw'] = p['yaw'] + dyaw
    if v.get('static_orientation_euler'):
        e = v['static_orientation_euler']
        v['static_orientation_euler'] = [e[0], e[1], e[2] + dyaw]
    for p in v.get('dynamic_support_poses') or []:
        p['location'] = moved(p['location'], p['rotation_euler'][2])
        p['rotation_euler'] = [p['rotation_euler'][0], p['rotation_euler'][1], p['rotation_euler'][2] + dyaw]
    if abs(s - 1) > 1e-6:
        l, w, h = v['dimensions_lwh_m']
        v['dimensions_lwh_m'] = [l * s, w * s, h]
        if v.get('metric_mesh_path'):
            m = dict(np.load(run / v['metric_mesh_path']))
            m['vertices'] = (m['vertices'] * np.array([s, s, 1.0], np.float32)).astype(np.float32)
            mesh_dir.mkdir(parents=True, exist_ok=True)
            dst = mesh_dir / pathlib.Path(v['metric_mesh_path']).name
            if dst.exists():
                raise FileExistsError(dst)
            np.savez_compressed(dst, **m)
            v['metric_mesh_path'] = str(dst.relative_to(run))
    v['alignment'] = {k: r[k] for k in ('dx_m', 'dy_m', 'dyaw_deg', 'scale', 'iou_before', 'iou_after', 'photos',
                                        'lidar_outside_before', 'lidar_outside_after', 'at_bound')}
    v['alignment']['evidence'] = 'astra align: shift along/across, turn and footprint scale fitted to the vehicle\'s own masks ' \
                                 'in its photos, bounded by its LiDAR returns'
    return v


def review_sheet(scene, results, obs, before, after, path, n=12):
    import cv2
    from PIL import Image
    kept = sorted((r for r in results if r['kept']), key=lambda r: r['iou_before'] - r['iou_after'])[:n]
    tiles = []
    for r in kept:
        name = r['object_name']
        ob = max(obs[name], key=lambda o: o.mask.sum())
        x0, y0, w, h = ob.window
        img = np.asarray(Image.open(scene.run / 'data' / ob.frame['filename']).convert('RGB'))[y0:y0 + h, x0:x0 + w].copy()
        for spec_v, col in ((before[name], (255, 40, 200)), (after[name], (40, 230, 255))):
            R, T = scene.placement(spec_v, ob.frame['timestamp_us'])
            m = va.render_in(scene, spec_v, ob, R, T)
            if m is not None and m.any():
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(img, cs, -1, col, 2)
        cs, _ = cv2.findContours(ob.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (40, 220, 60), 2)
        cv2.putText(img, f'{name[:20]} {r["iou_before"]:.2f}->{r["iou_after"]:.2f}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (320, max(1, int(320 * h / w)))) if w >= h else cv2.resize(img, (max(1, int(240 * w / h)), 240)))
    if not tiles:
        return 0
    side = 340
    sheet = np.full((side * math.ceil(len(tiles) / 4), side * 4, 3), 30, np.uint8)
    for k, t in enumerate(tiles):
        rr, cc = divmod(k, 4)
        th, tw = min(t.shape[0], side), min(t.shape[1], side)
        sheet[rr * side:rr * side + th, cc * side:cc * side + tw] = t[:th, :tw]
    Image.fromarray(sheet).save(path, quality=85)
    return len(tiles)


def align(run_dir, spec_rel, out, max_frames=8, vehicles=None, exclude=(), shift=0.6, yaw=8.0, scale=0.1, workers=16,
          log=None):
    run = pathlib.Path(run_dir).resolve()
    if (run / out).exists():
        raise FileExistsError(f'{out} exists; never overwrite: choose a new version')
    spec = json.loads((run / spec_rel).read_text())
    scene = va.Scene(run, spec)
    obs = va.collect(scene, vehicles, max_frames, workers)
    names = [n for n, o in obs.items() if o and n not in set(exclude)]
    global _JOB
    _JOB = (scene, obs, {'shift': shift, 'yaw': yaw, 'scale': scale})
    if workers > 1 and len(names) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(workers, len(names))) as pool:
            results = pool.map(fit_one, names, chunksize=1)
    else:
        results = [fit_one(n) for n in names]
    m = re.search(r'_(v\d+)\.json$', out)
    mesh_dir = run / 'derived' / 'agents' / f'metric_meshes_{m.group(1) if m else "aligned"}'
    by_r = {r['object_name']: r for r in results}
    new = copy.deepcopy(spec)
    before, after = {}, {}
    for i, v in enumerate(spec['vehicles']):
        r = by_r.get(v['object_name'])
        if r and r['kept']:
            new['vehicles'][i] = apply(v, r, run, mesh_dir)
            before[v['object_name']], after[v['object_name']] = v, new['vehicles'][i]
    new['producer_align'] = {'producer': PRODUCER, 'from': spec_rel, 'kept': sum(r['kept'] for r in results),
                             'fitted': len(results), 'bounds': {'shift_m': shift, 'turn_deg': yaw, 'scale': scale}}
    write_new_json(run / out, new)
    kept = [r for r in results if r['kept']]
    summary = {'vehicles_with_photos': len(names), 'kept': len(kept), 'flagged_at_bound': sorted(r['object_name'] for r in kept if r['at_bound']),
               'mean_iou_before': round(float(np.mean([r['iou_before'] for r in results])), 4) if results else None,
               'mean_iou_after': round(float(np.mean([r['iou_after'] if r['kept'] else r['iou_before'] for r in results])), 4) if results else None,
               'not_fitted': sorted(n for n, o in obs.items() if not o),
               'lidar_outside_worse': sorted(r['object_name'] for r in kept if r['lidar_outside_after'] > r['lidar_outside_before'] + 1e-9)}
    rep_path = run / out.replace('.json', '_align.json')
    write_new_json(rep_path, {'producer': PRODUCER, 'spec': spec_rel, 'out': out, 'summary': summary,
                              'vehicles': [{k: r[k] for k in r if not k.startswith('rows_')} for r in results]})
    sheet = rep_path.with_suffix('.jpg')
    tiles = review_sheet(scene, results, obs, before, after, sheet)
    summary['review_sheet'] = str(sheet.relative_to(run)) if tiles else None
    if log:
        log('align', 'complete', spec=spec_rel, out=out, **{k: v for k, v in summary.items() if k != 'not_fitted'})
    return summary


def main():
    ap = argparse.ArgumentParser(description='Per-vehicle corrections fitted to the photos, bounded by the LiDAR')
    ap.add_argument('--run', required=True)
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True, help='new vehicle spec version; never overwritten')
    ap.add_argument('--frames', type=int, default=8)
    ap.add_argument('--vehicles', nargs='+', help='only these object names')
    ap.add_argument('--exclude', nargs='+', default=[], help='leave these unchanged (corrections you refuse)')
    ap.add_argument('--max-shift', type=float, default=0.6, help='metres, along and across')
    ap.add_argument('--max-yaw', type=float, default=8.0, help='degrees')
    ap.add_argument('--max-scale', type=float, default=0.1, help='footprint scale range, e.g. 0.1: 0.9-1.1')
    a = ap.parse_args()
    require_project(a.run)
    run = pathlib.Path(a.run).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    s = align(run, a.spec, a.out, a.frames, a.vehicles, a.exclude, a.max_shift, a.max_yaw, a.max_scale, log=log)
    print(f'{s["kept"]} of {s["vehicles_with_photos"]} vehicles corrected; mean IoU {s["mean_iou_before"]} -> {s["mean_iou_after"]}; '
          f'at a bound (look first): {s["flagged_at_bound"] or "none"}; review sheet {s["review_sheet"]}; wrote {a.out}')


if __name__ == '__main__':
    main()
