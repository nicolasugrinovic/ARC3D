"""Moving vehicles a camera shows outside their annotated time (feature held_vehicle_report).

Runs inside headless Blender in the audit's contact pass (toolkit/blender_audit_entry.py) on the opened .blend, read only.

For every moving vehicle of the vehicle spec (`static` false) and every camera frame before its first pose or after its
last: its position as rendered (the centre of its bounding box at that frame) and the camera's view (camera_specs: K,
world_from_cv). In view: a corner of its bounding box projects inside the image (in front of the camera) and its centre
lies at a depth of at most VIEW_M (a car 4 m ahead fills the image; its centre may fall outside it). Each such frame is a row,
`held` when the vehicle moved less than HELD_M (in x, y) over the STEP_S before it (after its track; before its track,
the STEP_S after it): held at its track's end, or where a continued vehicle stopped at the ground's edge; else
`moving`; with its speed at that end of its track from its poses (toolkit.motion). Held while moving (that end's speed
MOVING_MPS or more) is wrong; held after it stopped is right.

Writes outputs/validation/held_vehicles_<version>.json: the rows and a summary (moving vehicles, frames in view, the
vehicles held while moving, their frames and nearest depth). Reported, never a pass or a fail, nothing for the agent to
answer.
"""
import json
import math
import pathlib

VIEW_M, HELD_M, MOVING_MPS, STEP_S = 40.0, 0.10, 0.5, 0.5


def _box(obj):
    """Its bounding box's 8 corners and centre, world frame, as rendered at the current frame: a (9, 3) array."""
    import numpy as np
    from mathutils import Vector
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return np.array([list(c) for c in corners] + [list(sum(corners, Vector()) / 8.0)])


def run(run_dir, version, spec_path):
    import bpy
    import numpy as np
    run_dir = pathlib.Path(run_dir)
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from toolkit import motion

    spec = json.loads((run_dir / spec_path).read_text())
    cams = json.loads((run_dir / 'derived/cameras/camera_specs_v001.json').read_text())
    t0, fps = cams['t0_us'], cams['fps']
    scene = bpy.context.scene
    views = []  # (camera, index, timestamp, frame, inverse pose, K, width, height)
    for name, c in cams['cameras'].items():
        for f in c['frames']:
            views.append((name, f['index'], f['timestamp_us'], 1 + (f['timestamp_us'] - t0) * fps / 1e6,
                          np.linalg.inv(np.array(f['world_from_cv'], float)), np.array(f['K'], float), c['width'], c['height']))
    moving = []
    for v in spec['vehicles']:
        obj = bpy.data.objects.get(v['object_name'])
        if v.get('static') or obj is None:
            continue
        poses = v['poses']
        ends = {'before': (poses[0], motion.start_velocity(poses)), 'after': (poses[-1], motion.end_velocity(poses))}
        moving.append((v['object_name'], obj, poses[0]['timestamp_us'], poses[-1]['timestamp_us'], ends))
    seen = {}  # (object, frame) -> its centre as rendered

    def centre_at(obj, f):
        if (obj.name, f) not in seen:
            scene.frame_set(math.floor(f), subframe=f % 1)
            seen[obj.name, f] = _box(obj)
        return seen[obj.name, f]

    rows = []
    for cam, idx, ts, f, inv, K, w, h in sorted(views, key=lambda x: x[3]):
        outside = [(m, 'before' if ts < m[2] else 'after') for m in moving if ts < m[2] or ts > m[3]]
        if not outside:
            continue
        candidates = []
        for (name, obj, ta, tb, ends), side in outside:
            if 'removed_after_us' in obj and ts >= int(obj['removed_after_us']):
                continue  # removed after its continued motion (continue_motion_v001): not shown
            box = centre_at(obj, f)
            q = (inv @ np.c_[box, np.ones(9)].T).T  # camera frame: x right, y down, z ahead
            if not (0.0 < q[8, 2] <= VIEW_M):
                continue
            front = q[q[:, 2] > 0.1]
            u = (K @ front[:, :3].T).T
            u = u[:, :2] / u[:, 2:3]
            if not ((u[:, 0] >= 0) & (u[:, 0] < w) & (u[:, 1] >= 0) & (u[:, 1] < h)).any():
                continue
            c = box[8]
            uc = K @ q[8, :3]
            candidates.append((name, obj, ends, side, c, q[8], uc[:2] / uc[2]))
        for name, obj, ends, side, c, q, u in candidates:
            other = centre_at(obj, f + (-1 if side == 'after' else 1) * STEP_S * fps)[8]
            vel = ends[side][1]
            speed = float(np.hypot(*vel)) if vel is not None else 0.0
            held = float(np.hypot(*(c[:2] - other[:2]))) < HELD_M
            rows.append({'object': name, 'side': side, 'camera': cam, 'index': idx, 'timestamp_us': int(ts),
                         'time_s': round((ts - t0) / 1e6, 3), 'depth_m': round(float(q[2]), 2), 'pixel': [round(float(u[0])), round(float(u[1]))],
                         'state': 'held' if held else 'moving', 'speed_at_end_mps': round(speed, 2),
                         'held_while_moving': held and speed >= MOVING_MPS})
    bad = [r for r in rows if r['held_while_moving']]
    summary = {'moving_vehicles': len(moving), 'frames_in_view': len(rows),
               'vehicles_in_view': len({r['object'] for r in rows}),
               'held_while_moving': len({r['object'] for r in bad}), 'held_while_moving_frames': len(bad),
               'held_while_moving_nearest_m': min((r['depth_m'] for r in bad), default=None),
               'held_while_moving_vehicles': sorted({r['object'] for r in bad}),
               'held_while_moving_by_side': {s: {'vehicles': len({r['object'] for r in bad if r['side'] == s}),
                                                 'frames': sum(1 for r in bad if r['side'] == s)} for s in ('before', 'after')},
               'held_while_stopped_frames': sum(1 for r in rows if r['state'] == 'held' and not r['held_while_moving']),
               'moving_frames': sum(1 for r in rows if r['state'] == 'moving'),
               'view_m': VIEW_M, 'held_m': HELD_M, 'moving_mps': MOVING_MPS}
    scene.frame_set(1)
    out = run_dir / 'outputs' / 'validation' / f'held_vehicles_{version}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as fh:
        json.dump({'producer': __file__, 'version': version, 'spec': spec_path, 'summary': summary, 'rows': rows}, fh, indent=1)
    return {'summary': summary, 'rows': rows}
