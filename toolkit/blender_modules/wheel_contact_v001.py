"""Per-wheel contact (feature wheel_contact). Runs inside the audit's
contact pass, after validate_scene_v006, on the opened .blend.

The contact check of validate_scene_v006 measures each vehicle's lowest rendered vertex: one low point under the body
passes it while the wheels float. Here every vehicle is measured at its wheels, at every evaluated
timestamp. Its ground contacts are its rendered vertices within BAND_M of its lowest point in its own frame (tyres;
not a bumper or an overhang above them), wherever they are along it (a construction vehicle may stand on its rear and
middle). They are split into four wheels around their own centre: front or rear along the vehicle's length, left or
right (a vehicle narrower than NARROW_M, a bicycle: front and rear only). The lowest LOWEST of a wheel's vertices by
height are cast down onto the support surfaces; the wheel's gap is the smallest signed gap (positive: above it), its
centre (x, y) the middle of its contact vertices (where support-fit levers it), and its supports every surface its cast
vertices hit (a tyre on a curb edge hits the road and the sidewalk).
Pass: no wheel more than FLOAT_M above the surface and none more than SINK_M into it. TARGET_M is what support-fit aims
for: slightly into the road, since a floating wheel shows more than a sunk one.

Writes outputs/validation/wheel_contact_<version>.json: the summary, the failing pairs (first 400), and per vehicle at
every timestamp its pose (location, rotation_euler) and wheels (corner, lowest point, gap, support surface), which
astra support-fit fits to.
"""
import collections
import json
import math
import pathlib

FLOAT_M, SINK_M, TARGET_M = 0.02, 0.05, -0.015
LOWEST, NARROW_M, BAND_M = 24, 1.0, 0.06
SUPPORT = ('Metric_ground_and_road', 'Sidewalk_left', 'Sidewalk_right', 'Measured_pedestrian_plaza_support',
           'Mainland_LiDAR_ground')
CORNERS = ('front_left', 'front_right', 'rear_left', 'rear_right')


def _support_tree():
    """BVH of the support surfaces' upward-facing triangles (as validate_scene_v006), with each triangle's owner."""
    import bpy
    from mathutils.bvhtree import BVHTree
    deps = bpy.context.evaluated_depsgraph_get()
    vertices, faces, owners = [], [], []
    for name in SUPPORT:
        root = bpy.data.objects.get(name)
        if not root:
            continue
        for obj in [root, *root.children_recursive]:
            if obj.type != 'MESH':
                continue
            ev = obj.evaluated_get(deps)
            mesh = ev.to_mesh()
            mesh.calc_loop_triangles()
            start = len(vertices)
            vertices.extend(ev.matrix_world @ v.co for v in mesh.vertices)
            for tri in mesh.loop_triangles:
                pts = [vertices[start + i] for i in tri.vertices]
                n = (pts[1] - pts[0]).cross(pts[2] - pts[0])
                if n.length < 1e-10 or abs(n.normalized().z) < .1:
                    continue
                faces.append(tuple(start + i for i in tri.vertices))
                owners.append(name)
            ev.to_mesh_clear()
    if not faces:
        raise RuntimeError('No support triangles found')
    return BVHTree.FromPolygons(vertices, faces, all_triangles=True), owners


def corners(local):
    """Wheel index (0-3: front left, front right, rear left, rear right; a narrow vehicle 0 and 2; -1: not a ground
    contact) of each local vertex. The long axis is the vehicle's length; +long is the front, +across the left
    (vehicle-mesh's frame)."""
    import numpy as np
    ext = local[:, :2].max(0) - local[:, :2].min(0)
    L = int(np.argmax(ext))
    W = 1 - L
    contact = local[:, 2] <= local[:, 2].min() + BAND_M
    u = local[:, L] - np.median(local[contact, L])
    w = local[:, W] - np.median(local[contact, W])
    if ext[W] < NARROW_M:
        k = np.where(u > 0, 0, 2)
    else:
        k = np.where(u > 0, np.where(w > 0, 0, 1), np.where(w > 0, 2, 3))
    return np.where(contact, k, -1)


def run(project, version):
    import bpy
    import numpy as np
    from mathutils import Vector
    from hdd_runtime_environment import log
    p = pathlib.Path(project)
    scene = bpy.context.scene
    cams = json.loads((p / 'derived/cameras/camera_specs_v001.json').read_text())
    times = sorted(set(f['timestamp_us'] for c in cams['cameras'].values() for f in c['frames']))
    objects = [o for o in bpy.data.objects if o.type == 'MESH' and 'instance_token' in o]
    tree, owners = _support_tree()
    local, corner = {}, {}
    for obj in objects:
        idx = sorted({int(i) for poly in obj.data.polygons for i in poly.vertices})
        a = np.array([obj.data.vertices[i].co[:] for i in idx], float)
        local[obj.name] = a
        corner[obj.name] = corners(a)
    cache, per, failures = {}, collections.defaultdict(list), []
    floating = sunk = 0
    gaps_all = []

    def measure(obj):
        m = np.array(obj.matrix_world)
        key = (obj.name, m.tobytes())
        if key in cache:
            return cache[key]
        a, c = local[obj.name], corner[obj.name]
        world = a @ m[:3, :3].T + m[:3, 3]
        wheels = []
        for k in sorted(set(c.tolist()) - {-1}):
            sel = np.flatnonzero(c == k)
            centre = [round(float(x), 4) for x in world[sel, :2].mean(0)]
            sel = sel[np.argsort(world[sel, 2])[:LOWEST]]
            best, hit_by = None, set()
            for i in sel:
                pt = world[i]
                hit, _, index, _ = tree.ray_cast(Vector((pt[0], pt[1], pt[2] + 2.)), Vector((0, 0, -1)), 6.)
                if hit is None:
                    continue
                gap = float(pt[2] - hit.z)
                hit_by.add(owners[index])
                if best is None or gap < best['gap_m']:
                    best = {'corner': CORNERS[k], 'point': [round(float(x), 4) for x in pt], 'centre': centre,
                            'gap_m': round(gap, 4), 'support': owners[index]}
            if best:
                wheels.append(dict(best, supports=sorted(hit_by)))
        row = {'location': [round(float(x), 4) for x in obj.matrix_world.translation],
               'rotation_euler': [round(float(x), 6) for x in obj.matrix_world.to_euler('XYZ')], 'wheels': wheels}
        cache[key] = row
        return row

    for ts in times:
        frame = 1 + (ts - cams['t0_us']) * cams['fps'] / 1e6
        scene.frame_set(math.floor(frame), subframe=frame % 1)
        bpy.context.view_layer.update()
        for obj in objects:
            if 'removed_after_us' in obj and ts >= int(obj['removed_after_us']):
                continue  # a continued vehicle removed (continue_motion_v001)
            row = measure(obj)
            per[obj.name].append(dict(row, timestamp_us=int(ts)))
            g = [w['gap_m'] for w in row['wheels']]
            gaps_all += g
            up, down = any(x > FLOAT_M for x in g), any(x < -SINK_M for x in g)
            floating += up
            sunk += down
            if (up or down) and len(failures) < 400:
                failures.append({'object': obj.name, 'timestamp_us': int(ts), 'wheel_gaps_m': {w['corner']: w['gap_m'] for w in row['wheels']}})
    worst = sorted(({'object': n, 'max_wheel_gap_m': max((w['gap_m'] for r in rows for w in r['wheels']), default=None),
                     'min_wheel_gap_m': min((w['gap_m'] for r in rows for w in r['wheels']), default=None),
                     'floating_timestamps': sum(any(w['gap_m'] > FLOAT_M for w in r['wheels']) for r in rows)}
                    for n, rows in per.items()), key=lambda x: -(x['max_wheel_gap_m'] or 0))
    summary = {'pairs': len(objects) * len(times), 'floating_wheel_pairs': floating, 'sunk_wheel_pairs': sunk,
               'max_wheel_gap_m': max(gaps_all) if gaps_all else None, 'min_wheel_gap_m': min(gaps_all) if gaps_all else None,
               'float_limit_m': FLOAT_M, 'sink_limit_m': SINK_M, 'target_m': TARGET_M, 'passed': not floating and not sunk,
               'floating_vehicles': sum(1 for x in worst if x['floating_timestamps'])}
    report = {'producer': __file__, 'version': version, 'summary': summary, 'worst': worst[:20], 'failures': failures,
              'vehicles': {n: rows for n, rows in per.items()}}
    out = p / 'outputs' / 'validation' / f'wheel_contact_{version}.json'
    with out.open('x') as f:
        json.dump(report, f)
    scene.frame_set(1)
    log('validation', 'wheel_contact_complete', producer=__file__, output=str(out), **{k: v for k, v in summary.items()})
    return report
