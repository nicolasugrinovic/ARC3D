"""Runs inside headless Blender, started by toolkit/support_fit.py. Not meant to be run by hand.

    blender --background --factory-startup --python-exit-code 1 BLEND --python toolkit/blender_support_entry.py -- RUN_DIR OUT_JSON NAME...

For each named vehicle (moving, or parked for a tilt fit), at every evaluated timestamp (the camera frame times, as the audit), with the vehicle where
the built scene animates it: cast rays down from its lower vertices (the lowest 0.30 m, as the audit) onto the same support
surfaces the audit uses, then choose the resting pose: pitch and roll within 8 degrees (0.5 degree
steps), the height that lets no lower vertex sink below its surface, and of those the pose whose lowest vertices sit
closest to their surface (then the smallest tilt). Writes {name: [{timestamp_us, location, rotation_euler, tilt_deg, hits}, ...]}.
"""
import json
import math
import pathlib
import sys

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

SUPPORT = ('Metric_ground_and_road', 'Sidewalk_left', 'Sidewalk_right', 'Measured_pedestrian_plaza_support', 'Mainland_LiDAR_ground')
MAX_TILT = math.radians(8.0)
GRID = np.radians(np.arange(-8.0, 8.01, 0.5))  # pitch and roll candidates (8 degree bound)

args = sys.argv[sys.argv.index('--') + 1:]
run, out, names = pathlib.Path(args[0]), pathlib.Path(args[1]), args[2:]
scene = bpy.context.scene
cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())
times = sorted({f['timestamp_us'] for c in cams['cameras'].values() for f in c['frames']})

verts, faces = [], []
deps = bpy.context.evaluated_depsgraph_get()
for name in SUPPORT:  # validate_scene_v006's support set, triangles facing up only
    root = bpy.data.objects.get(name)
    if not root:
        continue
    for obj in [root, *root.children_recursive]:
        if obj.type != 'MESH':
            continue
        ev = obj.evaluated_get(deps)
        mesh = ev.to_mesh()
        mesh.calc_loop_triangles()
        start = len(verts)
        verts.extend(ev.matrix_world @ v.co for v in mesh.vertices)
        for tri in mesh.loop_triangles:
            p = [verts[start + i] for i in tri.vertices]
            n = (p[1] - p[0]).cross(p[2] - p[0])
            if n.length < 1e-10 or abs(n.normalized().z) < .1:
                continue
            faces.append(tuple(start + i for i in tri.vertices))
        ev.to_mesh_clear()
tree = BVHTree.FromPolygons(verts, faces, all_triangles=True)


def support_z(points):
    zs = []
    for q in points:
        hit = tree.ray_cast(Vector((q[0], q[1], q[2] + 2.0)), Vector((0, 0, -1)), 6.0)[0]
        zs.append(np.nan if hit is None else hit.z)
    return np.array(zs)


result = {}
for name in names:
    obj = bpy.data.objects[name]
    idx = sorted({int(i) for poly in obj.data.polygons for i in poly.vertices})
    local = np.array([obj.data.vertices[i].co[:] for i in idx], float)
    local = local[local[:, 2] <= local[:, 2].min() + .30]
    rows = []
    for ts in times:
        frame = 1 + (ts - cams['t0_us']) * cams['fps'] / 1e6
        scene.frame_set(math.floor(frame), subframe=frame % 1)
        bpy.context.view_layer.update()
        m = np.array(obj.matrix_world)
        loc = m[:3, 3].copy()
        yaw = math.atan2(m[1, 0], m[0, 0])
        rz = np.array(Matrix.Rotation(yaw, 3, 'Z'))
        flat = local @ rz.T + loc  # the vehicle level, at its current place and heading
        sz = support_z(flat)
        ok = ~np.isnan(sz)
        pitch = roll = 0.0
        if ok.sum() >= 6:
            # resting pose: for each pitch/roll within the bound, the height that lets no lower vertex sink below its surface
            # (heights under the level vehicle; tilting moves vertices only centimetres sideways); keep the pose whose
            # lowest vertices (within 2 mm of the lowest) sit closest to their surface, then the smallest tilt
            pts, sup = local[ok], sz[ok]
            best = None
            for p_ in GRID:
                for r_ in GRID:
                    rr = np.array(Matrix.Rotation(yaw, 3, 'Z') @ Matrix.Rotation(p_, 3, 'Y') @ Matrix.Rotation(r_, 3, 'X'))
                    z = (pts @ rr.T)[:, 2] + loc[2]
                    z = z + np.max(sup - z)
                    lowest = z <= z.min() + .002
                    score = (round(float(np.max(np.abs(z[lowest] - sup[lowest]))), 3), abs(p_) + abs(r_))
                    if best is None or score < best[0]:
                        best = (score, p_, r_)
            pitch, roll = float(best[1]), float(best[2])
        r = np.array(Matrix.Rotation(yaw, 3, 'Z') @ Matrix.Rotation(pitch, 3, 'Y') @ Matrix.Rotation(roll, 3, 'X'))
        tilted = local @ r.T + loc
        sz2 = support_z(tilted)
        ok2 = ~np.isnan(sz2)
        dz = float(np.max(sz2[ok2] - tilted[ok2, 2])) if ok2.any() else 0.0  # lift (or lower) until the deepest vertex touches
        rows.append({'timestamp_us': int(ts), 'location': [float(loc[0]), float(loc[1]), float(loc[2] + dz)],
                     'rotation_euler': [roll, pitch, yaw], 'tilt_deg': [math.degrees(roll), math.degrees(pitch)], 'lift_m': dz,
                     'hits': int(ok2.sum()), 'lower_vertices': len(local)})
    result[name] = rows
out.write_text(json.dumps(result))
