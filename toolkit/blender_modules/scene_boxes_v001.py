"""What the build made, where (feature lidar_objects).

Runs near the end of every build of a version with the feature (after the vehicles and their motion, before the render
settings). For every top-level object with meshes (its whole subtree, evaluated, at the scene's first frame): its name,
the properties that say what it is (kind, composite_spec, building_id, far_context_id, instance_token, bridge_kind), its
footprint (the convex hull of its vertices in world x, y, at most HULL_POINTS corners), its height range and its base (the
middle of its lowest 0.3 m: a tree's trunk).
astra lidar-objects and the audit read outputs/validation/scene_boxes_<build version>.json to say which LiDAR clusters
the built scene explains.
"""
import json
import os
import pathlib

HULL_POINTS = 48
PROPS = ('kind', 'composite_spec', 'building_id', 'far_context_id', 'instance_token', 'bridge_kind', 'street_kind', 'source_id')


def _hull(xy):
    """Convex hull (counter-clockwise) of 2-D points, monotone chain."""
    import numpy as np
    pts = sorted(set(map(tuple, np.round(xy, 3))))
    if len(pts) <= 2:
        return [list(p) for p in pts]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) > HULL_POINTS:
        step = len(hull) / HULL_POINTS
        hull = [hull[int(i * step)] for i in range(HULL_POINTS)]
    return [list(p) for p in hull]


def apply(project):
    import bpy
    import numpy as np
    from hdd_runtime_environment import log
    p = pathlib.Path(project)
    deps = bpy.context.evaluated_depsgraph_get()
    rows = []
    for top in bpy.context.scene.objects:
        if top.parent is not None:
            continue
        pts = []
        for ob in [top, *top.children_recursive]:
            if ob.type != 'MESH':
                continue
            ev = ob.evaluated_get(deps)
            me = ev.to_mesh()
            try:
                if len(me.vertices):
                    co = np.empty(len(me.vertices) * 3)
                    me.vertices.foreach_get('co', co)
                    M = np.array(ob.matrix_world, float)
                    pts.append(co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
            finally:
                ev.to_mesh_clear()
        if not pts:
            continue
        P = np.concatenate(pts)
        rows.append({'name': top.name, **{k: (top[k] if isinstance(top[k], (str, int, float, bool)) else str(top[k]))
                                           for k in PROPS if k in top},
                     'hull_xy': _hull(P[:, :2]), 'z': [round(float(P[:, 2].min()), 3), round(float(P[:, 2].max()), 3)],
                     'base_xy': [round(float(v), 3) for v in P[P[:, 2] <= P[:, 2].min() + 0.3, :2].mean(0)]})
    version = os.environ.get('ASTRA_BUILD_VERSION', 'build')
    out = p / 'outputs' / 'validation' / f'scene_boxes_{version}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'producer': __file__, 'build_version': version, 'objects': rows}))
    log('validation', 'scene_boxes_written', producer=__file__, out=str(out.relative_to(p)), objects=len(rows))
    return {'objects': len(rows), 'out': str(out.relative_to(p))}
