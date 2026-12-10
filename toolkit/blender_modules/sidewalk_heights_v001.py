"""Built ground heights for the sidewalk check (feature sidewalk_outlines).
Runs inside the audit's contact pass on the opened .blend when the audit names a sidewalk outlines file
(toolkit/sidewalks.py, ASTRA_SIDEWALK_OUTLINES).

At the centre of every bin the photos label raised or road (the outlines' .npz grid), a ray straight down from START_M
above ingest's ground (the measured surface, else the plane) meets the first horizontal surface (|normal z| over
FLAT_NZ, either winding) of the scene's rendered meshes, vehicles left out (objects with an instance_token, and their children): its height, whatever the object
is called (an agent may build its sidewalks and medians from any part). toolkit.sidewalks.check compares them with the
photos. Writes outputs/validation/sidewalk_heights_<version>.npz: z per bin, NaN where not sampled or nothing was hit.
"""
import json
import pathlib

START_M, FLAT_NZ = 1.2, 0.7


def _vehicle(obj):
    while obj is not None:
        if 'instance_token' in obj:
            return True
        obj = obj.parent
    return False


def run(project, version, outlines_rel):
    import bpy
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from hdd_runtime_environment import ground_model, log
    p = pathlib.Path(project)
    out = p / 'outputs' / 'validation' / f'sidewalk_heights_{version}.npz'
    if out.exists():
        raise FileExistsError(f'{out} exists; audits never overwrite')
    w = json.loads((p / 'derived/geometry/world_v001.json').read_text())
    axis, lateral = np.array(w['street_axis_xy'], float), np.array(w['street_lateral_xy'], float)
    ground = ground_model(p, w)  # the measured surface (feature measured_ground), else the plane
    grid = np.load((p / outlines_rel).with_suffix('.npz'))
    labs, s0, t0 = grid['labels'], int(grid['s0']), int(grid['t0'])
    I, J = np.nonzero(labs > 0)
    s, t = (s0 + I + .5) * float(grid['station_m']), (t0 + J + .5) * float(grid['bin_m'])
    xy = s[:, None] * axis + t[:, None] * lateral
    lo, hi = xy.min(0) - 1, xy.max(0) + 1
    start = ground.z(xy[:, 0], xy[:, 1]) + START_M
    deps = bpy.context.evaluated_depsgraph_get()
    verts, faces, objects = [], [], 0
    for obj in bpy.data.objects:
        if obj.type != 'MESH' or obj.hide_render or not obj.visible_get() or _vehicle(obj):
            continue
        box = np.array([(obj.matrix_world @ Vector(v))[:] for v in obj.bound_box])
        if (box[:, :2].max(0) < lo).any() or (box[:, :2].min(0) > hi).any() or box[:, 2].min() > start.max():
            continue
        ev = obj.evaluated_get(deps)
        mesh = ev.to_mesh()
        mesh.calc_loop_triangles()
        co = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get('co', co)
        tri = np.empty(len(mesh.loop_triangles) * 3, np.int64)
        mesh.loop_triangles.foreach_get('vertices', tri)
        ev.to_mesh_clear()
        m = np.array(obj.matrix_world)
        co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        tri = tri.reshape(-1, 3)
        p0, p1, p2 = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
        nrm = np.cross(p1 - p0, p2 - p0)
        ln = np.linalg.norm(nrm, axis=1)
        keep = (ln > 1e-10) & (np.abs(nrm[:, 2]) > FLAT_NZ * ln) & (np.minimum(np.minimum(p0[:, 2], p1[:, 2]), p2[:, 2]) < start.max())
        if not keep.any():
            continue
        used, inv = np.unique(tri[keep], return_inverse=True)
        faces.extend(map(tuple, (inv.reshape(-1, 3) + len(verts)).tolist()))
        verts.extend(map(tuple, co[used].tolist()))
        objects += 1
    z = np.full(labs.shape, np.nan)
    if faces:
        tree = BVHTree.FromPolygons(verts, faces, all_triangles=True)
        down = Vector((0, 0, -1))
        for i, j, (x, y), z0 in zip(I, J, xy, start):
            hit = tree.ray_cast(Vector((x, y, z0)), down, START_M + 3)[0]
            if hit is not None:
                z[i, j] = hit.z
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, z=z)
    summary = {'bins': int(len(I)), 'hit': int((~np.isnan(z)).sum()), 'objects': objects, 'triangles': len(faces)}
    log('validation', 'sidewalk_heights_complete', producer=__file__, output=str(out), outlines=outlines_rel, **summary)
    return {'summary': summary}
