"""The buildings' bases measured along every wall (feature building_base_report; a report only).

Runs inside headless Blender in the audit's contact pass (toolkit/blender_audit_entry.py) on the opened .blend, read only.

For every building (the inventory's and the composites of the category buildings, as building_walls_v001 finds them, with
the same footprints and the same ground), every STEP_M along every footprint edge, CORNER_M clear of its corners: the ground OUT_M outside the wall (a ray
straight down), then rays level with the ground, from there towards the wall, every RES_M upwards from RES_M above the
ground; the lowest that meets the building within REACH_M gives the wall's bottom there (where none does, as at a recessed
entrance, again within RECESS_M: such samples are counted as recessed). The gap is that height less RES_M
(0 when the first ray meets it; at most MAX_UP_M is looked at). It is the gap a camera sees between the ground and the wall,
whatever the building is made of (its facade, its doors, the walls continued down by ground_walls).

Writes outputs/validation/building_bases_<version>.json: one row per building (id, footprint, base, samples, samples off
the ground by more than OFF_M, the largest gap, where it is, the largest drop of the ground along its walls) and a summary
(buildings measured, floating ones, the largest gap). Reported, never a pass or a fail, nothing for the agent to answer.
"""
import json
import pathlib

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import building_walls_v001 as walls

STEP_M, OUT_M, RES_M, MAX_UP_M, REACH_M, OFF_M = 1.0, 0.3, 0.05, 3.0, 0.9, 0.10
CORNER_M = 0.25  # samples stay this far from the corners: a level ray along a corner line slips past the wall's edge
RECESS_M = 3.0  # where nothing is within REACH_M (a recessed entrance), the rays look this far in: a recess, not a gap


def _building_tree(objs, deps):
    vertices, faces = [], []
    for o in objs:
        if o.type != 'MESH':
            continue
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        start = len(vertices)
        vertices.extend(ev.matrix_world @ v.co for v in me.vertices)
        faces.extend(tuple(start + i for i in t.vertices) for t in me.loop_triangles)
        ev.to_mesh_clear()
    return BVHTree.FromPolygons(vertices, faces, all_triangles=True) if faces else None


def measure(tree, btree, poly, base_z):
    """[(gap m or None when nothing within MAX_UP_M, ground z, x, y, recessed)] along the walls."""
    out = []
    for a, b in walls._edges(poly):
        length = (b - a).length
        if length < 1e-6:
            continue
        e, n = (b - a) / length, walls._outward(a, b)
        inner = length - 2 * CORNER_M
        if inner <= 0:
            continue
        steps = max(1, int(inner / STEP_M))
        for k in range(steps + 1):
            q = a + e * (CORNER_M + inner * k / steps) + n * OUT_M
            hit = tree.ray_cast(Vector((q.x, q.y, base_z + walls.RAY_UP_M)), Vector((0, 0, -1)), walls.RAY_LENGTH_M)
            if hit[0] is None:
                continue
            g = hit[0].z
            gap, recessed = None, False
            for reach in (REACH_M, RECESS_M):
                for j in range(1, int(MAX_UP_M / RES_M) + 1):
                    h = btree.ray_cast(Vector((q.x, q.y, g + j * RES_M)), Vector((-n.x, -n.y, 0)), reach)
                    if h[0] is not None:
                        gap = (j - 1) * RES_M
                        break
                if gap is not None:
                    recessed = reach == RECESS_M
                    break
            out.append((gap, g, q.x, q.y, recessed))
    return out


def run(run_dir, version, inventory_path=None, composites_path=None):
    run_dir = pathlib.Path(run_dir)
    deps = bpy.context.evaluated_depsgraph_get()
    tree, ground_names = walls.ground_tree(deps)
    by_id = {}
    for o in bpy.data.objects:
        if o.get('building_id') is not None and o.type == 'MESH':
            by_id.setdefault(o['building_id'], []).append(o)
    specs = {}
    if inventory_path and (run_dir / inventory_path).is_file():
        inv = json.loads((run_dir / inventory_path).read_text())
        for r in inv.get('objects', []):
            if r.get('path') and (run_dir / r['path']).is_file():
                s = json.loads((run_dir / r['path']).read_text())
                specs[s['id']] = s
    ids = list(specs) + [c for c in walls._composite_ids(run_dir, composites_path) if c not in specs] if composites_path else list(specs)
    ids += [i for i in by_id if i not in ids]  # buildings in the scene the files do not name (a build from other files)
    rows = []
    for ident in ids:
        objs = by_id.get(ident, [])
        s = specs.get(ident)
        if s is not None and s.get('kind') != 'lathed_landmark' and s.get('front_start_xy') is not None:
            poly, base_z, how = walls.spec_footprint(s), float(s['base_z']), 'spec'
        else:
            poly, base_z = walls.hull_footprint(objs, deps)
            how = 'hull'
        row = {'id': ident, 'footprint': how}
        btree = _building_tree(objs, deps) if objs else None
        if tree is None or btree is None or len(poly) < 3 or base_z is None:
            rows.append(dict(row, state='not measured', why='no ground' if tree is None else 'no building geometry or footprint'))
            continue
        m = measure(tree, btree, poly, base_z)
        if not m:
            rows.append(dict(row, state='no ground', base_z=round(base_z, 3)))
            continue
        gaps = [x for x in m if x[0] is not None]
        worst = max(gaps, key=lambda x: x[0]) if gaps else None
        off = [x for x in gaps if x[0] > OFF_M]
        far = [x for x in m if x[0] is None]  # nothing of the building within MAX_UP_M above the ground there
        state = 'floating' if off or far else 'on the ground'
        rows.append(dict(row, state=state, base_z=round(base_z, 3), samples=len(m), samples_off=len(off) + len(far),
                         max_gap_m=None if far else (round(worst[0], 3) if worst else None),
                         gap_over_max_up=len(far), recessed_samples=sum(1 for x in m if x[4]), worst_xy=[round(worst[2], 2), round(worst[3], 2)] if worst else None,
                         ground_drop_m=round(base_z - min(x[1] for x in m), 3),
                         walls_band=any(o.name == ident + '_ground_walls' for o in objs)))
    measured = [r for r in rows if r['state'] in ('floating', 'on the ground')]
    floating = [r for r in measured if r['state'] == 'floating']
    gaps = [r['max_gap_m'] if r['max_gap_m'] is not None else MAX_UP_M for r in measured]
    summary = {'buildings': len(rows), 'measured': len(measured), 'floating': len(floating),
               'max_gap_m': round(max(gaps), 3) if gaps else None,
               'floating_buildings': [r['id'] for r in floating], 'off_m': OFF_M, 'resolution_m': RES_M}
    out = run_dir / 'outputs' / 'validation' / f'building_bases_{version}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as f:
        json.dump({'producer': __file__, 'version': version, 'ground': ground_names, 'summary': summary, 'rows': rows}, f, indent=1)
    return {'summary': summary, 'rows': rows}
