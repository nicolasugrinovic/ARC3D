"""The walls down to the ground (feature ground_walls).

A building has one flat base (`base_z`, set at its front corner); where the ground falls away along its walls, part of
it floats. This module leaves every building where it was measured (base, floors, windows, doors, roof) and adds, under
each building, its walls continued down to the lowest ground just outside them, EMBED_M into it: a band of each wall's
own bottom material from the base down. Where the ground is higher than that, the band is inside the ground and does not
show.

Runs in the build after the street, the bridge, the buildings, the composites, the far context, the rear road and the
street objects' support (all the ground is there), before the vehicles and the surface tiles (the band takes the wall's
material, so the tiles' metric UVs reach it as they reach the wall).

The buildings: every inventory building (its footprint: the box of front_start_xy, width_m and depth_m, or footprint_xy),
and every composite or landmark of the category buildings (its footprint: the convex hull of its vertices within BASE_BAND_M
of its lowest). The ground: the triangles that are not near vertical of the support roots the street objects' contact uses
(object_contact_v001.SUPPORT_ROOTS) and of the top-level meshes named as water (a building on a quay). Along every footprint
edge, every STEP_M, a ray straight down OUT_M outside the wall gives the ground there; the band's bottom is the lowest of
them less EMBED_M, at most MAX_DROP_M below the base. A building with its lowest ground less than MIN_DROP_M below its base,
or no ground found along its walls, gets no band.

Each band is an object `<id>_ground_walls` in the buildings' collection, with the building's `building_id`, the drop
(`ground_walls_drop_m`) and the material of each edge: the material with the largest area among the building's near-vertical
faces at its base along that edge, glazing left out (else the building's first material).
"""
import json
import pathlib

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from object_contact_v001 import SUPPORT_ROOTS, _named

STEP_M, OUT_M, EMBED_M, OVERLAP_M = 0.5, 0.3, 0.05, 0.02
MIN_DROP_M, MAX_DROP_M = 0.01, 5.0
RAY_UP_M, RAY_LENGTH_M = 5.0, 5.0 + MAX_DROP_M + 5.0
BASE_BAND_M = 0.05  # a composite's or landmark's footprint: its vertices this close to its lowest
EDGE_NEAR_M, BASE_NEAR_M = 0.6, 0.3  # a face belongs to an edge's base: this close to the edge line and to the base
GLAZING = ('glazing', 'glass', 'window', 'windows')
COLLECTION = 'Architecture_and_Landmarks'


def ground_tree(deps):
    """BVH of the ground: support roots (with their children) and top-level meshes named as water; non-vertical triangles."""
    roots = [bpy.data.objects[n] for n in SUPPORT_ROOTS if n in bpy.data.objects]
    roots += [o for o in bpy.data.objects if o.parent is None and o.type == 'MESH' and _named(o.name, ('water',))
              and o not in roots]
    vertices, faces, names = [], [], set()
    for root in roots:
        for obj in [root, *root.children_recursive]:
            if obj.type != 'MESH':
                continue
            ev = obj.evaluated_get(deps)
            me = ev.to_mesh()
            me.calc_loop_triangles()
            start = len(vertices)
            vertices.extend(ev.matrix_world @ v.co for v in me.vertices)
            for tri in me.loop_triangles:
                p = [vertices[start + i] for i in tri.vertices]
                n = (p[1] - p[0]).cross(p[2] - p[0])
                if n.length > 1e-10 and abs(n.normalized().z) >= 0.1:
                    faces.append(tuple(start + i for i in tri.vertices))
            ev.to_mesh_clear()
            names.add(root.name)
    return (BVHTree.FromPolygons(vertices, faces, all_triangles=True) if faces else None), sorted(names)


def _ccw(poly):
    area = sum(poly[i].x * poly[(i + 1) % len(poly)].y - poly[(i + 1) % len(poly)].x * poly[i].y for i in range(len(poly)))
    return poly if area > 0 else poly[::-1]


def spec_footprint(s):
    """A building spec's footprint, world xy, counter-clockwise."""
    if s.get('footprint_xy'):
        return _ccw([Vector(p) for p in s['footprint_xy']])
    o, t, n = Vector(s['front_start_xy']), Vector(s['front_tangent_xy']), Vector(s['inward_xy'])
    w, d = s['width_m'], s['depth_m']
    return _ccw([o, o + t * w, o + t * w + n * d, o + n * d])


def _hull(points):
    pts = sorted(set((round(p.x, 4), round(p.y, 4)) for p in points))
    if len(pts) < 3:
        return []
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])  # noqa: E731
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return [Vector(p) for p in lower[:-1] + upper[:-1]]


def _world_vertices(objs, deps):
    out = []
    for o in objs:
        if o.type != 'MESH':
            continue
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        out.extend(ev.matrix_world @ v.co for v in me.vertices)
        ev.to_mesh_clear()
    return out


def hull_footprint(objs, deps):
    """(footprint world xy counter-clockwise, base z) of a composite or landmark: its lowest vertices' convex hull."""
    pts = _world_vertices(objs, deps)
    if not pts:
        return [], None
    z0 = min(p.z for p in pts)
    return _hull([p for p in pts if p.z <= z0 + BASE_BAND_M]), z0


def _edges(poly):
    return [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]


def _outward(a, b):
    e = (b - a).normalized()
    return Vector((e.y, -e.x))  # counter-clockwise polygon: the right of an edge is outside


def ground_along(tree, poly, base_z):
    """[(edge index, ground z)] every STEP_M along every edge, OUT_M outside it; edges without ground give nothing."""
    out = []
    for i, (a, b) in enumerate(_edges(poly)):
        length = (b - a).length
        if length < 1e-6:
            continue
        e, n = (b - a) / length, _outward(a, b)
        steps = max(1, int(length / STEP_M))
        for k in range(steps + 1):
            q = a + e * (length * k / steps) + n * OUT_M
            hit = tree.ray_cast(Vector((q.x, q.y, base_z + RAY_UP_M)), Vector((0, 0, -1)), RAY_LENGTH_M)
            if hit[0] is not None:
                out.append((i, hit[0].z))
    return out


def _distance_to_segment(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-12)))
    return (p - (a + ab * t)).length


def edge_materials(objs, poly, base_z):
    """The material of each edge's base: the largest area of the building's near-vertical faces within BASE_NEAR_M of its
    base and EDGE_NEAR_M of the edge, facing out, glazing left out; None where there is none."""
    areas = [dict() for _ in poly]
    for o in objs:
        if o.type != 'MESH' or not o.material_slots:
            continue
        mw, rot = o.matrix_world, o.matrix_world.to_3x3()
        for f in o.data.polygons:
            nrm = (rot @ f.normal)
            if nrm.length < 1e-9 or abs(nrm.normalized().z) > 0.2:
                continue
            zs = [(mw @ o.data.vertices[v].co).z for v in f.vertices]
            if min(zs) > base_z + BASE_NEAR_M:
                continue
            c = mw @ f.center
            mat = o.material_slots[f.material_index].material if f.material_index < len(o.material_slots) else None
            if mat is None or any(w in mat.name.lower() for w in GLAZING):
                continue
            for i, (a, b) in enumerate(_edges(poly)):
                if _distance_to_segment(Vector((c.x, c.y)), a, b) <= EDGE_NEAR_M and nrm.normalized().to_2d().dot(_outward(a, b)) > 0.5:
                    areas[i][mat] = areas[i].get(mat, 0.0) + f.area * (rot.median_scale ** 2)
    return [max(a, key=a.get) if a else None for a in areas]


def _fallback(objs):
    for o in objs:
        for slot in getattr(o, 'material_slots', []):
            if slot.material and not any(w in slot.material.name.lower() for w in GLAZING):
                return slot.material
    m = bpy.data.materials.get('ground_walls_fallback') or bpy.data.materials.new('ground_walls_fallback')
    m.diffuse_color = (0.45, 0.43, 0.40, 1.0)
    return m


def band(ident, poly, top, bottom, materials, collection):
    """The walls of the footprint from bottom to top, one quad per edge with that edge's material, facing out."""
    mats = []
    for m in materials:
        if m not in mats:
            mats.append(m)
    verts, faces, ids = [], [], []
    for i, (a, b) in enumerate(_edges(poly)):
        s = len(verts)
        verts += [(a.x, a.y, bottom), (b.x, b.y, bottom), (b.x, b.y, top), (a.x, a.y, top)]
        faces.append((s, s + 1, s + 2, s + 3))  # counter-clockwise footprint: this order faces out
        ids.append(mats.index(materials[i]))
    mesh = bpy.data.meshes.new(ident + '_ground_walls_mesh')
    mesh.from_pydata(verts, [], faces)
    for m in mats:
        mesh.materials.append(m)
    for f, idx in zip(mesh.polygons, ids):
        f.material_index = idx
    mesh.update()
    obj = bpy.data.objects.new(ident + '_ground_walls', mesh)
    collection.objects.link(obj)
    return obj


def _composite_ids(project, composites_path):
    if not composites_path:
        return []
    data = json.loads((pathlib.Path(project) / composites_path).read_text())
    return [o['id'] for o in data.get('objects', []) if o.get('category', 'buildings') == 'buildings']


def apply(project, inventory_path, composites_path=None):
    from hdd_runtime_environment import log
    p = pathlib.Path(project)
    deps = bpy.context.evaluated_depsgraph_get()
    tree, ground_names = ground_tree(deps)
    collection = bpy.data.collections.get(COLLECTION)
    rows = []
    if tree is None or collection is None:
        log('buildings', 'ground_walls_skipped', producer=__file__, ground=ground_names, collection=bool(collection))
        return {'buildings': 0, 'banded': 0, 'skipped': 'no ground' if tree is None else 'no buildings'}
    by_id = {}
    for o in bpy.data.objects:
        if o.get('building_id') is not None and o.type == 'MESH':
            by_id.setdefault(o['building_id'], []).append(o)
    inventory = json.loads((p / inventory_path).read_text())
    specs = [json.loads((p / r['path']).read_text()) for r in inventory.get('objects', []) if r.get('path')]
    todo = [(s['id'], s) for s in specs]
    todo += [(c, None) for c in _composite_ids(p, composites_path) if c not in {i for i, _ in todo}]
    for ident, s in todo:
        objs = [o for o in by_id.get(ident, []) if o.type == 'MESH']
        if s is not None and s.get('kind') != 'lathed_landmark' and s.get('front_start_xy') is not None:
            poly, base_z, how = spec_footprint(s), float(s['base_z']), 'spec'
        else:
            poly, base_z = hull_footprint(objs, deps)
            how = 'hull'
        row = {'id': ident, 'footprint': how, 'corners': len(poly)}
        if len(poly) < 3 or base_z is None:
            rows.append(dict(row, state='no footprint'))
            continue
        ground = ground_along(tree, poly, base_z)
        if not ground:
            rows.append(dict(row, base_z=round(base_z, 3), state='no ground'))
            continue
        lowest = min(z for _, z in ground)
        drop = base_z - lowest
        row.update(base_z=round(base_z, 3), lowest_ground_z=round(lowest, 3), drop_m=round(drop, 3), samples=len(ground))
        if drop < MIN_DROP_M:
            rows.append(dict(row, state='on the ground'))
            continue
        capped = drop > MAX_DROP_M
        bottom = base_z - min(drop, MAX_DROP_M) - EMBED_M
        found = edge_materials(objs, poly, base_z)
        fb = _fallback(objs)
        obj = band(ident, poly, base_z + OVERLAP_M, bottom, [m or fb for m in found], collection)
        obj['building_id'] = ident
        obj['ground_walls_drop_m'] = round(drop, 3)
        obj['evidence'] = 'toolkit ground_walls: the walls continued down to the lowest ground outside them'
        rows.append(dict(row, state='banded', bottom_z=round(bottom, 3), capped=capped,
                         edges_with_own_material=sum(m is not None for m in found)))
    banded = [r for r in rows if r['state'] == 'banded']
    result = {'buildings': len(rows), 'banded': len(banded),
              'max_drop_m': max((r['drop_m'] for r in banded), default=0.0), 'capped': [r['id'] for r in banded if r['capped']],
              'no_ground': [r['id'] for r in rows if r['state'] == 'no ground'], 'ground': ground_names, 'rows': rows}
    bpy.context.scene['ground_walls_report'] = json.dumps(result)  # kept in the .blend for the audit
    log('buildings', 'ground_walls_applied', producer=__file__, buildings=len(rows), banded=len(banded),
        max_drop_m=result['max_drop_m'], capped=result['capped'], no_ground=result['no_ground'])
    return result
