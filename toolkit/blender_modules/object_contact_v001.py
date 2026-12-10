"""Street objects' ground contact (feature object_contact: objects must not float or sink, as vehicles must not).

Runs inside headless Blender in the audit's contact pass (toolkit/blender_audit_entry.py) on the opened .blend, read only.

The objects: every top-level object of the scene that is not a vehicle (`instance_token`), a building or far context
(`building_id`, `far_context_id`), a support surface, a camera or a light, or named as ground (SURFACE_WORDS, whole
words, as the physical metrics read names: a plaza apron, a road cap), with its whole subtree; a top-level object named
another's followed by `_` (`alarm_029_label`) is a part of it, measured with it. Measured are the objects support-fit
can move: the street spec's street objects (`kind`) and street composites (`composite_spec`); the others (bridge lines,
the bridge and harbour, a rear-road truss: structures of their own specs), and any object named for a bridge or a rail
(BRIDGE_WORDS, whole words: a bridge walkway built as a composite), are listed as not measured. Annotated cones and
barriers carry `instance_token` and are measured with the vehicles (validate_scene_v006). Each object is measured on its
own, as support-fit sets each (the physical metrics merge objects whose boxes touch: an off object there is off here
too). Each is a street object of the street spec (`kind`), a composite (`composite_spec`), a bridge line (`bridge_kind`)
or other.

The rule is the vehicles' (validate_scene_v006) and the physical metrics' (eval_contact_astra.py): the support is the
triangles of the support roots that are not near vertical (|n_z| >= 0.1); the object's vertices within BAND_M of its
lowest each cast a ray straight down from RAY_UP_M above, RAY_LENGTH_M long; a vertex's gap is its height over the first
surface hit (negative: sunk); the object's gap is the smallest. It is off when |gap| > OFF_M, unsupported when no ray
hits (a sign on a facade, far context beyond the ground): reported, not failed.

Writes outputs/validation/object_contact_<version>.json: one row per object (name, source, spec id, gap, state, the surface
under its deepest vertex, rays) and a summary (passed: no object off).
"""
import json
import pathlib
import re

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SUPPORT_ROOTS = ('Metric_ground_and_road', 'Sidewalk_left', 'Sidewalk_right', 'Measured_pedestrian_plaza_support',
                 'Mainland_LiDAR_ground')
BAND_M, RAY_UP_M, RAY_LENGTH_M, OFF_M, MIN_NZ = 0.30, 2.0, 6.0, 0.10, 0.1
BRIDGE_WORDS = ('bridge', 'rail', 'railing', 'truss', 'harbor', 'harbour', 'parapet')  # never measured nor moved
SURFACE_WORDS = ('road', 'pavement', 'sidewalk', 'crosswalk', 'terrain', 'ground', 'plaza', 'median', 'curb', 'kerb', 'lane',
                 'asphalt', 'water', 'lawn', 'grass', 'sky', 'skydome', 'horizon')


def _named(name, words):
    text = re.sub(r'[^a-z]+', '_', name.lower())
    return any(re.search(rf'(^|_){w}s?(_|$)', text) for w in words)


def _ground_named(name):
    return _named(name, SURFACE_WORDS)


def _support(deps):
    vertices, faces, owners = [], [], []
    for name in SUPPORT_ROOTS:
        root = bpy.data.objects.get(name)
        if not root:
            continue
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
                if n.length < 1e-10 or abs(n.normalized().z) < MIN_NZ:
                    continue
                faces.append(tuple(start + i for i in tri.vertices))
                owners.append(name)
            ev.to_mesh_clear()
    if not faces:
        raise RuntimeError('object contact: no support triangles found')
    return BVHTree.FromPolygons(vertices, faces, all_triangles=True), owners


def _excluded(o):
    return (o.type in ('CAMERA', 'LIGHT') or o.name in SUPPORT_ROOTS or _ground_named(o.name)
            or any(k in o for k in ('instance_token', 'building_id', 'far_context_id')))


def _source(o):
    if 'kind' in o and 'spec_path' in o:
        return 'street'
    if 'composite_spec' in o:
        return 'composite'
    if 'bridge_kind' in o:
        return 'bridge'
    return 'other'


def objects():
    """{object name: [its top-level parts]} of the street objects."""
    tops = [o for o in bpy.data.objects if o.parent is None and not _excluded(o)]
    names = {o.name for o in tops}
    out = {}
    for o in sorted(tops, key=lambda o: len(o.name)):
        owner = next((n for n in sorted(names, key=len) if n != o.name and o.name.startswith(n + '_') and n in out), None)
        out.setdefault(owner or o.name, []).append(o)
    return out


def run(project, version):
    p = pathlib.Path(project)
    deps = bpy.context.evaluated_depsgraph_get()
    tree, owners = _support(deps)
    rows, skipped = [], []
    for name, parts in objects().items():
        if _source(parts[0]) not in ('street', 'composite') or _named(name, BRIDGE_WORDS):
            skipped.append({'object': name, 'source': _source(parts[0])})
            continue
        verts = []
        for part in parts:
            for obj in [part, *part.children_recursive]:
                if obj.type != 'MESH' or 'instance_token' in obj or 'building_id' in obj:
                    continue
                ev = obj.evaluated_get(deps)
                me = ev.to_mesh()
                used = {i for poly in me.polygons for i in poly.vertices}
                verts.extend(ev.matrix_world @ me.vertices[i].co for i in used)
                ev.to_mesh_clear()
        root = parts[0]
        row = {'object': name, 'source': _source(root), 'spec_id': root.get('static_id') or name,
               'spec_path': root.get('spec_path') or root.get('composite_spec'), 'parts': [o.name for o in parts]}
        if not verts:
            rows.append({**row, 'state': 'no geometry', 'gap_m': None, 'rays_hit': 0})
            continue
        low_z = min(v.z for v in verts)
        gaps = []
        for v in verts:
            if v.z > low_z + BAND_M:
                continue
            hit = tree.ray_cast(Vector((v.x, v.y, v.z + RAY_UP_M)), Vector((0, 0, -1)), RAY_LENGTH_M)
            if hit[0] is not None:
                gaps.append((v.z - hit[0].z, owners[hit[2]]))
        if not gaps:
            rows.append({**row, 'state': 'unsupported', 'gap_m': None, 'rays_hit': 0, 'lowest_z_m': round(low_z, 4)})
            continue
        gap, surface = min(gaps)
        state = 'floating' if gap > OFF_M else 'sunk' if gap < -OFF_M else 'on'
        rows.append({**row, 'state': state, 'gap_m': round(gap, 4), 'surface': surface, 'rays_hit': len(gaps),
                     'lowest_z_m': round(low_z, 4)})
    off = [r for r in rows if r['state'] in ('floating', 'sunk')]
    summary = {'objects': len(rows), 'off': len(off), 'floating': sum(r['state'] == 'floating' for r in rows),
               'sunk': sum(r['state'] == 'sunk' for r in rows), 'unsupported': sum(r['state'] == 'unsupported' for r in rows),
               'max_abs_gap_m': max((abs(r['gap_m']) for r in rows if r['gap_m'] is not None), default=None),
               'off_objects': [r['object'] for r in off], 'passed': not off,
               'not_measured': [x['object'] for x in skipped],
               'rule': f'vertices within {BAND_M} m of the lowest, rays down from {RAY_UP_M} m above; off beyond {OFF_M} m'}
    report = {'producer': __file__, 'blend': bpy.data.filepath, 'objects': rows, 'not_measured': skipped, 'summary': summary}
    out = p / 'outputs' / 'validation' / f'object_contact_{version}.json'
    with out.open('x') as f:
        json.dump(report, f, indent=1)
    return report
