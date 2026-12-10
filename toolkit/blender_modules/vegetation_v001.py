"""Hedges, shrubs and grass from the street spec (feature vegetation_kinds).

Runs right after the static scene (apply_static_v010), which makes an empty root for a kind it does not know: each
`hedge`, `shrub` and `grass` object of the street spec replaces its root with leaves and blades (foliage_v001):
    hedge  outline_xy [[x, y], ...] (seen from above) and height; or line_xy [[x, y], ...], depth_m and height or
           heights (one per line point), optional bottoms (where the leaves start, per point: a hedge seen only above
           a fence or wall); top 'clipped' (default) or 'loose'
    shrub  location (the centre at the ground), radius and height, or crown_profile [[height above the ground, radius],
           ...] from the bottom up
    grass  outline_xy and height (the blades'), optional density (tufts per m2)
each with color [r, g, b] (linear; the mid leaf or blade) and optional shades {light, dark} (astra vegetation), leaf_m
[length, width]. Hedges and shrubs: a solid core and the leaves around it; grass: tufts of blades. Every leaf and blade
stands on the built surface under it (the highest of the ground, road, sidewalk and plaza meshes the static scene made,
as apply_static_v005 rests street objects; the measured ground where none is under it), so a hedge on a slope or across
a curb follows it. One mesh per shade under the object's root, in the foliage material. Deterministic
(each object's leaves seeded by its id).
"""
import json
import pathlib
import random

import foliage_v001 as fol

KINDS = ('hedge', 'shrub', 'grass')
SURFACES = ('Metric_ground_and_road', 'Sidewalk_left', 'Sidewalk_right', 'Measured_pedestrian_plaza_support', 'Mainland_LiDAR_ground')
CELL_M = 0.02  # the surface height is looked up per cell of this size, the highest at its corners (a curb is a step)


class Surface:
    """The built surface's height at (x, y): the highest hit straight down on the static scene's ground meshes."""

    def __init__(self, project, world):
        import bpy
        from mathutils.bvhtree import BVHTree
        from hdd_runtime_environment import ground_model
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        self.trees = []
        for name in SURFACES:
            root = bpy.data.objects.get(name)
            if not root:
                continue
            for obj in [root] + list(root.children_recursive):
                if obj.type != 'MESH':
                    continue
                ev = obj.evaluated_get(deps)
                me = ev.to_mesh()
                verts = [ev.matrix_world @ v.co for v in me.vertices]
                faces = [tuple(p.vertices) for p in me.polygons]
                if faces:
                    self.trees.append((name, BVHTree.FromPolygons(verts, faces)))
                ev.to_mesh_clear()
        self.ground = ground_model(project, world)
        self.cache, self.corners, self.hits, self.misses = {}, {}, {}, 0

    def _at(self, x, y):
        """The highest surface straight down at (x, y), or the measured ground."""
        from mathutils import Vector
        best = None
        for name, tree in self.trees:
            hit = tree.ray_cast(Vector((x, y, 200.0)), Vector((0, 0, -1)), 400.0)
            if hit[0] is not None and (best is None or hit[0].z > best[0]):
                best = (hit[0].z, name)
        if best is None:
            self.misses += 1
            best = (float(self.ground.z(x, y)), 'measured ground')
        self.hits[best[1]] = self.hits.get(best[1], 0) + 1
        return best[0]

    def z(self, x, y):
        """The surface height for a point at (x, y): the highest of it at the corners of its CELL_M cell, so a point
        beside a curb takes the higher side and no part of a leaf or the core lies under the surface the audit finds
        under it (a ray down from the point)."""
        i, j = int(x // CELL_M), int(y // CELL_M)
        key = (i, j)
        if key not in self.cache:
            corners = []
            for ci, cj in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)):
                if (ci, cj) not in self.corners:
                    self.corners[(ci, cj)] = self._at(ci * CELL_M, cj * CELL_M)
                corners.append(self.corners[(ci, cj)])
            self.cache[key] = max(corners + [self._at(x, y)])
        return self.cache[key]

def far_side(line, ego):
    """+1 when the drive lies on the right of the line (its left normal points away from the street), else -1."""
    if not ego:
        return None
    mx = sum(p[0] for p in line) / len(line)
    my = sum(p[1] for p in line) / len(line)
    ex, ey = min(((p[0], p[1]) for p in ego), key=lambda p: (p[0] - mx) ** 2 + (p[1] - my) ** 2)
    (x0, y0), (x1, y1) = line[0][:2], line[-1][:2]
    left = (-(y1 - y0), x1 - x0)
    return -1 if (ex - mx) * left[0] + (ey - my) * left[1] > 0 else 1


def hull(obj, rng, ego=None):
    """(the foliage hull, its leaf style) of a hedge or shrub spec."""
    if obj['kind'] == 'hedge':
        top = obj.get('top', 'clipped')
        if obj.get('outline_xy'):
            return fol.Prism(obj['outline_xy'], obj['height'], top, rng), top
        return fol.Band(obj['line_xy'], obj['depth_m'], obj.get('heights') or obj['height'], top, rng, obj.get('bottoms'),
                        far_side(obj['line_xy'], ego) if obj.get('bottoms') else None), top
    x, y = obj['location'][:2]
    prof = obj.get('crown_profile')
    if not prof:
        h, r = float(obj['height']), float(obj['radius'])
        prof = [[0.0, 0.55 * r], [0.2 * h, 0.9 * r], [0.5 * h, r], [0.8 * h, 0.8 * r], [h, 0.25 * r]]
    return fol.Profile((x, y), prof, rng), 'shrub'


def _mesh(name, items, surface, coll, root, mat, per_vertex=False):
    """One mesh of leaves or blades ([(vertices above the ground, faces, shade)]) on the surface."""
    import bpy
    verts, faces = [], []
    for vs, fs, _ in items:
        n = len(verts)
        if per_vertex:
            verts.extend((x, y, z + surface.z(x, y)) for x, y, z in vs)
        else:  # a leaf or blade keeps its shape: the highest surface under any of its corners lifts all of it, so
            g = max(surface.z(x, y) for x, y, _ in vs)  # none of it sinks into a curb or sidewalk it straddles
            verts.extend((x, y, z + g) for x, y, z in vs)
        faces.extend(tuple(i + n for i in f) for f in fs)
    if not faces:
        return None
    mesh = bpy.data.meshes.new(name + '_mesh')
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    coll.objects.link(ob)
    ob.parent = root
    return ob


def build(obj, coll, surface, spec_path, ego=None):
    """The object's root (an empty) with its meshes; {leaves or blades, core faces}."""
    import bpy
    rng = random.Random(obj['id'])
    ident, kind = obj['id'], obj['kind']
    tones = fol.shades(obj.get('color') or (0.05, 0.09, 0.03), obj.get('shades'))
    mats = {k: fol.material(f'{ident} {kind} {k}', tones[k]) for k in ('light', 'mid', 'dark')}
    root = bpy.data.objects.new(ident, None)
    coll.objects.link(root)
    if kind == 'grass':
        items = fol.blades(obj['outline_xy'], rng, float(obj['height']), float(obj.get('density', fol.TUFTS_PER_M2)))
        info = {'blades': len(items)}
    else:
        h, style = hull(obj, rng, ego)
        items = fol.leaves(h, rng, style, tuple(obj['leaf_m']) if obj.get('leaf_m') else None)
        core = [(poly, [tuple(range(len(poly)))], 'core') for poly in h.core()]
        _mesh(f'{ident}_core', core, surface, coll, root, mats['dark'], per_vertex=True)
        info = {'leaves': len(items), 'core_faces': len(core), 'surface_m2': round(h.area(), 2)}
    for shade in ('light', 'mid', 'dark'):
        _mesh(f'{ident}_{shade}', [it for it in items if it[2] == shade], surface, coll, root, mats[shade])
    for key, value in (('kind', kind), ('evidence', obj.get('evidence', '')), ('confidence', obj.get('confidence', '')),
                       ('spec_path', spec_path), ('lidar_points', obj.get('point_count', 0)), ('vegetation', json.dumps(info))):
        root[key] = value if isinstance(value, (int, float, str)) else json.dumps(value)
    return info


def apply(project, spec_path):
    import bpy
    from hdd_runtime_environment import log
    p = pathlib.Path(project)
    s = json.loads((p / spec_path).read_text())
    objs = [o for o in s.get('objects', []) if o.get('kind') in KINDS]
    coll = bpy.data.collections['Street_Infrastructure']
    for o in objs:  # the empty roots apply_static_v002 made for kinds it does not know
        root = bpy.data.objects.get(o['id'])
        if root:
            for ob in list(root.children_recursive):
                bpy.data.objects.remove(ob, do_unlink=True)
            bpy.data.objects.remove(root, do_unlink=True)
    surface = Surface(p, s['world']) if objs else None
    made = []
    for o in objs:
        made.append({'id': o['id'], 'kind': o['kind'], **build(o, coll, surface, spec_path, s['world'].get('ego_path_local'))})
    result = {'spec': spec_path, 'objects': made,
              'surface_cells': dict(surface.hits) if surface else {}, 'cells_on_measured_ground': surface.misses if surface else 0}
    log('static', 'vegetation_applied', producer=__file__, result=result)
    return result
