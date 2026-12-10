"""Cones, posts and drums (feature cone_types).

Runs right after the street build (apply_static_v010), before anything moves street objects. Every street-spec object of
kind `cone` keeps its object (name, properties, where the street build put it: its base centre and its lowest point) and
gets the shape of its `type`; without one, the type its annotated box gives (toolkit.cone_types.box_type: 1.1 m or taller
a post, 0.5 m or wider and lower a drum, else a cone), else its height alone. Shapes, standard proportions scaled to the
object's height (assumed: road-work equipment, not measured per object):
  cone  square rubber base; an orange body tapering from about 0.14 m to 0.03 m radius; two white collars;
  post  a tall channelizer: an octagonal rubber base 0.42 m across, a short foot, a slim orange post 0.05 m in radius, a
        rounded top; two white bands in its upper half;
  drum  a 0.56 m barrel on a rubber ring, four white bands on orange, slightly narrowing to its lid.
Turned to its annotated heading where the spec names its box. Writes the scene's `cone_types_report`.
"""
import json
import math
import pathlib

TYPES = ('cone', 'post', 'drum')
POST_MIN_H, DRUM_MIN_W = 1.1, 0.5


def box_type(size_wlh):
    w, l, h = size_wlh
    if h >= POST_MIN_H:
        return 'post'
    if max(w, l) >= DRUM_MIN_W:
        return 'drum'
    return 'cone'


def _ring(r, z, n, yaw=0.0):
    return [(r * math.cos(yaw + 2 * math.pi * i / n), r * math.sin(yaw + 2 * math.pi * i / n), z) for i in range(n)]


class Parts:
    def __init__(self):
        self.parts = {}

    def add(self, verts, faces, mat):
        vs, fs = self.parts.setdefault(mat, ([], []))
        o = len(vs)
        vs.extend(verts)
        fs.extend([tuple(i + o for i in f) for f in faces])

    def frustum(self, r0, z0, r1, z1, mat, n=16, caps=True, yaw=0.0):
        verts = _ring(r0, z0, n, yaw) + _ring(r1, z1, n, yaw)
        faces = [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
        if caps:
            faces += [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
        self.add(verts, faces, mat)

    def lathe(self, profile, mats, n=16):
        """profile [(r, z), ...] bottom to top; mats one per segment."""
        for (r0, z0), (r1, z1), m in zip(profile[:-1], profile[1:], mats):
            self.frustum(r0, z0, r1, z1, m, n, caps=False)
        self.frustum(profile[0][0], profile[0][1], profile[0][0], profile[0][1] + 1e-4, mats[0], n)
        self.frustum(max(profile[-1][0], 1e-3), profile[-1][1], 1e-3, profile[-1][1] + 1e-4, mats[-1], n)

    def prism(self, half, z0, z1, mat, n, yaw):
        r = half / math.cos(math.pi / n)
        self.frustum(r, z0, r, z1, mat, n, caps=True, yaw=yaw + math.pi / n)


def shape(kind, h):
    """Parts of a cone, post or drum of height h, base at z = 0 (object frame, before its heading)."""
    P = Parts()
    if kind == 'post':
        P.prism(0.21, 0.0, 0.055, 'black', 8, 0.0)
        zs = [0.055, 0.12, 0.62 * h, 0.72 * h, 0.78 * h, 0.88 * h, h - 0.06]
        rr = [0.10, 0.062, 0.050, 0.049, 0.048, 0.046, 0.044]
        P.lathe(list(zip(rr, zs)), ['orange', 'orange', 'white', 'orange', 'white', 'orange'], n=12)
        P.lathe([(0.044, h - 0.06), (0.030, h - 0.015), (0.001, h)], ['orange', 'orange'], n=12)
    elif kind == 'drum':
        r = 0.28
        P.frustum(r + 0.04, 0.0, r + 0.04, 0.07, 'black', 20)
        zs = [0.07, 0.22 * h, 0.34 * h, 0.46 * h, 0.58 * h, 0.70 * h, 0.82 * h, 0.94 * h, h]
        rr = [r, r - 0.004, r - 0.008, r - 0.012, r - 0.016, r - 0.020, r - 0.024, r - 0.028, r - 0.05]
        P.lathe(list(zip(rr, zs)), ['orange', 'white', 'orange', 'white', 'orange', 'white', 'orange', 'white'], n=20)
    else:
        b = 0.36 if h < 0.8 else 0.40
        P.prism(b / 2, 0.0, 0.035, 'black', 4, 0.0)
        r0, r1 = (0.135 if h < 0.8 else 0.15), 0.028
        rad = lambda z: r0 + (r1 - r0) * (z - 0.035) / (h - 0.035)
        zs = [0.035, 0.42 * h, 0.60 * h, 0.68 * h, 0.80 * h, h - 0.02]
        P.lathe([(rad(z), z) for z in zs] + [(0.012, h)], ['orange', 'white', 'orange', 'white', 'orange', 'orange'], n=16)
    return P


def _material(name, colour, rough):
    import bpy
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        b.inputs['Base Color'].default_value = colour
        b.inputs['Roughness'].default_value = rough
        m.diffuse_color = colour
    return m


def _annotated(project):
    """{instance token: (median size_wlh, median heading)} of the annotations."""
    import numpy as np
    p = pathlib.Path(project) / 'derived/geometry/annotations_v001.json'
    if not p.is_file():
        return {}
    by = {}
    for a in json.loads(p.read_text())['annotations']:
        by.setdefault(a['instance_token'], []).append(a)
    out = {}
    for t, rows in by.items():
        size = np.median([r['size_wlh'] for r in rows], 0).tolist()
        w, x, y, z = rows[0]['rotation_wxyz']
        out[t] = (size, math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return out


def apply(project, spec_path):
    import bpy
    import numpy as np
    from hdd_runtime_environment import log
    p = pathlib.Path(project)
    spec = json.loads((p / spec_path).read_text())
    ann = _annotated(p)
    mats = {'orange': bpy.data.materials.get('Safety orange') or _material('Safety orange', (.82, .12, .018, 1), .55),
            'white': bpy.data.materials.get('Paint off white') or _material('Paint off white', (.72, .74, .70, 1), .4),
            'black': _material('Rubber black', (.02, .02, .02, 1), .8)}
    rows = []
    for o in spec.get('objects', []):
        if o.get('kind') != 'cone':
            continue
        parent = bpy.data.objects.get(o['id'])
        if parent is None:
            continue
        tok = o.get('annotation_instance') if isinstance(o.get('annotation_instance'), str) else None
        box = ann.get(tok)
        kind = o.get('type') if o.get('type') in TYPES else (box_type(box[0]) if box else ('post' if o['height'] >= POST_MIN_H else 'cone'))
        source = 'spec' if o.get('type') in TYPES else ('annotated box' if box else 'height')
        kids = [c for c in parent.children if c.type == 'MESH']
        pts = []
        for c in kids:
            M = np.array(c.matrix_world, float)
            co = np.array([v.co for v in c.data.vertices], float)
            if len(co):
                pts.append(co @ M[:3, :3].T + M[:3, 3])
        if pts:
            P = np.concatenate(pts)
            base = np.array([(P[:, 0].min() + P[:, 0].max()) / 2, (P[:, 1].min() + P[:, 1].max()) / 2, P[:, 2].min()])
        else:
            base = np.array(o['location'], float)
        for c in kids:
            me = c.data
            bpy.data.objects.remove(c, do_unlink=True)
            if me.users == 0:
                bpy.data.meshes.remove(me)
        yaw = box[1] if box else 0.0
        cy, sy = math.cos(yaw), math.sin(yaw)
        Pinv = parent.matrix_world.inverted()
        from mathutils import Vector
        for key, (verts, faces) in shape(kind, float(o['height'])).parts.items():
            world = [Vector((base[0] + cy * x - sy * y, base[1] + sy * x + cy * y, base[2] + z)) for x, y, z in verts]
            me = bpy.data.meshes.new(f'{o["id"]}_{kind}_{key}')
            me.from_pydata([tuple(Pinv @ v) for v in world], [], faces)
            me.materials.append(mats[key])
            ob = bpy.data.objects.new(me.name, me)
            for coll in parent.users_collection:
                coll.objects.link(ob)
            ob.parent = parent  # vertices in the parent's frame: world = parent's matrix @ local
        parent['cone_type'] = kind
        parent['cone_type_source'] = source
        rows.append({'id': o['id'], 'type': kind, 'source': source, 'height_m': o['height'],
                     'box_wlh': [round(x, 3) for x in box[0]] if box else None})
    counts = {k: sum(r['type'] == k for r in rows) for k in TYPES}
    bpy.context.scene['cone_types_report'] = json.dumps({'producer': __file__, 'counts': counts, 'cones': rows})
    log('build', 'cone_types_applied', producer=__file__, spec=spec_path, **counts)
    return {'counts': counts}
