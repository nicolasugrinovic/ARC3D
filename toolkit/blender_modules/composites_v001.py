"""Composite objects: landmarks, booths, street furniture and other objects no fixed kind covers, built from parts the
agent sizes from measurements (docs/spec_formats.md, "Composite objects"). Written for the toolkit,
it replaces scene-specific generators (such as a bottle generator) with one template.

    {"objects": [{"id", "category": "buildings" | "static", "kind": "composite", "origin_xy", "base_z", "heading_deg",
                  "parts": [...], "evidence"}]}

Parts, in the object's frame (origin at origin_xy and base_z, x along heading_deg; metres):
    lathe     profile_m [[z, r], ...] turned about a vertical axis through at_m; `bands` [{z: [z0, z1], color}]
    extrude   footprint_m [[x, y], ...] (relative to at_m) raised by height_m
    box       size_m [x, y, z], centred on at_m in x and y, bottom at at_m's z
    cylinder  radius_m, height_m (base centre at at_m);  cone: radius_m [bottom, top], height_m;  sphere: radius_m
              (centre at at_m), optional scale [sx, sy, sz]
    decal     a sign on another part (`on`): azimuth_deg and z_m (centre), size_m [width, height], outline oval | rect,
              color, optional text, text_color, text_height_m. On a lathe, cylinder or cone it wraps onto the host's
              real surface (each vertex at the host's radius at its own height, plus offset_m), so it never sinks
              into the host; on a box it lies on the face that azimuth_deg points at.
Every part: optional rotation_deg [rx, ry, rz] (about at_m; not for decals), repeat {"around": n, "start_deg": a}
(copies turned about the object's vertical axis) or {"along": n, "step_m": [dx, dy, dz]}, and roughness.
With smooth_shading (the recipe passes it when `smooth_composites` is on) coincident vertices are
merged (every polygon is built with its own) and the object is shaded smooth, with edges sharper than SHARP_DEG left
sharp: a lathe's rings no longer show as bands, boxes keep their edges.
"""
import json
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

import buildings_apply_v001 as base

DECAL_OFFSET_M = 0.03
SHARP_DEG = 30
MERGE_M = 1e-5


def _interp(profile, z):
    """Radius of a [[z, r], ...] profile at height z (None outside it)."""
    for (z0, r0), (z1, r1) in zip(profile, profile[1:]):
        if z0 <= z <= z1:
            return r0 + (r1 - r0) * (z - z0) / (z1 - z0) if z1 > z0 else max(r0, r1)
    return None


def _host_radius(host):
    """r(z) in the object's frame for a lathe, cylinder or cone host (z absolute, in the object's frame)."""
    at = host.get('at_m', [0, 0, 0])
    if host['shape'] == 'lathe':
        prof = host['profile_m']
    elif host['shape'] == 'cylinder':
        prof = [[0, host['radius_m']], [host['height_m'], host['radius_m']]]
    else:
        prof = [[0, host['radius_m'][0]], [host['height_m'], host['radius_m'][1]]]
    return lambda z: _interp(prof, z - at[2]), (at[0], at[1])


class Geometry:
    """Collects polygons in the object's frame with a material index each."""

    def __init__(self):
        self.polys = []

    def add(self, pts, mat):
        self.polys.append(([Vector(p) for p in pts], mat))

    def transform(self, start, m):
        self.polys[start:] = [([m @ p for p in pts], mat) for pts, mat in self.polys[start:]]


def _lathe_rings(g, profile, segs, mat_of, at, cap_top=True, cap_bottom=True):
    ring = lambda z, r: [(at[0] + r * math.cos(2 * math.pi * k / segs), at[1] + r * math.sin(2 * math.pi * k / segs), at[2] + z)  # noqa: E731
                         for k in range(segs)]
    for (z0, r0), (z1, r1) in zip(profile, profile[1:]):
        a, b = ring(z0, r0), ring(z1, r1)
        mat = mat_of((z0 + z1) / 2)
        for k in range(segs):
            g.add([a[k], a[(k + 1) % segs], b[(k + 1) % segs], b[k]], mat)
    if cap_bottom and profile[0][1] > 0:
        g.add(list(reversed(ring(*profile[0]))), mat_of(profile[0][0]))
    if cap_top and profile[-1][1] > 0:
        g.add(ring(*profile[-1]), mat_of(profile[-1][0]))


def _prism(g, foot, z0, z1, mat):
    lo = [(x, y, z0) for x, y in foot]
    hi = [(x, y, z1) for x, y in foot]
    n = len(foot)
    area = sum(foot[i][0] * foot[(i + 1) % n][1] - foot[(i + 1) % n][0] * foot[i][1] for i in range(n))
    if area < 0:  # counter-clockwise footprint: outward side faces
        lo, hi = lo[::-1], hi[::-1]
    for i in range(n):
        g.add([lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]], mat)
    g.add(list(reversed(lo)), mat)
    g.add(hi, mat)


def _sphere(g, c, r, scale, mat, n=24, m=12):
    pt = lambda i, j: (c[0] + scale[0] * r * math.sin(math.pi * j / m) * math.cos(2 * math.pi * i / n),  # noqa: E731
                       c[1] + scale[1] * r * math.sin(math.pi * j / m) * math.sin(2 * math.pi * i / n),
                       c[2] + scale[2] * r * math.cos(math.pi * j / m))
    for j in range(m):
        for i in range(n):
            g.add([pt(i, j), pt(i, j + 1), pt(i + 1, j + 1), pt(i + 1, j)], mat)


def _part_geometry(g, part, mat_of):
    at = part.get('at_m', [0, 0, 0])
    s = part['shape']
    if s == 'lathe':
        _lathe_rings(g, part['profile_m'], part.get('segments', 96), mat_of, at)
    elif s == 'cylinder':
        _lathe_rings(g, [[0, part['radius_m']], [part['height_m'], part['radius_m']]], part.get('segments', 32), mat_of, at)
    elif s == 'cone':
        _lathe_rings(g, [[0, part['radius_m'][0]], [part['height_m'], part['radius_m'][1]]], part.get('segments', 32), mat_of, at)
    elif s == 'box':
        dx, dy, dz = part['size_m']
        _prism(g, [(at[0] - dx / 2, at[1] - dy / 2), (at[0] + dx / 2, at[1] - dy / 2), (at[0] + dx / 2, at[1] + dy / 2),
                   (at[0] - dx / 2, at[1] + dy / 2)], at[2], at[2] + dz, mat_of(None))
    elif s == 'extrude':
        _prism(g, [(at[0] + x, at[1] + y) for x, y in part['footprint_m']], at[2], at[2] + part['height_m'], mat_of(None))
    elif s == 'sphere':
        _sphere(g, at, part['radius_m'], part.get('scale', [1, 1, 1]), mat_of(None))


def _copies(part):
    """The transforms (object frame) of a part's copies: rotation about its anchor, then the repeat."""
    at = Vector(part.get('at_m', [0, 0, 0]))
    rot = Euler([math.radians(a) for a in part.get('rotation_deg', [0, 0, 0])], 'XYZ').to_matrix().to_4x4()
    own = Matrix.Translation(at) @ rot @ Matrix.Translation(-at)
    rep = part.get('repeat') or {}
    if 'around' in rep:
        return [Matrix.Rotation(math.radians(rep.get('start_deg', 0) + 360 * i / rep['around']), 4, 'Z') @ own
                for i in range(rep['around'])]
    if 'along' in rep:
        return [Matrix.Translation(Vector(rep['step_m']) * i) @ own for i in range(rep['along'])]
    return [own]


def _outline(kind, n=64):
    """Unit outline (u, v in -1..1) and its polar rings: list of rings, ring 0 the centre."""
    rings = 6
    if kind == 'rect':
        cols, rows = 24, 12
        return [[(-1 + 2 * i / cols, -1 + 2 * j / rows) for i in range(cols + 1)] for j in range(rows + 1)], 'grid'
    return [[(0.0, 0.0)]] + [[(k / rings * math.cos(2 * math.pi * i / n), k / rings * math.sin(2 * math.pi * i / n))
                              for i in range(n)] for k in range(1, rings + 1)], 'polar'


def _surface_mesh(rings, layout, place):
    """Polygons over the outline's rings, each vertex placed by place(u, v)."""
    P = [[place(u, v) for u, v in ring] for ring in rings]
    polys = []
    if layout == 'grid':
        for j in range(len(P) - 1):
            for i in range(len(P[j]) - 1):
                polys.append([P[j][i], P[j][i + 1], P[j + 1][i + 1], P[j + 1][i]])
    else:
        n = len(P[1])
        for i in range(n):
            polys.append([P[0][0], P[1][i], P[1][(i + 1) % n]])
        for k in range(1, len(P) - 1):
            for i in range(n):
                polys.append([P[k][i], P[k + 1][i], P[k + 1][(i + 1) % n], P[k][(i + 1) % n]])
    return polys


def _wrap_place(host_r, axis, az, zc, w, h, out):
    rc = host_r(zc)

    def place(u, v):
        z = zc + v * h / 2
        r = (host_r(z) or rc) + out
        t = az + (u * w / 2) / rc
        return Vector((axis[0] + r * math.cos(t), axis[1] + r * math.sin(t), z))
    return place, rc


def _box_face(host, az):
    """(centre, outward normal, right) of the box face that azimuth `az` (radians, object frame) points at."""
    at = Vector(host.get('at_m', [0, 0, 0]))
    dx, dy, dz = host['size_m']
    rot = Euler([math.radians(a) for a in host.get('rotation_deg', [0, 0, 0])], 'XYZ').to_matrix()
    faces = [(Vector((1, 0, 0)), dx / 2), (Vector((-1, 0, 0)), dx / 2), (Vector((0, 1, 0)), dy / 2), (Vector((0, -1, 0)), dy / 2)]
    want = Vector((math.cos(az), math.sin(az), 0))
    n, d = max(faces, key=lambda f: (rot @ f[0]).dot(want))
    normal = rot @ n
    centre = at + rot @ (n * d) + Vector((0, 0, dz / 2))
    return centre, normal, Vector((0, 0, 1)).cross(normal).normalized()  # the viewer's right, facing the face


def _text_mesh(text, height):
    """The text as a mesh in its own frame (x along the text, y up, z out), and its width."""
    curve = bpy.data.curves.new('composite_text_tmp', 'FONT')
    curve.body = text
    curve.align_x, curve.align_y = 'CENTER', 'CENTER'
    curve.size = height / 0.72  # Blender's cap height is about 0.72 of the font size
    curve.extrude = 0.012
    ob = bpy.data.objects.new('composite_text_tmp', curve)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    mesh = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(curve)
    xs = [v.co.x for v in mesh.vertices]
    return mesh, (max(xs) - min(xs)) if xs else 0.0


def _decal(g_obj, collection, ident, part, host, mats, materials, frame, props):
    """A decal's plate (into the object's geometry) and its lettering (its own mesh object)."""
    az = math.radians(part['azimuth_deg'])
    w, h = part['size_m']
    out = part.get('offset_m', DECAL_OFFSET_M)
    rings, layout = _outline(part.get('outline', 'oval'))
    if host['shape'] in ('lathe', 'cylinder', 'cone'):
        host_r, axis = _host_radius(host)
        if host_r(part['z_m']) is None:
            raise ValueError(f'{ident}/{part["id"]}: z_m {part["z_m"]} is outside its host {host["id"]}')
        place, rc = _wrap_place(host_r, axis, az, part['z_m'], w, h, out)
        text_place = lambda x, y, zx: _wrap_place(host_r, axis, az, part['z_m'], 2, 2, out + 0.013 + zx)[0](x, y)  # noqa: E731
    else:
        centre, normal, right = _box_face(host, az)
        place = lambda u, v: centre + normal * out + right * (u * w / 2) + Vector((0, 0, v * h / 2))  # noqa: E731
        text_place = lambda x, y, zx: centre + normal * (out + 0.013 + zx) + right * x + Vector((0, 0, y))  # noqa: E731
    for poly in _surface_mesh(rings, layout, place):
        g_obj.add(poly, mats[('plate', part['id'])])
    if not part.get('text'):
        return None
    mesh, width = _text_mesh(part['text'], part.get('text_height_m', 0.55 * h))
    k = min(1.0, 0.85 * w / width) if width else 1.0
    verts = [text_place(v.co.x * k, v.co.y * k, v.co.z) for v in mesh.vertices]
    faces = [list(p.vertices) for p in mesh.polygons]
    bpy.data.meshes.remove(mesh)
    tm = bpy.data.meshes.new(f'{ident}_{part["id"]}_text_mesh')
    tm.from_pydata([tuple(frame @ v) for v in verts], [], faces)
    tm.materials.append(materials[mats[('text', part['id'])]])
    tm.update()
    ob = bpy.data.objects.new(f'{ident}_{part["id"]}_text', tm)
    collection.objects.link(ob)
    for key, value in props.items():
        ob[key] = value
    return ob.name


def make_composite(spec, collection, smooth_shading=False):
    ident = spec['id']
    parts = {p['id']: p for p in spec['parts']}
    materials, mats = [], {}

    def material(key, color, rough):
        name = f'{ident}_{key[1]}' + ('_text' if key[0] == 'text' else '')
        mats[key] = len(materials)
        materials.append(base.simple_material(name, color, rough))

    for p in spec['parts']:
        material(('part', p['id']), p['color'], p.get('roughness', .6))
        for i, b in enumerate(p.get('bands', [])):
            material(('band', f'{p["id"]}_band{i}'), b['color'], p.get('roughness', .6))
        if p['shape'] == 'decal':
            mats[('plate', p['id'])] = mats[('part', p['id'])]
            if p.get('text'):
                material(('text', p['id']), p.get('text_color', [0.9, 0.9, 0.88]), .5)
    h = math.radians(spec.get('heading_deg', 0))
    frame = Matrix.Translation((*spec['origin_xy'], spec['base_z'])) @ Matrix.Rotation(h, 4, 'Z')
    g = Geometry()
    props = {'building_id': ident} if spec.get('category', 'buildings') == 'buildings' else {'static_id': ident}
    props['composite_spec'] = spec.get('_path', '')
    texts = []
    for p in spec['parts']:
        if p['shape'] == 'decal':
            continue

        def mat_of(z, p=p):
            for i, b in enumerate(p.get('bands', [])):
                if z is not None and b['z'][0] <= z <= b['z'][1]:
                    return mats[('band', f'{p["id"]}_band{i}')]
            return mats[('part', p['id'])]
        for m in _copies(p):
            start = len(g.polys)
            _part_geometry(g, p, mat_of)
            g.transform(start, m)
    for p in spec['parts']:
        if p['shape'] == 'decal':
            t = _decal(g, collection, ident, p, parts[p['on']], mats, materials, frame, props)
            if t:
                texts.append(t)
    verts, faces, ids = [], [], []
    for pts, mat in g.polys:
        start = len(verts)
        verts.extend(tuple(frame @ q) for q in pts)
        faces.append(list(range(start, start + len(pts))))
        ids.append(mat)
    mesh = bpy.data.meshes.new(ident + '_mesh')
    mesh.from_pydata(verts, [], faces)
    for m in materials:
        mesh.materials.append(m)
    for face, i in zip(mesh.polygons, ids):
        face.material_index = i
    mesh.validate()
    if smooth_shading:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=MERGE_M)
        bm.to_mesh(mesh)
        bm.free()
        mesh.shade_smooth()
        mesh.set_sharp_from_angle(angle=math.radians(SHARP_DEG))
    mesh.update()
    ob = bpy.data.objects.new(ident, mesh)
    collection.objects.link(ob)
    for key, value in props.items():
        ob[key] = value
    return ob, texts


def apply(project, composites_path, smooth_shading=False):
    from hdd_runtime_environment import log
    p = Path(project)
    data = json.loads((p / composites_path).read_text())
    made = []
    for spec in data['objects']:
        spec = dict(spec, _path=composites_path)
        name = 'Architecture_and_Landmarks' if spec.get('category', 'buildings') == 'buildings' else 'Street_composites'
        collection = bpy.data.collections.get(name)
        if collection is None:
            collection = bpy.data.collections.new(name)
            bpy.context.scene.collection.children.link(collection)
        ob, texts = make_composite(spec, collection, smooth_shading)
        made.append({'id': spec['id'], 'object': ob.name, 'category': spec.get('category', 'buildings'),
                     'parts': len(spec['parts']), 'text_objects': texts, 'polygons': len(ob.data.polygons)})
    result = {'composites': composites_path, 'smooth_shading': smooth_shading, 'objects': made}
    log('composites', 'applied', producer=__file__, result=result)
    return result
