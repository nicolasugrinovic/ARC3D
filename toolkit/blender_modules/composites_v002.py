"""Composite objects: composites_v001 plus the parts `foliage` and `grass` (feature vegetation_kinds; the
hedge, shrub and grass kinds' code, foliage_v001):
    foliage   leaves filling a hull, with a solid core inside: `hull` ellipsoid (radius_m, optional scale [sx, sy, sz],
              centred on at_m), box (size_m, centred on at_m in x and y, bottom at its z), extrude (footprint_m,
              height_m) or profile (profile_m [[z, r], ...] about a vertical axis through at_m); `top` clipped or loose
              (default loose), optional leaf_m [length, width] and shades {light, dark}
    grass     tufts of blades over footprint_m (at at_m's z), height_m the blades', optional density (tufts per m2)
in the foliage material (light, mid and dark shades of `color`). With `organic` (feature organic_composites) any part
also takes:
    texture   {variation (0-1, default 0.2), bump (0-1, default 0.3), scale_m (default 0.5)}: its material's colour
              varied in world-space patches of about scale_m and its surface bumped
    noise     {amplitude_m, scale_m (default 0.5)}: its polygons subdivided (every edge split at once, so no cracks)
              until about scale_m / 3 long and every vertex moved out or in from the part's centre by up to
              amplitude_m (Perlin noise of its position: coincident vertices move together); rocks, rough walls
    scatter   {count, on (a part's id: its upward faces) or area_m [[x, y], ...] with z_m, scale [min, max] (default
              [0.8, 1.2]), rotate_deg (default 180), seed}: the part copied `count` times at random points there, each
              turned about the vertical and sized at random within the ranges (its own at_m ignored); stones on a
              bed, flowers in a planter, tufts on a wall top
Everything else as composites_v001:

Composite objects: landmarks, booths, street furniture and other objects no fixed kind covers, built from parts the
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
import random
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

import buildings_apply_v001 as base
import foliage_v001 as fol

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

LEAFY = ('foliage', 'grass')
NOISE_LEVELS, NOISE_CAP = 4, 150000


def _subdivide(polys, max_edge):
    """[(points, material)] split until every edge is max_edge or shorter (NOISE_LEVELS at most, NOISE_CAP polygons):
    polygons of five or more corners become triangles round their centre first, then every edge of every polygon is
    split at its middle at each level, so neighbours share their new corners and displacing them leaves no cracks."""
    out = []
    for pts, m in polys:
        if len(pts) > 4:
            o = sum(pts, Vector()) / len(pts)
            out += [([pts[i], pts[(i + 1) % len(pts)], o], m) for i in range(len(pts))]
        else:
            out.append((list(pts), m))
    for _ in range(NOISE_LEVELS):
        longest = max((max((a - b).length for a, b in zip(p, p[1:] + p[:1])) for p, _ in out), default=0.0)
        if longest <= max_edge or len(out) * 4 > NOISE_CAP:
            break
        nxt = []
        for p, m in out:
            if len(p) == 3:
                a, b, c = p
                ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
                nxt += [([a, ab, ca], m), ([ab, b, bc], m), ([ca, bc, c], m), ([ab, bc, ca], m)]
            else:
                a, b, c, d = p
                ab, bc, cd, da, o = (a + b) / 2, (b + c) / 2, (c + d) / 2, (d + a) / 2, (a + b + c + d) / 4
                nxt += [([a, ab, o, da], m), ([ab, b, bc, o], m), ([o, bc, c, cd], m), ([da, o, cd, d], m)]
        out = nxt
    return out


def _noise(g, start, part):
    """The part's polygons from `start` on: subdivided and displaced from their centre by Perlin noise."""
    from mathutils import noise as mnoise
    amp, scale = float(part['noise']['amplitude_m']), float(part['noise'].get('scale_m', 0.5))
    polys = _subdivide(g.polys[start:], scale / 3)
    pts = [q for poly, _ in polys for q in poly]
    if not pts:
        return
    c = sum(pts, Vector()) / len(pts)

    def moved(q):
        d = q - c
        d = d.normalized() if d.length > 1e-6 else Vector((0, 0, 1))
        return q + d * amp * mnoise.noise(q / scale)
    g.polys[start:] = [([moved(q) for q in poly], m) for poly, m in polys]


def _textured(name, color, rough, tex):
    """A part's material with its colour varied in patches and its surface bumped (texture)."""
    mat = base.simple_material(name, color, rough)
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    var, bump, scale = float(tex.get('variation', 0.2)), float(tex.get('bump', 0.3)), float(tex.get('scale_m', 0.5))
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 1.0 / max(scale, 1e-3)
    nt.links.new(geo.outputs['Position'], noise.inputs['Vector'])
    rng = nt.nodes.new('ShaderNodeMapRange')
    rng.inputs['From Min'].default_value, rng.inputs['From Max'].default_value = 0.3, 0.7
    rng.inputs['To Min'].default_value, rng.inputs['To Max'].default_value = 1 - var, 1 + var
    nt.links.new(noise.outputs['Fac'], rng.inputs['Value'])
    mul = nt.nodes.new('ShaderNodeVectorMath')
    mul.operation = 'SCALE'
    mul.inputs[0].default_value = color[:3]
    nt.links.new(rng.outputs['Result'], mul.inputs['Scale'])
    nt.links.new(mul.outputs['Vector'], bsdf.inputs['Base Color'])
    if bump > 0:
        fine = nt.nodes.new('ShaderNodeTexNoise')
        fine.inputs['Scale'].default_value = 4.0 / max(scale, 1e-3)
        nt.links.new(geo.outputs['Position'], fine.inputs['Vector'])
        b = nt.nodes.new('ShaderNodeBump')
        b.inputs['Strength'].default_value = bump
        b.inputs['Distance'].default_value = 0.02 * scale
        nt.links.new(fine.outputs['Fac'], b.inputs['Height'])
        nt.links.new(b.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def _scatter_points(sc, hosts, rng):
    """`count` points: on a host part's upward faces (area-weighted) or inside an area at z_m."""
    out = []
    if sc.get('on'):
        tris = []
        for pts, _ in hosts[sc['on']]:
            for i in range(1, len(pts) - 1):
                a, b, c = pts[0], pts[i], pts[i + 1]
                n = (b - a).cross(c - a)
                if n.length > 1e-9 and n.normalized().z > 0.5:
                    tris.append((a, b, c, n.length / 2))
        if not tris:
            raise ValueError(f'scatter on {sc["on"]}: it has no upward faces')
        weights = [t[3] for t in tris]
        for _ in range(int(sc['count'])):
            a, b, c, _a = rng.choices(tris, weights=weights)[0]
            u, v = rng.random(), rng.random()
            if u + v > 1:
                u, v = 1 - u, 1 - v
            out.append(a + (b - a) * u + (c - a) * v)
        return out
    poly = sc['area_m']
    xs, ys = [q[0] for q in poly], [q[1] for q in poly]
    while len(out) < int(sc['count']):
        x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
        if fol.inside_polygon(x, y, poly):
            out.append(Vector((x, y, float(sc.get('z_m', 0.0)))))
    return out


def _foliage_geometry(g, part, mats, rng):
    """A foliage or grass part's leaves or blades (and core) into the object's geometry, in its frame."""
    at = part.get('at_m', [0, 0, 0])
    if part['shape'] == 'grass':
        area = [[at[0] + x, at[1] + y] for x, y in part['footprint_m']]
        items = fol.blades(area, rng, float(part['height_m']), float(part.get('density', fol.TUFTS_PER_M2)))
        core, zoff = [], at[2]
    else:
        kind = part.get('hull', 'ellipsoid')
        if kind == 'ellipsoid':  # its own frame is the object's: centred on at_m, so z needs no shift
            sc, r = part.get('scale', [1, 1, 1]), float(part['radius_m'])
            h, zoff = fol.Ellipsoid(at, [r * sc[0], r * sc[1], r * sc[2]], rng), 0.0
        elif kind == 'box':
            dx, dy, dz = part['size_m']
            h = fol.Prism([[at[0] - dx / 2, at[1] - dy / 2], [at[0] + dx / 2, at[1] - dy / 2], [at[0] + dx / 2, at[1] + dy / 2],
                           [at[0] - dx / 2, at[1] + dy / 2]], dz, part.get('top', 'clipped'), rng)
            zoff = at[2]
        elif kind == 'extrude':
            h = fol.Prism([[at[0] + x, at[1] + y] for x, y in part['footprint_m']], part['height_m'], part.get('top', 'loose'), rng)
            zoff = at[2]
        else:
            h, zoff = fol.Profile((at[0], at[1]), part['profile_m'], rng), at[2]
        core = h.core()
        style = 'clipped' if part.get('top') == 'clipped' else 'loose'
        items = fol.leaves(h, rng, style, tuple(part['leaf_m']) if part.get('leaf_m') else None)
    for poly in core:
        g.add([(x, y, z + zoff) for x, y, z in poly], mats['dark'])
    for vs, fs, shade in items:
        for f in fs:
            g.add([(vs[i][0], vs[i][1], vs[i][2] + zoff) for i in f], mats[shade])


def make_composite(spec, collection, smooth_shading=False, vegetation=False, organic=False):
    ident = spec['id']
    parts = {p['id']: p for p in spec['parts']}
    materials, mats = [], {}

    def material(key, color, rough, tex=None):
        name = f'{ident}_{key[1]}' + ('_text' if key[0] == 'text' else '')
        mats[key] = len(materials)
        materials.append(_textured(name, color, rough, tex) if tex else base.simple_material(name, color, rough))

    if not organic and any(k in p for p in spec['parts'] for k in ('texture', 'noise', 'scatter')):
        raise ValueError(f'{ident}: texture, noise and scatter are not part of this toolkit version (organic_composites is off)')

    for p in spec['parts']:
        if p['shape'] in LEAFY:
            if not vegetation:
                raise ValueError(f'{ident}/{p["id"]}: {p["shape"]} parts are not part of this toolkit version (vegetation_kinds is off)')
            tones = fol.shades(p['color'], p.get('shades'))
            for shade in ('light', 'mid', 'dark'):
                mats[('leaf', p['id'], shade)] = len(materials)
                materials.append(fol.material(f'{ident}_{p["id"]}_{shade}', tones[shade]))
            continue
        material(('part', p['id']), p['color'], p.get('roughness', .6), p.get('texture'))
        for i, b in enumerate(p.get('bands', [])):
            material(('band', f'{p["id"]}_band{i}'), b['color'], p.get('roughness', .6), p.get('texture'))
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
    hosts = {}

    def place(p, transforms, rng):
        """The part's polygons at each transform (object frame), noise applied to each copy; their range in g."""
        first = len(g.polys)
        for m in transforms:
            start = len(g.polys)
            if p['shape'] in LEAFY:
                _foliage_geometry(g, p, {k: mats[('leaf', p['id'], k)] for k in ('light', 'mid', 'dark')}, rng)
            else:
                def mat_of(z, p=p):
                    for i, b in enumerate(p.get('bands', [])):
                        if z is not None and b['z'][0] <= z <= b['z'][1]:
                            return mats[('band', f'{p["id"]}_band{i}')]
                    return mats[('part', p['id'])]
                _part_geometry(g, p, mat_of)
            g.transform(start, m)
            if organic and p.get('noise'):
                _noise(g, start, p)
        return first

    for p in spec['parts']:
        if p['shape'] == 'decal' or (organic and p.get('scatter')):
            continue
        first = place(p, _copies(p), random.Random(f'{ident}/{p["id"]}'))
        hosts[p['id']] = g.polys[first:]
    for p in spec['parts']:  # scattered parts, after their hosts
        if p['shape'] == 'decal' or not (organic and p.get('scatter')):
            continue
        sc = p['scatter']
        rng = random.Random(f'{ident}/{p["id"]}/{sc.get("seed", 0)}')
        own = dict(p, at_m=[0, 0, 0])
        lo, hi = sc.get('scale', [0.8, 1.2])
        turn = math.radians(sc.get('rotate_deg', 180))
        transforms = [Matrix.Translation(q) @ Matrix.Rotation(rng.uniform(-turn, turn), 4, 'Z') @ Matrix.Scale(rng.uniform(lo, hi), 4)
                      for q in _scatter_points(sc, hosts, rng)]
        place(own, transforms, rng)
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


def apply(project, composites_path, smooth_shading=False, vegetation=False, organic=False):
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
        ob, texts = make_composite(spec, collection, smooth_shading, vegetation, organic)
        made.append({'id': spec['id'], 'object': ob.name, 'category': spec.get('category', 'buildings'),
                     'parts': len(spec['parts']), 'text_objects': texts, 'polygons': len(ob.data.polygons)})
    result = {'composites': composites_path, 'smooth_shading': smooth_shading, 'vegetation': vegetation, 'organic': organic,
              'objects': made}
    log('composites', 'applied', producer=__file__, result=result)
    return result
