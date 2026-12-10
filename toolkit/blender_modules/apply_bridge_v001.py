"""Bridge railings and barriers from `astra bridge` (feature bridge_tool).
Replaces the fixed parapet profile of apply_static_v002 (a 1.7 x 0.4 m slab,
two beams and a balustrade 1.35 m apart, straight along the street's axis; the street spec's `bridge.parapets` false)
with the lines the measurement marks `build`.

    {"lines": [{"id", "kind": "bridge_barrier" | "bridge_railing" | "railing_or_fence", "build": true,
                "polyline_xy": [[x, y], ...], "base_z": [z per vertex],
                "build_heights": {"top_m", "bottom_m", "beam_m": [z0, z1] (barriers)},
                "style": {"baluster_spacing_m", "post_spacing_m", "color_rgb"},
                "neighbours": [{"id", "spacing_m"}], ...}]}

Every part follows the line's polyline and the surface it stands on (base_z per vertex), in the local frame.
    bridge_barrier   with `parts` (astra bridge's barrier_parts: the LiDAR shows a wall and a girder behind it): a
                     concrete wall at its face's offset up to its top (WALL_T thick, assumed), a steel tube rail on it
                     at its height on brackets every bracket_spacing_m, and the girder at its offset over its band:
                     a web with top and bottom flanges and stiffeners every stiffener_spacing_m on its road side;
                     without: a concrete base from the surface to the beam band's bottom (BASE_W wide), a steel plate
                     over the beam band (PLATE_T thick), a rail on top at top_m, and posts every post_spacing_m
    bridge_railing / railing_or_fence
                     posts every post_spacing_m, a top rail at top_m, a bottom rail at the measured bottom (BOTTOM_M
                     where a barrier between the road and the railing hides its foot from the LiDAR), and balusters
                     every baluster_spacing_m between the rails
A value the measurement left out (post spacing, colour) takes the default below and is listed under `assumed` in the
module's report. One mesh per line, in the collection Bridge_railings, with `static_id` (so the audit and delivery treat
it as a street object) and `bridge_line`.
"""
import json
import math
from pathlib import Path

import bmesh
import bpy

import buildings_apply_v001 as base

BASE_W, PLATE_T = 0.35, 0.08
WALL_T, TUBE_R, BRACKET_W = 0.3, 0.045, 0.08                       # assumed (the LiDAR sees the wall's face only)
WEB_T, FLANGE_W, FLANGE_T, STIFF_D, STIFF_T = 0.03, 0.3, 0.03, 0.12, 0.02  # assumed girder section
RAIL_R, POST_W, BALUSTER_R = 0.03, 0.08, 0.009
BOTTOM_M = 0.1
DEFAULTS = {'post_spacing_m': 3.0, 'baluster_spacing_m': 0.12, 'barrier_post_spacing_m': 2.0,
            'bracket_spacing_m': 3.0, 'stiffener_spacing_m': 0.8,
            'railing_color': [0.75, 0.76, 0.74], 'steel_color': [0.55, 0.56, 0.55], 'concrete_color': [0.42, 0.41, 0.38]}


def _material(name, color, rough=0.5, metal=0.0):
    return base.simple_material(name, color, rough, metal)


class Path3:
    """Arc-length parametrised polyline with its surface height."""

    def __init__(self, xy, z):
        self.xy = [tuple(p) for p in xy]
        self.z = list(z)
        self.cum = [0.0]
        for a, b in zip(self.xy, self.xy[1:]):
            self.cum.append(self.cum[-1] + math.dist(a, b))
        self.length = self.cum[-1]

    def at(self, s):
        """(x, y, surface z, unit tangent) at arc length s."""
        s = min(max(s, 0.0), self.length)
        i = max(0, min(len(self.cum) - 2, next((k for k in range(len(self.cum) - 1) if self.cum[k + 1] >= s), len(self.cum) - 2)))
        L = max(self.cum[i + 1] - self.cum[i], 1e-9)
        t = (s - self.cum[i]) / L
        (x0, y0), (x1, y1) = self.xy[i], self.xy[i + 1]
        return (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, self.z[i] + (self.z[i + 1] - self.z[i]) * t,
                ((x1 - x0) / L, (y1 - y0) / L))


class Mesh:
    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def quad_strip(self, rings, mat, closed=True):
        """Faces between consecutive rings (lists of equal length)."""
        start = len(self.v)
        n = len(rings[0])
        for r in rings:
            self.v.extend(r)
        for i in range(len(rings) - 1):
            for k in range(n if closed else n - 1):
                a, b = start + i * n + k, start + i * n + (k + 1) % n
                self.f.append([a, b, b + n, a + n])
                self.m.append(mat)
        for cap in (range(start, start + n), range(start + (len(rings) - 1) * n, start + len(rings) * n)):
            self.f.append(list(cap))
            self.m.append(mat)

    def swept_box(self, path, s0, s1, off, z0, z1, width, mat, step=0.5):
        """A box section (width across, z0..z1 above the surface) swept along the path from s0 to s1, offset `off`
        across (left of the tangent positive)."""
        rings = []
        n = max(1, int(math.ceil((s1 - s0) / step)))
        for i in range(n + 1):
            x, y, z, (tx, ty) = path.at(s0 + (s1 - s0) * i / n)
            nx, ny = -ty, tx
            ring = []
            for a, h in ((-width / 2, z0), (width / 2, z0), (width / 2, z1), (-width / 2, z1)):
                ring.append((x + nx * (off + a), y + ny * (off + a), z + h))
            rings.append(ring)
        self.quad_strip(rings, mat)

    def tube(self, path, s0, s1, off, height, radius, mat, sides=8, step=0.5):
        rings = []
        n = max(1, int(math.ceil((s1 - s0) / step)))
        for i in range(n + 1):
            x, y, z, (tx, ty) = path.at(s0 + (s1 - s0) * i / n)
            nx, ny = -ty, tx
            rings.append([(x + nx * (off + radius * math.cos(2 * math.pi * k / sides)),
                           y + ny * (off + radius * math.cos(2 * math.pi * k / sides)),
                           z + height + radius * math.sin(2 * math.pi * k / sides)) for k in range(sides)])
        self.quad_strip(rings, mat)

    def post(self, path, s, off, z0, z1, radius, mat, sides=6, square=False):
        x, y, z, (tx, ty) = path.at(s)
        nx, ny = -ty, tx
        ring = []
        for k in range(4 if square else sides):
            ang = 2 * math.pi * k / (4 if square else sides) + (math.pi / 4 if square else 0)
            ca, sa = math.cos(ang) * radius, math.sin(ang) * radius
            ring.append((x + tx * ca + nx * (off + sa), y + ty * ca + ny * (off + sa)))
        self.quad_strip([[(px, py, z + z0) for px, py in ring], [(px, py, z + z1) for px, py in ring]], mat)


def build_line(line, collection):
    """One mesh for one line; returns (object, assumed fields)."""
    path = Path3(line['polyline_xy'], line['base_z'])
    hts = line.get('build_heights') or line.get('heights') or {}
    st = line.get('style') or {}
    assumed = []
    mesh = Mesh()
    top = hts.get('top_m', 1.1)
    if line['kind'] == 'bridge_barrier' and line.get('parts'):
        pt = line['parts']
        away = -1.0 if pt['road_left'] else 1.0
        for k in ('bracket_spacing_m', 'stiffener_spacing_m', 'base_color_rgb', 'color_rgb'):
            if not st.get(k):
                assumed.append(k)
        mats = [_material(f'{line["id"]}_concrete', st.get('base_color_rgb') or DEFAULTS['concrete_color'], .8),
                _material(f'{line["id"]}_steel', st.get('color_rgb') or DEFAULTS['steel_color'], .45, .6)]
        w = pt['wall']
        mesh.swept_box(path, 0, path.length, w['offset_m'] + away * WALL_T / 2, 0.0, w['top_m'], WALL_T, 0)
        if pt.get('rail'):
            r_off, r_h = w['offset_m'] + away * 0.1, pt['rail']['height_m']
            mesh.tube(path, 0, path.length, r_off, r_h, TUBE_R, 1)
            sp, s = st.get('bracket_spacing_m') or DEFAULTS['bracket_spacing_m'], 0.3
            while s <= path.length:
                mesh.post(path, s, r_off, w['top_m'], r_h, BRACKET_W / 2, 1, square=True)
                s += sp
        g = pt['girder']
        mesh.swept_box(path, 0, path.length, g['offset_m'], g['bottom_m'], g['top_m'], WEB_T, 1)
        mesh.swept_box(path, 0, path.length, g['offset_m'], g['top_m'] - FLANGE_T, g['top_m'], FLANGE_W, 1)
        mesh.swept_box(path, 0, path.length, g['offset_m'], g['bottom_m'], g['bottom_m'] + FLANGE_T, FLANGE_W, 1)
        sp, s = st.get('stiffener_spacing_m') or DEFAULTS['stiffener_spacing_m'], 0.2
        while s <= path.length:
            mesh.post(path, s, g['offset_m'] - away * (WEB_T + STIFF_D) / 2, g['bottom_m'] + FLANGE_T, g['top_m'] - FLANGE_T,
                      0.035, 1, square=True)
            s += sp
    elif line['kind'] == 'bridge_barrier':
        post_sp = st.get('post_spacing_m') or DEFAULTS['barrier_post_spacing_m']
        if not st.get('post_spacing_m'):
            assumed.append('post_spacing_m')
        beam = hts.get('beam_m') or [0.45, 0.9]
        if not st.get('base_color_rgb'):
            assumed.append('base_color_rgb')
        mats = [_material(f'{line["id"]}_concrete', st.get('base_color_rgb') or DEFAULTS['concrete_color'], .8),
                _material(f'{line["id"]}_steel', st.get('color_rgb') or DEFAULTS['steel_color'], .45, .6)]
        if not st.get('color_rgb'):
            assumed.append('color_rgb')
        mesh.swept_box(path, 0, path.length, 0.0, 0.0, beam[0], BASE_W, 0)
        mesh.swept_box(path, 0, path.length, 0.0, beam[0], beam[1], PLATE_T, 1)
        mesh.tube(path, 0, path.length, 0.0, top - RAIL_R, RAIL_R * 1.5, 1)
        s = 0.0
        while s <= path.length:
            mesh.post(path, s, 0.0, beam[0], top, POST_W / 2, 1, square=True)
            s += post_sp
    else:
        post_sp = st.get('post_spacing_m') or DEFAULTS['post_spacing_m']
        bal = st.get('baluster_spacing_m') or DEFAULTS['baluster_spacing_m']
        for k, v in (('post_spacing_m', st.get('post_spacing_m')), ('baluster_spacing_m', st.get('baluster_spacing_m')),
                     ('color_rgb', st.get('color_rgb'))):
            if not v:
                assumed.append(k)
        hidden_foot = any(1.5 <= n['spacing_m'] <= 4.0 for n in line.get('neighbours', []))
        bottom = BOTTOM_M if hidden_foot else max(BOTTOM_M, hts.get('bottom_m', BOTTOM_M))
        if hidden_foot:
            assumed.append('bottom_m (a barrier in front hides the foot)')
        mats = [_material(f'{line["id"]}_rail', st.get('color_rgb') or DEFAULTS['railing_color'], .4, .3)]
        mesh.tube(path, 0, path.length, 0.0, top, RAIL_R, 0)
        mesh.tube(path, 0, path.length, 0.0, bottom, RAIL_R * 0.7, 0)
        s = 0.0
        while s <= path.length:
            mesh.post(path, s, 0.0, 0.0, top + 0.06, POST_W / 2, 0, sides=8)
            s += post_sp
        s = bal / 2
        while s <= path.length:
            mesh.post(path, s, 0.0, bottom, top, BALUSTER_R, 0, sides=5)
            s += bal
    me = bpy.data.meshes.new(line['id'] + '_mesh')
    me.from_pydata(mesh.v, [], mesh.f)
    for m in mats:
        me.materials.append(m)
    for poly, mi in zip(me.polygons, mesh.m):
        poly.material_index = mi
    me.validate()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)  # the swept sections are built without a fixed winding
    bm.to_mesh(me)
    bm.free()
    me.update()
    ob = bpy.data.objects.new('Bridge_' + line['id'], me)
    collection.objects.link(ob)
    ob['static_id'] = 'Bridge_' + line['id']
    ob['bridge_line'] = line['id']
    ob['bridge_kind'] = line['kind']
    return ob, assumed


def apply(project, bridge_path):
    from hdd_runtime_environment import log
    p = Path(project)
    data = json.loads((p / bridge_path).read_text())
    collection = bpy.data.collections.get('Bridge_railings')
    if collection is None:
        collection = bpy.data.collections.new('Bridge_railings')
        bpy.context.scene.collection.children.link(collection)
    made = []
    for line in data['lines']:
        if not line.get('build'):
            continue
        ob, assumed = build_line(line, collection)
        made.append({'line': line['id'], 'kind': line['kind'], 'object': ob.name, 'polygons': len(ob.data.polygons),
                     'length_m': line.get('length_m'), 'assumed': assumed})
    result = {'bridge': bridge_path, 'objects': made}
    log('bridge', 'applied', producer=__file__, result=result)
    return result
