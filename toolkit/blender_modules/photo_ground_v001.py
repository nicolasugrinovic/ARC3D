"""The ground from the photos (feature photo_ground).

Runs after the road's colour and the ground labels (apply_surface_tiles_v006, apply_road_variation_v001,
ground_labels_v001), before the render settings, in every build of a version with the feature.

1. Export (every build): the ground the build made, the faces facing up (n_z >= MIN_NZ) of the ground objects (the
   street's support roots, GROUND_ROOTS, with their children, and every other top-level mesh named as ground,
   GROUND_WORDS; the painted strips are paint, not ground), in world coordinates, as triangles:
   outputs/validation/ground_surface_<build version>.npz (vertices, triangles, the object of each, the ground's hash,
   the street spec it was built from).
   astra ground-texture projects the photos onto exactly this surface.
2. Texture (the recipe's `ground_texture`, astra ground-texture's manifest): refused unless it was made on this ground
   (the same hash): a changed curb or sidewalk needs a new texture. The ground objects are cut along the texture's tile
   lines; each face facing up in a tile the photos cover, lying on the tile's surface (within Z_TOLERANCE_M of its
   heights: a block's top is not ground), takes a copy of its own material with the tile mixed into the base colour by
   the tile's alpha (the photos' albedo where they saw the ground, the material where not), diffuse there (the photos
   hold the sheen), the tile read through its own UV map (world x, y in the tile; the existing UV maps stay the ones the
   render uses). The painted strips (PAINT_ROOTS) lose the faces over ground the photos saw (the
   photos' paint there; the strips beyond, and where the texture is only filled, as under parked cars).
Writes the scene's `photo_ground_report`.
"""
import hashlib
import json
import os
import pathlib
import re

GROUND_ROOTS = ('Metric_ground_and_road', 'Sidewalk_left', 'Sidewalk_right', 'Measured_pedestrian_plaza_support',
                'Mainland_LiDAR_ground')
PAINT_ROOTS = ('Road_markings',)
GROUND_WORDS = ('road', 'pavement', 'sidewalk', 'crosswalk', 'terrain', 'ground', 'plaza', 'median', 'curb', 'kerb',
                'asphalt', 'lawn', 'grass')
NOT_GROUND_WORDS = ('marking', 'markings', 'paint', 'walls', 'wall', 'sign', 'label', 'text')
MIN_NZ = 0.7             # a face this close to level is ground the photos see from above
Z_TOLERANCE_M = 0.08     # a face this close to the texture's surface takes the photos
UV_NAME = 'Photo_ground_UV'


def _named(name, words):
    text = re.sub(r'[^a-z]+', '_', name.lower())
    return any(re.search(rf'(^|_){w}s?(_|$)', text) for w in words)


def ground_objects():
    """The mesh objects of the ground, by name, in a fixed order."""
    import bpy
    out = {}
    for name in GROUND_ROOTS:
        root = bpy.data.objects.get(name)
        if root:
            for o in [root, *root.children_recursive]:
                if o.type == 'MESH':
                    out[o.name] = o
    paint = {o.name for r in PAINT_ROOTS if bpy.data.objects.get(r) for o in [bpy.data.objects[r], *bpy.data.objects[r].children_recursive]}
    for o in bpy.context.scene.objects:
        if (o.parent is None and o.type == 'MESH' and o.name not in out and o.name not in paint and _named(o.name, GROUND_WORDS)
                and not _named(o.name, NOT_GROUND_WORDS) and not any(k in o for k in ('instance_token', 'building_id', 'far_context_id'))):
            out[o.name] = o
    return [out[k] for k in sorted(out)]


def ground_triangles(objects):
    """(vertices (n, 3) world, triangles (m, 3), object index (m,)) of the faces facing up, from the evaluated meshes."""
    import bpy
    import numpy as np
    deps = bpy.context.evaluated_depsgraph_get()
    V, T, O = [], [], []
    base = 0
    for k, ob in enumerate(objects):
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        try:
            M = np.array(ob.matrix_world, float)
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get('co', co)
            co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            tris = []
            for p in me.polygons:
                vs = list(p.vertices)
                if len(vs) < 3:
                    continue
                a, b, c = co[vs[0]], co[vs[1]], co[vs[2]]
                n = np.cross(co[vs[1]] - a, co[vs[-1]] - a) if len(vs) > 3 else np.cross(b - a, c - a)
                ln = np.linalg.norm(n)
                if ln < 1e-12 or n[2] / ln < MIN_NZ:
                    continue
                tris += [(vs[0], vs[i], vs[i + 1]) for i in range(1, len(vs) - 1)]
            if tris:
                used = np.unique(np.array(tris).ravel())
                remap = np.full(len(co), -1)
                remap[used] = np.arange(len(used)) + base
                V.append(co[used])
                T.append(remap[np.array(tris)])
                O.append(np.full(len(tris), k))
                base += len(used)
        finally:
            ev.to_mesh_clear()
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, int)
    return np.concatenate(V), np.concatenate(T), np.concatenate(O)


def ground_hash(names, V, T, O):
    """The ground's identity: its objects' names and their faces' corners to the millimetre."""
    import numpy as np
    h = hashlib.sha256()
    h.update('\n'.join(names).encode())
    h.update(np.round(V, 3).astype(np.float64).tobytes())
    h.update(np.asarray(T, np.int64).tobytes())
    h.update(np.asarray(O, np.int64).tobytes())
    return h.hexdigest()[:20]


def export(project, objects=None, street=None):
    import numpy as np
    from hdd_runtime_environment import log
    p = pathlib.Path(project)
    objects = objects if objects is not None else ground_objects()
    names = [o.name for o in objects]
    V, T, O = ground_triangles(objects)
    gh = ground_hash(names, V, T, O)
    version = os.environ.get('ASTRA_BUILD_VERSION', 'build')
    out = p / 'outputs' / 'validation' / f'ground_surface_{version}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, vertices=V, triangles=T.astype(np.int32), tri_object=O.astype(np.int32),
                        object_names=np.array(names), ground_hash=np.array(gh), build_version=np.array(version),
                        street_spec=np.array(street or ''))
    log('materials', 'ground_surface_exported', producer=__file__, out=str(out.relative_to(p)), objects=len(names),
        triangles=int(len(T)), ground_hash=gh)
    return out, gh, names


def _cut(ob, xs, ys):
    """Cut the object's mesh along the world lines x = xs[i] and y = ys[j] (faces split, loop data interpolated)."""
    import bmesh
    from mathutils import Vector
    me = ob.data
    if me.users > 1:
        ob.data = me = me.copy()
    M, Mi = ob.matrix_world, ob.matrix_world.inverted()
    R = M.to_3x3().transposed()
    bm = bmesh.new()
    bm.from_mesh(me)
    for axis, vals in ((0, xs), (1, ys)):
        n_world = Vector((1.0, 0.0, 0.0)) if axis == 0 else Vector((0.0, 1.0, 0.0))
        no = (R @ n_world).normalized()
        for v in vals:
            co = Mi @ (n_world * v)
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=no, dist=1e-5)
    bm.to_mesh(me)
    bm.free()
    me.update()


def _photo_material(orig, tile_key, image, alpha_name='Alpha'):
    """A copy of `orig` with the tile mixed into its base colour by the tile's alpha (diffuse where the photos cover)."""
    import bpy
    name = f'{orig.name if orig else "Ground"}__photo_{tile_key}'
    m = bpy.data.materials.get(name)
    if m:
        return m
    if orig is None:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
    else:
        m = orig.copy()
        m.name = name
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
        out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'), None) or nt.nodes.new('ShaderNodeOutputMaterial')
        nt.links.new(bsdf.outputs[0], out.inputs['Surface'])
    uvn = nt.nodes.new('ShaderNodeUVMap')
    uvn.uv_map = UV_NAME
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = image
    tex.extension = 'EXTEND'
    tex.interpolation = 'Linear'
    nt.links.new(uvn.outputs['UV'], tex.inputs['Vector'])

    def mix_into(socket_name, value_b=None, rgba=False):
        sock = bsdf.inputs.get(socket_name)
        if sock is None:
            return
        mix = nt.nodes.new('ShaderNodeMix')
        mix.data_type = 'RGBA' if rgba else 'FLOAT'
        on = lambda socks, name: next(s for s in socks if s.name == name and s.enabled)
        a_in, b_in, out = on(mix.inputs, 'A'), on(mix.inputs, 'B'), on(mix.outputs, 'Result')
        nt.links.new(tex.outputs[alpha_name], on(mix.inputs, 'Factor'))
        if sock.is_linked:
            nt.links.new(sock.links[0].from_socket, a_in)
        else:
            a_in.default_value = sock.default_value
        if rgba:
            nt.links.new(tex.outputs['Color'], b_in)
        else:
            b_in.default_value = value_b
        nt.links.new(out, sock)

    mix_into('Base Color', rgba=True)
    mix_into('Roughness', 1.0)
    mix_into('Specular IOR Level', 0.0)
    mix_into('Metallic', 0.0)
    m['photo_ground_tile'] = tile_key
    return m


def apply(project, manifest=None, street=None):
    import bpy
    import numpy as np
    from hdd_runtime_environment import log
    p = pathlib.Path(project)
    objects = ground_objects()
    out, gh, names = export(p, objects, street)
    report = {'producer': __file__, 'ground_surface': str(out.relative_to(p)), 'ground_hash': gh, 'objects': names, 'texture': manifest}
    if not manifest:
        bpy.context.scene['photo_ground_report'] = json.dumps(report)
        return report
    man = json.loads((p / manifest).read_text())
    if man.get('ground_hash') != gh:
        raise RuntimeError(f'ground_texture {manifest} was made on another ground ({man.get("ground_surface")}, hash '
                           f'{man.get("ground_hash")}); this build\'s ground is {report["ground_surface"]} (hash {gh}): make a new '
                           f'one with astra ground-texture --ground {report["ground_surface"]}')
    T, (x0, y0), tex_dir = float(man['tile_m']), man['origin_xy'], p / man['tile_dir']
    tiles = {(t['i'], t['j']): t for t in man['tiles']}
    if not tiles:
        report['textured_faces'] = 0
        bpy.context.scene['photo_ground_report'] = json.dumps(report)
        return report
    I = [k[0] for k in tiles]
    J = [k[1] for k in tiles]
    xs = [x0 + T * i for i in range(min(I), max(I) + 2)]
    ys = [y0 + T * j for j in range(min(J), max(J) + 2)]
    data = {}

    def tile_data(key):
        if key not in data:
            t = tiles[key]
            arr = np.load(tex_dir / t['grid'])
            img = bpy.data.images.load(str(tex_dir / t['image']), check_existing=True)
            img.colorspace_settings.name = 'sRGB'
            img.alpha_mode = 'STRAIGHT'
            img.pack()
            seen = arr['seen'].astype(np.float64) / 255.0 if 'seen' in arr.files else arr['alpha'].astype(np.float64) / 255.0
            data[key] = (arr['z'].astype(np.float64), arr['alpha'].astype(np.float64) / 255.0, int(arr['reduce']), img, seen)
        return data[key]

    def lookup(key, x, y, seen=False):
        z, a, red, _, s = tile_data(key)
        n = z.shape[0]
        u = np.clip(((x - (x0 + T * key[0])) / T * n).astype(int), 0, n - 1)
        v = np.clip(((y - (y0 + T * key[1])) / T * n).astype(int), 0, n - 1)
        return z[v, u], (s if seen else a)[v, u]

    textured, per_material, cut = 0, {}, []
    for ob in objects:
        Mw = np.array(ob.matrix_world, float)
        co = np.array([v.co for v in ob.data.vertices], float) @ Mw[:3, :3].T + Mw[:3, 3] if len(ob.data.vertices) else np.zeros((0, 3))
        if not len(co):
            continue
        lo, hi = co.min(0), co.max(0)
        cx = [x for x in xs if lo[0] < x < hi[0]]
        cy = [y for y in ys if lo[1] < y < hi[1]]
        if cx or cy:
            _cut(ob, cx, cy)
            cut.append(ob.name)
        me = ob.data
        nv = len(me.vertices)
        co = np.empty(nv * 3)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3) @ Mw[:3, :3].T + Mw[:3, 3]
        uv = me.uv_layers.get(UV_NAME)
        if uv is None:
            keep = me.uv_layers.active_index
            render = next((i for i, l in enumerate(me.uv_layers) if l.active_render), None)
            uv = me.uv_layers.new(name=UV_NAME)
            if keep >= 0:
                me.uv_layers.active_index = keep
            if render is not None:
                me.uv_layers[render].active_render = True
        uvd = uv.data
        slots = {}
        for poly in me.polygons:
            idx = list(poly.vertices)
            pts = co[idx]
            n = np.cross(pts[1] - pts[0], pts[-1] - pts[0])
            ln = np.linalg.norm(n)
            if ln < 1e-12 or n[2] / ln < MIN_NZ:
                continue
            c = pts.mean(0)
            key = (int(np.floor((c[0] - x0) / T)), int(np.floor((c[1] - y0) / T)))
            if key not in tiles:
                continue
            zt, at = lookup(key, pts[:, 0], pts[:, 1])
            if not np.isfinite(zt).any() or np.nanmax(at) <= 0 or np.nanmedian(np.abs(pts[:, 2] - zt)) > Z_TOLERANCE_M:
                continue
            orig = me.materials[poly.material_index] if len(me.materials) else None
            sk = (orig.name if orig else None, key)
            if sk not in slots:
                mat = _photo_material(orig, f'{key[0]}_{key[1]}', tile_data(key)[3])
                me.materials.append(mat)
                slots[sk] = len(me.materials) - 1
                per_material[mat.name] = 0
            poly.material_index = slots[sk]
            per_material[me.materials[slots[sk]].name] += 1
            for li in poly.loop_indices:
                w = co[me.loops[li].vertex_index]
                uvd[li].uv = ((w[0] - (x0 + T * key[0])) / T, (w[1] - (y0 + T * key[1])) / T)
            textured += 1
        me.update()
    # the painted strips give way to the photos' paint where the photos cover the road
    removed = 0
    import bmesh
    for r in PAINT_ROOTS:
        root = bpy.data.objects.get(r)
        for ob in ([root, *root.children_recursive] if root else []):
            if ob.type != 'MESH':
                continue
            Mw = np.array(ob.matrix_world, float)
            bm = bmesh.new()
            bm.from_mesh(ob.data)
            drop = []
            for f in bm.faces:
                c = np.array(f.calc_center_median(), float) @ Mw[:3, :3].T + Mw[:3, 3]
                key = (int(np.floor((c[0] - x0) / T)), int(np.floor((c[1] - y0) / T)))
                if key in tiles and lookup(key, np.array([c[0]]), np.array([c[1]]), seen=True)[1][0] >= 0.5:
                    drop.append(f)
            if drop:
                bmesh.ops.delete(bm, geom=drop, context='FACES')
                bm.to_mesh(ob.data)
                removed += len(drop)
            bm.free()
    report.update(textured_faces=textured, materials=per_material, cut_objects=cut, tiles=len(data), paint_faces_removed=removed,
                  texture_ground=man.get('ground_surface'))
    bpy.context.scene['photo_ground_report'] = json.dumps(report)
    log('materials', 'photo_ground_applied', producer=__file__, texture=manifest, textured_faces=textured, tiles=len(data),
        paint_faces_removed=removed, ground_hash=gh)
    return report
