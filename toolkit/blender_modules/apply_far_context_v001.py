"""Far context (feature far_context): the blocks `astra skyline` writes with the feature on
(toolkit/far_context.py), built as prisms.

    {"blocks": [{"id", "outline_world": [[x, y, z], ...], "normal_xy", "depth_m", "color", "side_color",
                 "cutout" (optional: a mask PNG, project-relative), "uv" (one [u, v] per outline vertex), ...}]}

Each block's front is its outline (world, local frame: a vertical plane facing the camera that measured it, down to the
ground, or hanging: a deck, what stands on one, a pier), extruded depth_m away from that camera (against normal_xy). The
front takes `color` (chosen from the photo's pixels; no photo on any surface), transparent where its `cutout` mask is
black (the photo sees sky through it; packed into the .blend); the back, sides and top `side_color`. Collection
Far_context; every object has building_id (the graders and astra skyline count it as a building) and far_context_id.
"""
import json
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

import buildings_apply_v001 as base


def cutout_material(name, color, path):
    """The front's colour, alpha from the cut-out mask (packed, non-colour data)."""
    mat = base.simple_material(name, color, .8)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bs = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nodes.new('ShaderNodeTexImage')
    im = bpy.data.images.load(str(path), check_existing=True)
    im.colorspace_settings.name = 'Non-Color'
    im.pack()
    tex.image = im
    tex.extension = 'CLIP'
    links.new(tex.outputs['Color'], bs.inputs['Alpha'])
    for attr, value in (('surface_render_method', 'DITHERED'), ('blend_method', 'CLIP')):
        try:
            setattr(mat, attr, value)
        except (AttributeError, TypeError):
            pass
    return mat


def make_block(spec, collection, project=None):
    front = [Vector(p) for p in spec['outline_world']]
    away = -Vector((spec['normal_xy'][0], spec['normal_xy'][1], 0.0)) * spec['depth_m']
    back = [p + away for p in front]
    n = len(front)
    faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))] + [[k, n + k, n + (k + 1) % n, (k + 1) % n] for k in range(n)]
    mesh = bpy.data.meshes.new(spec['id'] + '_mesh')
    mesh.from_pydata([tuple(p) for p in front + back], [], faces)
    cutout = bool(spec.get('cutout') and spec.get('uv') and project and (Path(project) / spec['cutout']).is_file())
    if cutout:
        uv = mesh.uv_layers.new(name='front')
        for k, loop in enumerate(mesh.polygons[0].loop_indices):
            uv.data[loop].uv = spec['uv'][mesh.loops[loop].vertex_index]
        mesh.materials.append(cutout_material(spec['id'] + '_front', spec['color'], Path(project) / spec['cutout']))
    else:
        mesh.materials.append(base.simple_material(spec['id'] + '_front', spec['color'], .8))
    mesh.materials.append(base.simple_material(spec['id'] + '_side', spec['side_color'], .8))
    for i, face in enumerate(mesh.polygons):
        face.material_index = 0 if i == 0 else 1
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.validate()
    mesh.update()
    ob = bpy.data.objects.new(spec['id'], mesh)
    collection.objects.link(ob)
    ob['building_id'] = spec['id']
    ob['far_context_id'] = spec['id']
    ob['far_context_kind'] = spec.get('kind', 'block')
    ob['cutout'] = cutout
    return ob


def apply(project, spec_path):
    from hdd_runtime_environment import log
    data = json.loads((Path(project) / spec_path).read_text())
    collection = bpy.data.collections.get('Far_context')
    if collection is None:
        collection = bpy.data.collections.new('Far_context')
        bpy.context.scene.collection.children.link(collection)
    objs = [make_block(b, collection, project) for b in data['blocks']]
    made = [o.name for o in objs]
    result = {'far_context': spec_path, 'blocks': len(made), 'cutouts': sum(bool(o['cutout']) for o in objs), 'objects': made}
    log('far_context', 'applied', producer=__file__, result=result)
    return result
