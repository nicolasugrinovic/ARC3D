"""Far context with textures (feature far_textures): apply_far_context_v001's blocks, with the textures astra skyline
wrote (toolkit/far_textures.py) in place of the flat colours.

    {"blocks": [{..., "facade": {"png", ...}, "uv": [[u, v], ...],
                 "faces": [{"face": i, "png" | "srgb", "uv": {"vertex": [u, v]}, "source"}, ...]}]}

Faces as v001 builds them: 0 the front (the outline), 1 the back, 2 + k the side between outline vertices k and k + 1.
The front takes its photo's facade pixels (`facade.photo_png`, the measured facade where something nearer covered
them; else the measured facade) through its `uv` (its photo box; transparent where its cut-out is black); a face with a photo texture takes it through its corner uv; the back and any face without its own texture
take the front's facade (the back through the front's uv, vertex for vertex), a face with `srgb` that colour. Textures
hold the photo's exposure (sRGB): the shader multiplies them by 2^-exposure_offset (the recipe's), so that they render as
the photos, as a patch colour does (astra colors --patch). A block without textures is built as in v001.
"""
import json
from pathlib import Path

import bpy

import apply_far_context_v001 as v001
import buildings_apply_v001 as base


def _srgb_to_linear(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def texture_material(name, png, gain, cutout=None):
    """An image texture (sRGB, packed) times `gain`; alpha from a cut-out mask (non-colour) when given."""
    mat = base.simple_material(name, (0.5, 0.5, 0.5), .8)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bs = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nodes.new('ShaderNodeTexImage')
    im = bpy.data.images.load(str(png), check_existing=True)
    im.colorspace_settings.name = 'sRGB'
    im.pack()
    tex.image = im
    tex.extension = 'EXTEND'
    mul = nodes.new('ShaderNodeMixRGB')
    mul.blend_type = 'MULTIPLY'
    mul.inputs['Fac'].default_value = 1.0
    mul.inputs['Color2'].default_value = (gain, gain, gain, 1.0)
    links.new(tex.outputs['Color'], mul.inputs['Color1'])
    links.new(mul.outputs['Color'], bs.inputs['Base Color'])
    if cutout:
        cut = nodes.new('ShaderNodeTexImage')
        cm = bpy.data.images.load(str(cutout), check_existing=True)
        cm.colorspace_settings.name = 'Non-Color'
        cm.pack()
        cut.image = cm
        cut.extension = 'CLIP'  # both images read the block's one uv layer
        links.new(cut.outputs['Color'], bs.inputs['Alpha'])
        for attr, value in (('surface_render_method', 'DITHERED'), ('blend_method', 'CLIP')):
            try:
                setattr(mat, attr, value)
            except (AttributeError, TypeError):
                pass
    return mat


def make_block(spec, collection, project, gain):
    faces_spec = {f['face']: f for f in spec.get('faces', [])}
    facade = (spec.get('facade') or {}).get('png')
    if not (facade and spec.get('uv')):
        return v001.make_block(spec, collection, project)
    project = Path(project)
    ob = v001.make_block(dict(spec, cutout=None), collection, project)  # the solid, as v001 (faces in its order)
    mesh = ob.data
    n = len(spec['outline_world'])
    uv = mesh.uv_layers.get('front') or mesh.uv_layers.new(name='front')
    mesh.materials.clear()
    cut = project / spec['cutout'] if spec.get('cutout') and (project / spec['cutout']).is_file() else None
    mats = {'facade': 0}
    photo = (spec.get('facade') or {}).get('photo_png')
    front_png = project / photo if photo and (project / photo).is_file() else project / facade
    mesh.materials.append(texture_material(spec['id'] + '_facade', front_png, gain, cut))
    back_mat = texture_material(spec['id'] + '_facade_back', project / facade, gain)
    mesh.materials.append(back_mat)
    mats['back'] = 1
    front_uv = spec['uv']
    for i, poly in enumerate(mesh.polygons):
        f = faces_spec.get(i)
        if i == 0:
            poly.material_index = 0
            for li in poly.loop_indices:
                uv.data[li].uv = front_uv[mesh.loops[li].vertex_index]
            continue
        if f and f.get('png') and f.get('uv') and (project / f['png']).is_file() and f['png'] != facade:
            mesh.materials.append(texture_material(f'{spec["id"]}_face{i}', project / f['png'], gain))
            poly.material_index = len(mesh.materials) - 1
            for li in poly.loop_indices:
                uv.data[li].uv = f['uv'][str(mesh.loops[li].vertex_index)]
        elif f and f.get('srgb'):
            c = [_srgb_to_linear(v) * gain for v in f['srgb']]
            mesh.materials.append(base.simple_material(f'{spec["id"]}_face{i}', c, .8))
            poly.material_index = len(mesh.materials) - 1
        else:  # the front's facade: the back vertex for vertex, a side across its corners
            poly.material_index = mats['back']
            vs = [mesh.loops[li].vertex_index for li in poly.loop_indices]
            if i == 1:
                for li in poly.loop_indices:
                    uv.data[li].uv = front_uv[mesh.loops[li].vertex_index - n]
            else:
                for li, c in zip(poly.loop_indices, ((0, 0), (1, 0), (1, 1), (0, 1))[:len(vs)]):
                    uv.data[li].uv = c
    mesh.update()
    ob['textured'] = True
    ob['cutout'] = bool(cut)
    return ob


def apply(project, spec_path, exposure_offset=0.0):
    from hdd_runtime_environment import log
    data = json.loads((Path(project) / spec_path).read_text())
    collection = bpy.data.collections.get('Far_context')
    if collection is None:
        collection = bpy.data.collections.new('Far_context')
        bpy.context.scene.collection.children.link(collection)
    gain = 2.0 ** -float(exposure_offset or 0.0)
    objs = [make_block(b, collection, project, gain) for b in data['blocks']]
    result = {'far_context': spec_path, 'blocks': len(objs), 'textured': sum(bool(o.get('textured')) for o in objs),
              'cutouts': sum(bool(o.get('cutout')) for o in objs), 'exposure_offset': exposure_offset, 'objects': [o.name for o in objs]}
    log('far_context', 'applied', producer=__file__, result=result)
    return result
