"""Vehicles as agents_apply_v022, plus baked textures (feature vehicle_texture_bake). A metric mesh whose npz carries
`uv` and `texture` (astra vehicle-mesh with the feature) gets a UV layer and a material of its own: base colour = the
baked texture times the vertex colour, which is set to white (glTF's convention, so the GLB keeps both and the GLB
review still finds the vertex colours)."""
import json
import pathlib

import numpy as np

from agents_apply_v022 import apply as apply_v022

LABEL = 'Baked SAM3D vehicle colour; from its asset, not a photo'


def baked_material(name, image_path):
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bsdf = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs['Metallic'].default_value = .25
    bsdf.inputs['Roughness'].default_value = .38
    tex = nodes.new('ShaderNodeTexImage')
    tex.label = LABEL
    tex.image = bpy.data.images.load(str(image_path), check_existing=True)
    col = nodes.new('ShaderNodeAttribute')
    col.attribute_name = 'Col'
    mix = nodes.new('ShaderNodeMix')
    mix.data_type, mix.blend_type = 'RGBA', 'MULTIPLY'
    mix.inputs['Factor'].default_value = 1.0
    links.new(tex.outputs['Color'], mix.inputs['A'])
    links.new(col.outputs['Color'], mix.inputs['B'])
    links.new(mix.outputs['Result'], bsdf.inputs['Base Color'])
    return m


def apply(project, spec_path='derived/agents/vehicle_specs_v022.json'):
    import bpy
    from hdd_runtime_environment import log
    p = pathlib.Path(project)
    made = apply_v022(project, spec_path)
    spec = json.loads((p / spec_path).read_text())
    textured = []
    for item in spec['vehicles']:
        if not item.get('metric_mesh_path'):
            continue
        data = np.load(p / item['metric_mesh_path'])
        if 'uv' not in data.files:
            continue
        mesh = bpy.data.objects[item['object_name']].data
        loops = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get('vertex_index', loops)
        mesh.uv_layers.new(name='UVMap').data.foreach_set('uv', data['uv'][loops].ravel())
        mesh.color_attributes['Col'].data.foreach_set('color_srgb', np.ones(len(mesh.vertices) * 4, np.float32))
        mesh.materials.clear()
        mesh.materials.append(baked_material(item['object_name'] + ' baked colour', p / str(data['texture'])))
        textured.append(item['object_name'])
    log('agents', 'baked_vehicle_textures_applied', producer=__file__, spec=spec_path, textured=len(textured))
    return made
