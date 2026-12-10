"""The road's colour measured from the photos on the asphalt (feature measured_asphalt). Runs after
apply_surface_tiles_v006: the asphalt material's base colour (the tile) is multiplied by the variation map astra
textures wrote (`asphalt.variation` of the tile manifest: a low-pass of the photos' road colour against its mean, times
the tile-to-road chroma shift), sampled at each point's world x, y. Without a variation in the manifest nothing
changes."""
import json
import pathlib

ROAD = 'Road weathered aggregate'
LABEL = 'Measured road colour variation; low-pass of the photos, not their pixels'


def apply(project, manifest):
    import bpy
    from hdd_runtime_environment import log
    p = pathlib.Path(project)
    var = json.loads((p / manifest).read_text()).get('asphalt', {}).get('variation')
    m = bpy.data.materials.get(ROAD)
    if not var or not m or not m.use_nodes:
        log('materials', 'road_variation_skipped', producer=__file__, reason='no variation in the manifest' if not var else 'no road material')
        return
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bsdf = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    base = bsdf.inputs['Base Color']
    source = base.links[0].from_socket if base.links else None
    xmin, ymin, xmax, ymax = var['bounds_xy']
    geo = nodes.new('ShaderNodeNewGeometry')
    mapping = nodes.new('ShaderNodeMapping')
    mapping.inputs['Location'].default_value = (-xmin / (xmax - xmin), -ymin / (ymax - ymin), 0)
    mapping.inputs['Scale'].default_value = (1 / (xmax - xmin), 1 / (ymax - ymin), 1)
    links.new(geo.outputs['Position'], mapping.inputs['Vector'])
    tex = nodes.new('ShaderNodeTexImage')
    tex.label = LABEL
    tex.image = bpy.data.images.load(str(p / var['file']), check_existing=True)
    tex.image.colorspace_settings.name = 'Non-Color'
    tex.extension = 'EXTEND'
    links.new(mapping.outputs['Vector'], tex.inputs['Vector'])
    double = nodes.new('ShaderNodeVectorMath')
    double.operation = 'SCALE'
    double.inputs['Scale'].default_value = var['encoding_scale']
    links.new(tex.outputs['Color'], double.inputs[0])
    mix = nodes.new('ShaderNodeMix')
    mix.data_type, mix.blend_type = 'RGBA', 'MULTIPLY'
    mix.inputs['Factor'].default_value = 1.0
    if source is not None:
        links.new(source, mix.inputs['A'])
    else:
        mix.inputs['A'].default_value = tuple(base.default_value)
    links.new(double.outputs['Vector'], mix.inputs['B'])
    links.new(mix.outputs['Result'], base)
    log('materials', 'road_variation_applied', producer=__file__, map=var['file'], bounds_xy=var['bounds_xy'], cell_m=var['cell_m'])
