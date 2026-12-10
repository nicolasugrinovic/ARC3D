"""The photos' sky as the background (feature sky_hdri: one HDRI for the whole drive, the background only):
configure_render_v006 as before, then the sky the cameras see is astra sky-hdri's panorama in place of astra sky's
painted gradient and clouds.

The panorama holds linear colour relative to the lit road (the median over the drive); it is shown at the lit road's
rendered radiance (v006's seen-sky strength over v005's colour scale), so under v006's exposure, which renders the lit
road at its albedo, a sky pixel renders at its photo's ratio to the road, as in the photos. Every other ray (what lights
the scene) keeps astra sky's measured light: colours and exposure do not move.
"""
import json
import pathlib

import configure_render_v006


def environment(world, hdri_path, strength):
    """Cameras see the panorama at `strength` (the world's camera-ray Background, as configure_render_v005 made it)."""
    import bpy
    nodes, links = world.node_tree.nodes, world.node_tree.links
    mix = next(n for n in nodes if n.type == 'MIX_SHADER')
    seen = mix.inputs[2].links[0].from_node
    env = nodes.new('ShaderNodeTexEnvironment')
    env.image = bpy.data.images.load(str(hdri_path), check_existing=True)
    env.projection = 'EQUIRECTANGULAR'
    links.new(env.outputs['Color'], seen.inputs['Color'])
    seen.inputs['Strength'].default_value = strength
    return seen


def apply(project, preview=False, building_inventory='derived/buildings/building_inventory_v006.json', sun=None, sky=None,
          view='standard', visibility=configure_render_v006.SKY_VISIBILITY, exposure_offset=0.0, profile_lighting=True,
          sky_hdri=None):
    import bpy
    from hdd_runtime_environment import log
    info = configure_render_v006.apply(project, preview, building_inventory, sun=sun, sky=sky, view=view, visibility=visibility,
                                       exposure_offset=exposure_offset, profile_lighting=profile_lighting)
    if not sky_hdri:
        return info
    if not sky:
        raise ValueError('sky_hdri needs the recipe\'s sky (astra sky): the panorama replaces the sky it paints for the cameras')
    p = pathlib.Path(project)
    scene = bpy.context.scene
    scale = json.loads(scene['daylight'])['colour_scale']
    report = json.loads((p / sky_hdri).read_text())
    mix = next(n for n in scene.world.node_tree.nodes if n.type == 'MIX_SHADER')
    road = mix.inputs[2].links[0].from_node.inputs['Strength'].default_value / scale
    environment(scene.world, p / report['hdri'], road)
    info.update(sky_hdri=sky_hdri, hdri=report['hdri'], seen_sky_strength=round(road, 5), sky_hdri_photos=report.get('photos'))
    scene['neutral_light'] = json.dumps(info)
    log('render', 'sky_hdri_applied', producer=__file__, sky_hdri=sky_hdri, hdri=report['hdri'], seen_sky_strength=round(road, 5))
    return info
