"""Daylight measured from the data: configure_render_v004 as before, then
  sun  (astra sun, feature measured_sun): the sun lamp turned to the sun's direction at the scene's place and time, with
       the energy, disc angle and sky lighting strength that the photos' shadow contrast gives;
  sky  (astra sky, feature measured_sky): the sky the cameras see is painted from the photos' sky statistics, a gradient
       by elevation and procedural clouds at the measured cover and colour, as bright against the lit road as in the
       photos; what lights the scene is that sky's average colour at the lighting strength. No photo pixels.
Either may be None: that part stays as configure_render_v004 set it (scene-0103's default daylight).
"""
import json
import math
import pathlib

import configure_render_v004

SKY_VISIBILITY = 0.6  # as toolkit/sun.py
NOISE_SD = 0.1        # spread of the noise texture's value, for the cloud threshold at a given cover
DISPLAY_GAIN = 1.58   # AgX compresses bright values: the sky needs this much more radiance than its photo ratio to the
                      # lit road to show that ratio on screen (measured on nuScenes previews)
ROAD = 'Road weathered aggregate'
TILE_LABEL = 'Original generated tile; no source photo'


def _inv_norm(p):
    """Inverse standard normal CDF (bisection on erf)."""
    lo, hi = -6.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def road_albedo(default=0.12):
    """Mean linear luminance of the asphalt tile (the road's albedo in the render)."""
    import bpy
    m = bpy.data.materials.get(ROAD)
    img = next((n.image for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.label == TILE_LABEL and n.image), None) if m and m.use_nodes else None
    if img is None or not img.size[0]:
        return default
    px = list(img.pixels)
    n = len(px) // 4
    lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4  # noqa: E731
    step = max(1, n // 20000)
    vals = [0.2126 * lin(px[4 * i]) + 0.7152 * lin(px[4 * i + 1]) + 0.0722 * lin(px[4 * i + 2]) for i in range(0, n, step)]
    return sum(vals) / len(vals)


def _paint_sky(world, sky, light_strength, road_radiance):
    """World nodes: cameras see the measured sky; every other ray the sky's mean colour at light_strength."""
    nodes, links = world.node_tree.nodes, world.node_tree.links
    nodes.clear()
    out = nodes.new('ShaderNodeOutputWorld')
    coord = nodes.new('ShaderNodeTexCoord')
    sep = nodes.new('ShaderNodeSeparateXYZ')
    links.new(coord.outputs['Generated'], sep.inputs['Vector'])
    bands = sky['bands']
    colours = [b['blue_rgb'] or b['sky_rgb'] for b in bands]
    for i in range(len(colours)):  # a band without blue sky takes its neighbour's colour
        if colours[i] is None:
            colours[i] = next((c for c in colours[i::-1] + colours[i:] if c), [2.0, 2.2, 2.5])
    cloud = sky['cloud_rgb'] or [max(c) for c in [colours[-1]]] * 3
    scale = max(max(c) for c in colours + [cloud])
    ramp = nodes.new('ShaderNodeValToRGB')
    while len(ramp.color_ramp.elements) < len(bands):
        ramp.color_ramp.elements.new(0.5)
    for e, b, c in zip(ramp.color_ramp.elements, bands, colours):
        e.position = math.sin(math.radians(sum(b['deg']) / 2))
        e.color = (*[x / scale for x in c], 1)
    links.new(sep.outputs['Z'], ramp.inputs['Fac'])
    noise = nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value, noise.inputs['Detail'].default_value, noise.inputs['Roughness'].default_value = 3.0, 6.0, 0.6
    links.new(coord.outputs['Generated'], noise.inputs['Vector'])
    cover = min(max(sky['cloud_cover'], 0.0), 1.0)
    t = 0.5 + NOISE_SD * _inv_norm(1 - min(max(cover, 0.01), 0.99))
    mask = nodes.new('ShaderNodeValToRGB')
    mask.color_ramp.elements[0].position, mask.color_ramp.elements[1].position = t - 0.04, t + 0.04
    links.new(noise.outputs['Fac'], mask.inputs['Fac'])
    clouds = nodes.new('ShaderNodeRGB')
    clouds.outputs['Color'].default_value = (*[x / scale for x in cloud], 1)
    mix = nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    links.new(mask.outputs['Color'], mix.inputs['Factor'])
    links.new(ramp.outputs['Color'], mix.inputs['A'])
    links.new(clouds.outputs['Color'], mix.inputs['B'])
    seen = nodes.new('ShaderNodeBackground')
    seen.inputs['Strength'].default_value = scale * road_radiance * DISPLAY_GAIN
    links.new(mix.outputs['Result'], seen.inputs['Color'])
    mean = [(1 - cover) * sum(c[i] for c in colours) / len(colours) + cover * cloud[i] for i in range(3)]
    lum = 0.2126 * mean[0] + 0.7152 * mean[1] + 0.0722 * mean[2]
    lighting = nodes.new('ShaderNodeBackground')
    lighting.inputs['Color'].default_value = (*[x / lum for x in mean], 1)
    lighting.inputs['Strength'].default_value = light_strength
    path = nodes.new('ShaderNodeLightPath')
    both = nodes.new('ShaderNodeMixShader')
    links.new(path.outputs['Is Camera Ray'], both.inputs['Fac'])
    links.new(lighting.outputs['Background'], both.inputs[1])
    links.new(seen.outputs['Background'], both.inputs[2])
    links.new(both.outputs['Shader'], out.inputs['Surface'])
    return {'cloud_threshold': round(t, 4), 'camera_strength': round(scale * road_radiance * DISPLAY_GAIN, 4),
            'colour_scale': round(scale, 4)}


def apply(project, preview=False, building_inventory='derived/buildings/building_inventory_v006.json', sun=None, sky=None):
    import bpy
    from mathutils import Vector
    from hdd_runtime_environment import log
    configure_render_v004.apply(project, preview, building_inventory)
    p = pathlib.Path(project)
    scene = bpy.context.scene
    lamp = next(o for o in scene.objects if o.type == 'LIGHT' and o.data.type == 'SUN')
    bg = next((n for n in scene.world.node_tree.nodes if n.type == 'BACKGROUND'), None)
    ramp = next((n for n in scene.world.node_tree.nodes if n.type == 'VALTORGB'), None)
    default_colour = (sum(sum(e.color[:3]) / 3 for e in ramp.color_ramp.elements) / len(ramp.color_ramp.elements)) if ramp else 1.0
    info = {}
    if sun:
        s = json.loads((p / sun).read_text())
        lamp.rotation_euler = Vector(s['direction_to_sun_world']).to_track_quat('Z', 'Y').to_euler()
        lamp.data.energy, lamp.data.angle = s['sun_energy'], s['sun_angle_rad']
        lamp['evidence'] = f'astra sun {sun}: azimuth {s["solar_azimuth_deg"]}, elevation {s["solar_elevation_deg"]} degrees'
        radiance, energy, up = s['world_strength'], s['sun_energy'], math.sin(math.radians(s['solar_elevation_deg']))
        if bg is not None:  # the sky's radiance (its colours average default_colour) as astra sun computed it
            bg.inputs['Strength'].default_value = radiance / max(default_colour, 1e-3)
        info.update(sun=sun, sun_energy=energy, world_radiance=radiance)
    else:
        radiance = (bg.inputs['Strength'].default_value if bg else 1.0) * default_colour
        energy, up = lamp.data.energy, max((lamp.matrix_world.to_3x3() @ Vector((0, 0, 1))).z, 0.05)
    if sky:
        k = json.loads((p / sky).read_text())
        road = road_albedo() * (energy * up + math.pi * radiance * SKY_VISIBILITY) / math.pi
        scene.world.name = 'Measured sky'
        info.update(sky=sky, **_paint_sky(scene.world, k, radiance, road))
    scene['daylight'] = json.dumps(info)
    log('render', 'measured_daylight_applied', producer=__file__, **info)
