"""Neutral daylight at unity gain (feature neutral_light): configure_render_v005 as before (the measured sun and sky
when the recipe names them), then
  view      Standard, look None: the display is the sRGB of the linear render, no tone curve. AgX compresses bright
            values and pulls colours toward grey, and its default sky ramp is bluish: the road rendered blue-grey (b* -2
            where the photos are +3 to -1) and a warm facade kept 55 % of its chroma.
  exposure  so the lit open ground of a street (the sun on it plus the sky it sees, SKY_VISIBILITY) renders at its
            albedo: exposure = log2(pi / (E_sun * sin(elevation) + pi * L_sky * SKY_VISIBILITY)). A colour measured in
            the photos on a lit surface (in the reference camera's exposure: camera gains) then renders as itself.
  neutral   the light is white-balanced as the photos are: the sun white, the sky's lighting colour grey at its own
            luminance (the default ramp's elements each turned grey). The sky the cameras see keeps its measured colours.
  sky       seen at the photos' ratio to the lit road, without configure_render_v005's DISPLAY_GAIN (1.58), which only
            undid AgX's compression; and it lights the scene by elevation as astra sky measured it (an overcast sky is
            several times brighter overhead than at the horizon), extended to the zenith (CIE overcast, weighted by the
            cloud cover), so a street floor gets its real share of the light against an open bridge, not the uniform
            sky's.
  anchor    the street's share of that light: the levels above the elevation a uniform sky would leave SKY_VISIBILITY
            of the light (39 degrees), under the measured profile; `exposure_offset` adds a calibration (stops), e.g.
            astra colors' rendered lit road against the photos'.
What astra sun measures stays: the sun's direction and its energy against the sky (the lit/shadow road ratio); only the
overall scale moves, into the exposure. `view='agx'` keeps AgX with the exposure calibrated for mid-grey (not the
default).
"""
import json
import math

import configure_render_v005

SKY_VISIBILITY = configure_render_v005.SKY_VISIBILITY  # the share of the sky a street's open ground sees (assumed, as astra sun)
AGX_MID_GREY = 0.18                                     # AgX calibrated: this albedo shows as itself


def _luminance(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def neutral_exposure(sun_energy, sun_up, sky_radiance, visibility=SKY_VISIBILITY):
    """Exposure (stops) at which a lit horizontal surface of albedo a renders as a (Standard view)."""
    irradiance = sun_energy * max(sun_up, 0.0) + math.pi * sky_radiance * visibility
    return math.log2(math.pi / max(irradiance, 1e-6))


def sky_profile(sky):
    """[(z = sin elevation, relative radiance)] from astra sky's bands (their sky colour's luminance), extended to the
    zenith (CIE overcast (1 + 2 z) / 3, weighted by the cloud cover), scaled so the cosine-weighted mean is 1."""
    pts = [(math.sin(math.radians(sum(b['deg']) / 2)), _luminance(b['sky_rgb'])) for b in sky.get('bands', []) if b.get('sky_rgb')]
    if len(pts) < 2:
        return None
    cover = min(max(sky.get('cloud_cover', 0.5), 0.0), 1.0)
    z_last, l_last = pts[-1]
    zenith = l_last * (1 + cover * ((1 + 2.0) / (1 + 2 * z_last) - 1))
    pts = [(0.0, pts[0][1])] + pts + [(1.0, zenith)]
    zs = [i / 200 for i in range(201)]
    ls = [_lerp(pts, z) for z in zs]
    mean = 2 * sum(l * z for l, z in zip(ls, zs)) / len(zs)  # 2 * integral of L(z) z dz over [0, 1]
    return [(z, l / mean) for z, l in pts]


def _lerp(pts, z):
    for (z0, l0), (z1, l1) in zip(pts, pts[1:]):
        if z <= z1:
            return l0 + (l1 - l0) * (z - z0) / max(z1 - z0, 1e-9)
    return pts[-1][1]


def street_share(profile, visibility=SKY_VISIBILITY):
    """The share of the sky's light on level ground that comes from above the elevation where a uniform sky leaves
    `visibility` of it (sin = sqrt(1 - visibility)): what a street floor gets under this profile."""
    if not profile:
        return visibility
    zs = [i / 400 for i in range(401)]
    cut = math.sqrt(max(1 - visibility, 0.0))
    total = sum(_lerp(profile, z) * z for z in zs)
    return sum(_lerp(profile, z) * z for z in zs if z >= cut) / total


def _lighting(world, profile=None):
    """(background node that lights the scene, its radiance as luminance); neutralises its colour on the way."""
    nodes = world.node_tree.nodes
    path = next((n for n in nodes if n.type == 'LIGHT_PATH'), None)
    if path is not None:  # configure_render_v005's measured sky: camera rays see the sky, the others the lighting node
        mix = next(n for n in nodes if n.type == 'MIX_SHADER')
        bg = mix.inputs[1].links[0].from_node
        bg.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)  # its colour was the sky's mean, normalised to luminance 1
        if profile:  # grey, by elevation (Generated Z = sin elevation), cosine-weighted mean 1
            links = world.node_tree.links
            coord = nodes.new('ShaderNodeTexCoord')
            sep = nodes.new('ShaderNodeSeparateXYZ')
            links.new(coord.outputs['Generated'], sep.inputs['Vector'])
            ramp = nodes.new('ShaderNodeValToRGB')
            while len(ramp.color_ramp.elements) < len(profile):
                ramp.color_ramp.elements.new(0.5)
            for e, (z, l) in zip(ramp.color_ramp.elements, profile):
                e.position, e.color = z, (l, l, l, 1.0)
            links.new(sep.outputs['Z'], ramp.inputs['Fac'])
            links.new(ramp.outputs['Color'], bg.inputs['Color'])
        return bg, bg.inputs['Strength'].default_value
    bg = next(n for n in nodes if n.type == 'BACKGROUND')
    ramp = next((n for n in nodes if n.type == 'VALTORGB'), None)
    lum = 1.0
    if ramp is not None:  # the default ramp (configure_render_v003): each element grey at its own luminance
        lum = _luminance(ramp.color_ramp.evaluate(0.5)[:3])  # the noise's mean value: the sky's average colour
        for e in ramp.color_ramp.elements:
            y = _luminance(e.color[:3])
            e.color = (y, y, y, 1.0)
    return bg, bg.inputs['Strength'].default_value * lum


def apply(project, preview=False, building_inventory='derived/buildings/building_inventory_v006.json', sun=None, sky=None,
          view='standard', visibility=SKY_VISIBILITY, exposure_offset=0.0, profile_lighting=True):
    import bpy
    from mathutils import Vector
    from hdd_runtime_environment import log
    configure_render_v005.apply(project, preview, building_inventory, sun=sun, sky=sky)
    scene = bpy.context.scene
    lamp = next(o for o in scene.objects if o.type == 'LIGHT' and o.data.type == 'SUN')
    lamp.data.color = (1.0, 1.0, 1.0)
    up = max((lamp.rotation_euler.to_matrix() @ Vector((0, 0, 1))).z, 0.0)  # matrix_world is stale until an update
    import pathlib
    profile = sky_profile(json.loads((pathlib.Path(project) / sky).read_text())) if sky and profile_lighting else None
    bg, radiance = _lighting(scene.world, profile)
    share = street_share(profile, visibility) if profile else visibility
    seen = None
    if sky:  # the seen sky: v005 multiplied it by DISPLAY_GAIN for AgX
        mix = next(n for n in scene.world.node_tree.nodes if n.type == 'MIX_SHADER')
        seen = mix.inputs[2].links[0].from_node
        seen.inputs['Strength'].default_value /= configure_render_v005.DISPLAY_GAIN
    exposure = neutral_exposure(lamp.data.energy, up, radiance, share) + exposure_offset
    if view == 'agx':
        scene.view_settings.view_transform, scene.view_settings.look = 'AgX', 'None'
        exposure += agx_offset(AGX_MID_GREY)
    else:
        scene.view_settings.view_transform, scene.view_settings.look = 'Standard', 'None'
    scene.view_settings.exposure, scene.view_settings.gamma = exposure, 1.0
    info = {'view': scene.view_settings.view_transform, 'exposure': round(exposure, 4), 'sun_energy': lamp.data.energy,
            'sun_up': round(up, 4), 'sky_radiance': round(radiance, 4), 'sky_visibility': visibility, 'street_share': round(share, 4),
            'exposure_offset': exposure_offset, 'sky_profile': [[round(z, 3), round(l, 3)] for z, l in profile] if profile else None,
            'seen_sky_strength': round(seen.inputs['Strength'].default_value, 4) if seen else None}
    scene['neutral_light'] = json.dumps(info)
    log('render', 'neutral_light_applied', producer=__file__, **info)
    return info


def agx_offset(grey, samples=None):
    """Stops to add under AgX so that `grey` (linear) displays as sRGB(grey): AgX at exposure 0 keeps 0.18 but shows 0.5 as
    0.40 and 0.8 as 0.51 (AGX_CURVE, measured)."""
    table = samples or AGX_CURVE
    target = grey
    lo, hi = -4.0, 4.0
    for _ in range(50):  # display(grey * 2^x) == grey, bisection on the measured curve
        mid = (lo + hi) / 2
        if _interp(table, grey * 2 ** mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _interp(table, x):
    xs, ys = [p[0] for p in table], [p[1] for p in table]
    if x <= xs[0]:
        return ys[0] * x / xs[0]
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
    return ys[-1]


AGX_CURVE = [[0.01, 0.0063], [0.03, 0.0232], [0.06, 0.0522], [0.12, 0.1162], [0.18, 0.1802], [0.3, 0.2856], [0.5, 0.4], [0.8, 0.5068], [1.2, 0.5938], [2.0, 0.6955], [4.0, 0.8149]]  # AgX at exposure 0, scene-linear -> display-linear (Blender 5.2)
