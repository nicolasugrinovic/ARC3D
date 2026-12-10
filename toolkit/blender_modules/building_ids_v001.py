"""Per-building ID images of a built scene, for the building check (feature building_audit). Runs inside headless
Blender on the saved .blend, read only (never saves).

    blender --background BLEND --python toolkit/blender_run.py -- building_ids_v001.py RUN_DIR OUT_DIR CAM:INDEX [...]

Every rendered object gets one flat colour (Workbench, no anti-aliasing, no dither, Standard view): a building (its root
carries `building_id`, or it is in the Architecture_and_Landmarks or Far_context collection) its own index, encoded in
red and green with blue BUILDING_B; a vehicle (an `instance_token` up its parents) blue VEHICLE_B; anything else built
blue OTHER_B. The sky stays transparent. Writes OUT_DIR/<CAM>_<index>.png per frame and OUT_DIR/ids.json (index ->
building id, collection, world bounding box), then prints IDS <json>.
"""
import json
import math
import pathlib
import sys

import bpy

BUILDING_B, VEHICLE_B, OTHER_B = 200, 120, 60
BUILDING_COLLECTIONS = ('Architecture_and_Landmarks', 'Far_context')


def _lin(c):
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _root(o):
    while o.parent:
        o = o.parent
    return o


def _building(o):
    r = _root(o)
    if 'building_id' in r.keys():
        return str(r['building_id'])
    cols = [c.name for c in o.users_collection] + [c.name for c in r.users_collection]
    return r.name if any(c.startswith(BUILDING_COLLECTIONS) for c in cols) else None


def _vehicle(o):
    while o:
        if 'instance_token' in o.keys():
            return True
        o = o.parent
    return False


def main():
    args = sys.argv[sys.argv.index('--') + 1:]
    run, out = pathlib.Path(args[0]), pathlib.Path(args[1])
    wanted = [(a.split(':')[0], int(a.split(':')[1])) for a in args[2:]]
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())
    ids, index = {}, {}
    for o in bpy.data.objects:
        if o.type == 'LIGHT':
            o.hide_render = True
        if o.type not in ('MESH', 'CURVE', 'FONT', 'SURFACE', 'META'):
            continue
        b = _building(o)
        if b is not None:
            if b not in index:
                index[b] = len(index) + 1
                ids[index[b]] = {'building_id': b, 'collection': (o.users_collection[0].name if o.users_collection else None)}
            k = index[b]
            rgb = (k // 256, k % 256, BUILDING_B)
            corners = [o.matrix_world @ __import__('mathutils').Vector(c) for c in o.bound_box]
            lo = [min(c[i] for c in corners) for i in range(3)]
            hi = [max(c[i] for c in corners) for i in range(3)]
            box = ids[k].setdefault('bbox', [lo, hi])
            ids[k]['bbox'] = [[min(box[0][i], lo[i]) for i in range(3)], [max(box[1][i], hi[i]) for i in range(3)]]
        elif _vehicle(o):
            rgb = (0, 0, VEHICLE_B)
        else:
            rgb = (0, 0, OTHER_B)
        o.color = (_lin(rgb[0]), _lin(rgb[1]), _lin(rgb[2]), 1.0)
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    sh = scene.display.shading
    sh.light, sh.color_type = 'FLAT', 'OBJECT'
    sh.show_object_outline = sh.show_cavity = sh.show_shadows = False
    scene.display.render_aa = 'OFF'
    scene.render.film_transparent = True
    scene.render.dither_intensity = 0.0
    scene.view_settings.view_transform, scene.view_settings.look = 'Standard', 'None'
    scene.view_settings.exposure, scene.view_settings.gamma = 0.0, 1.0
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = 'PNG', 'RGBA'
    scene.render.image_settings.color_depth = '8'
    scene.render.resolution_percentage = 100
    for name, i in wanted:
        cam = spec['cameras'][name]
        scene.camera = bpy.data.objects[name]
        scene.render.resolution_x, scene.render.resolution_y = cam['width'], cam['height']
        f = cam['frames'][i]['blender_frame']
        scene.frame_set(math.floor(f), subframe=f - math.floor(f))
        scene.render.filepath = str(out / f'{name}_{i:02d}.png')
        bpy.ops.render.render(write_still=True)
    (out / 'ids.json').write_text(json.dumps(ids, indent=1))
    print('IDS ' + json.dumps({'buildings': len(ids), 'frames': len(wanted)}))


main()
