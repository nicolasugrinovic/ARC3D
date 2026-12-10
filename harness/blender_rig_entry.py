"""Runs inside headless Blender for harness/rig_render.py: the rig's cameras the scene lacks, added as the build makes its
cameras (toolkit/blender_modules/apply_cameras_v001.apply), and the scene saved as a copy.

    blender --background --factory-startup --python-exit-code 1 DELIVERED.blend --python harness/blender_rig_entry.py -- RIG_SPEC OUT.blend CAMERA ...
"""
import json
import sys

import bpy  # noqa: E402
from mathutils import Matrix  # noqa: E402

spec_path, out, *names = sys.argv[sys.argv.index('--') + 1:]
spec = json.loads(open(spec_path).read())
scene = bpy.context.scene
coll = bpy.data.collections.new('Rig_Cameras')
scene.collection.children.link(coll)
cv_to_blender = Matrix.Diagonal((1., -1., -1., 1.))
for name in names:
    if name in bpy.data.objects:
        raise SystemExit(f'{name} is already in the scene')
    c = spec['cameras'][name]
    data = bpy.data.cameras.new(name)
    obj = bpy.data.objects.new(name, data)
    coll.objects.link(obj)
    data.type, data.sensor_fit, data.sensor_width, data.clip_start, data.clip_end = 'PERSP', 'HORIZONTAL', 36., .05, 1000.
    obj.rotation_mode = 'QUATERNION'
    prev = None
    for f in c['frames']:
        k, w, h = f['K'], c['width'], c['height']
        data.lens = k[0][0] * data.sensor_width / w
        data.shift_x, data.shift_y = (w / 2 - k[0][2]) / w, (k[1][2] - h / 2) / w
        mat = Matrix(f['world_from_cv']) @ cv_to_blender
        obj.location = mat.translation
        q = mat.to_quaternion()
        if prev is not None and q.dot(prev) < 0:
            q.negate()
        prev = q.copy()
        obj.rotation_quaternion = q
        obj.keyframe_insert('location', frame=f['blender_frame'])
        obj.keyframe_insert('rotation_quaternion', frame=f['blender_frame'])
    for owner in (obj, data):
        owner['source_intrinsics'] = json.dumps(c['frames'][0]['K'])
        owner['source_width'], owner['source_height'] = c['width'], c['height']
        owner['evidence'] = 'calibrated_sensor + ego_pose; no photos given to the agent (harness/rig_render.py)'
    action = obj.animation_data.action
    try:
        curves = action.fcurves
    except AttributeError:  # Blender 4.4+ layered actions
        curves = [fc for layer in action.layers for strip in layer.strips for slot in action.slots for fc in strip.channelbag(slot).fcurves]
    for fc in curves:
        for key in fc.keyframe_points:
            key.interpolation = 'LINEAR'
scene.frame_end = max(scene.frame_end, spec['frame_end'])
bpy.ops.wm.save_as_mainfile(filepath=out, copy=True)
print('RIG_CAMERAS_ADDED', ' '.join(names))
