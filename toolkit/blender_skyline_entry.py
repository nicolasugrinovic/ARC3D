"""Inside headless Blender (toolkit/skyline.py runs it through blender_run.py): cast a camera ray through each given pixel
and record whether the built scene has anything there, and how far.

    blender --background --factory-startup BLEND --python toolkit/blender_run.py -- toolkit/blender_skyline_entry.py JOBS OUT

JOBS: [{camera, frame, blender_frame, world_from_cv, K, pixels: [[u, v], ...]}]. OUT (written new): per job the hit
distance of each pixel's ray, in metres, or -1 where it meets nothing (sky in the render), and whether what it meets
is a building (an object, or its parent, with a building_id).
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector

jobs_path, out_path = sys.argv[sys.argv.index('--') + 1:][:2]
scene = bpy.context.scene
rows = []
for job in json.load(open(jobs_path)):
    bf = job['blender_frame']
    scene.frame_set(math.floor(bf), subframe=bf - math.floor(bf))
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    m, inv_k = np.array(job['world_from_cv']), np.linalg.inv(np.array(job['K']))
    origin = Vector(m[:3, 3])
    px = np.array(job['pixels'], float).reshape(-1, 2)
    dirs = (m[:3, :3] @ inv_k @ np.c_[px, np.ones(len(px))].T).T
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    dist, building = [], []
    for d in dirs:
        hit, loc, _, _, obj, _ = scene.ray_cast(deps, origin, Vector(d), distance=2000)
        dist.append(round((loc - origin).length, 2) if hit else -1)
        while hit and obj is not None and not obj.get('building_id') and obj.parent is not None:
            obj = obj.parent
        building.append(bool(hit and obj is not None and obj.get('building_id')))
    rows.append({'camera': job['camera'], 'frame': job['frame'], 'distance_m': dist, 'building': building})
with open(out_path, 'x') as f:
    json.dump(rows, f)
