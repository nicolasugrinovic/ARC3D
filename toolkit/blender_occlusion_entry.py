"""Inside headless Blender (toolkit/occlusion.py runs it through blender_run.py): cast camera rays through given pixels and
record the first object each one hits.

    blender --background --factory-startup BLEND --python toolkit/blender_run.py -- toolkit/blender_occlusion_entry.py JOBS OUT

JOBS: [{object, camera, frame, blender_frame, world_from_cv, K, pixels: [[u, v], ...]}]. OUT (written new): per job the
counts of first hits by object name ('sky' when nothing is hit) and the median hit distance per object.
"""
import collections
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector

jobs_path, out_path = sys.argv[sys.argv.index('--') + 1:][:2]
jobs = json.load(open(jobs_path))
scene = bpy.context.scene
rows = []
for job in jobs:
    bf = job['blender_frame']
    scene.frame_set(math.floor(bf), subframe=bf - math.floor(bf))
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    m, inv_k = np.array(job['world_from_cv']), np.linalg.inv(np.array(job['K']))
    origin = Vector(m[:3, 3])
    hits, dist = collections.Counter(), collections.defaultdict(list)
    for u, v in job['pixels']:
        d = m[:3, :3] @ inv_k @ np.array([u, v, 1.0])
        d = d / np.linalg.norm(d)
        hit, loc, _, _, obj, _ = scene.ray_cast(deps, origin, Vector(d), distance=1000)
        name = obj.name if hit else 'sky'
        hits[name] += 1
        if hit:
            dist[name].append((loc - origin).length)
    rows.append({'object': job['object'], 'camera': job['camera'], 'frame': job['frame'], 'rays': len(job['pixels']),
                 'first_hits': dict(hits.most_common()), 'median_distance_m': {k: round(float(np.median(v)), 2) for k, v in dist.items()}})
with open(out_path, 'x') as f:
    json.dump(rows, f, indent=1)
