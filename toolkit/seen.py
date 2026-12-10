"""Annotation boxes a photo shows: the annotations are used only for objects seen in the images.

A box is seen when any of its corners projects inside a photo of a camera with photos at its keyframe, in front of the
camera (nuScenes' box-in-image test; occlusion is not known). Ingest still cleans the LiDAR with every box; the agent's
annotations (derived/geometry/annotations_v001.json, toolkit/rigid_world.py) hold the seen ones, and specs check refuses
an object or a pose placed from a box no photo shows. With a photo for every camera of a nuScenes scene every box is
seen, so nothing changes there.
A KITTI-360 clip keeps every box.
"""
import json
import pathlib

import numpy as np


def _rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def in_view(box, views, cal, pose):
    """Whether any corner of the box projects inside one of the photos `views` (sample_data rows), in front of the camera."""
    w, l, h = box['size']
    c = np.array([[1, 1, 1, 1, -1, -1, -1, -1], [1, -1, -1, 1, 1, -1, -1, 1], [1, 1, -1, -1, 1, 1, -1, -1]], float)
    c = _rotation(box['rotation']) @ (c * np.array([[l / 2], [w / 2], [h / 2]])) + np.array(box['translation'])[:, None]
    for v in views:
        e, k = pose[v['ego_pose_token']], cal[v['calibrated_sensor_token']]
        p = _rotation(k['rotation']).T @ (_rotation(e['rotation']).T @ (c - np.array(e['translation'])[:, None])
                                          - np.array(k['translation'])[:, None])
        front = p[2] > 0.1
        if not front.any():
            continue
        uv = (np.array(k['camera_intrinsic']) @ p)[:2] / p[2]
        if (front & (uv[0] >= 0) & (uv[0] < v['width']) & (uv[1] >= 0) & (uv[1] < v['height'])).any():
            return True
    return False


def seen_boxes(data):
    """The tokens of the annotation boxes of `data` (a nuScenes folder) that a photo there shows: every camera keyframe
    whose photo is in the folder is a view of its sample."""
    data = pathlib.Path(data)
    t = {n: json.loads((data / 'v1.0-trainval' / f'{n}.json').read_text())
         for n in ('sample_annotation', 'sample_data', 'calibrated_sensor', 'ego_pose')}
    from toolkit.runtime import dataset_kind
    if dataset_kind(data) == 'kitti360':  # every box
        return {a['token'] for a in t['sample_annotation']}
    cal, pose = {r['token']: r for r in t['calibrated_sensor']}, {r['token']: r for r in t['ego_pose']}
    views = {}
    for r in t['sample_data']:
        if r['is_key_frame'] and r['filename'].split('/')[1].startswith('CAM_') and (data / r['filename']).is_file():
            views.setdefault(r['sample_token'], []).append(r)
    return {a['token'] for a in t['sample_annotation'] if in_view(a, views.get(a['sample_token'], []), cal, pose)}
