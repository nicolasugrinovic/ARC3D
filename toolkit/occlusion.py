"""occlusion: what an object's observed outline hits first in the built scene, through the exact cameras.

    python -m toolkit.occlusion --run RUN_DIR --blend outputs/scene_0103_v002.blend --audit refined_v002 [--objects ...] [--below 0.3]
    python -m toolkit.occlusion --run RUN_DIR --blend outputs/scene_0103_v002.blend --object Vehicle_x --camera CAM_BACK_RIGHT --frame 37

With --audit, each object of that audit's outline metrics below IoU --below (or the named --objects): up to --rays (100)
camera rays through its observed outline (its outline job's mask), evenly spread over the mask's pixels. With --object,
rays through its projected box in one frame (toolkit.look's boxes). One headless Blender session casts them all in the
.blend and records the first object each ray hits ('sky' for none). A ray that hits another object first means that
object hides it in the render (or stands where the photo shows this one); hits on the object itself mean it is visible
there. Writes outputs/validation/occlusion_<tag or object>_vNNN.json, never overwriting, logs and prints per object the
first hits with their share.
Inside a trial the feature `astra_occlusion` switches it (toolkit.runtime.feature_enabled).
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

from toolkit import machine
from toolkit.runtime import RunLog, feature_enabled, require_project

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLENDER = machine.get('blender')
ENTRY = ROOT / 'toolkit' / 'blender_occlusion_entry.py'
RUNNER = ROOT / 'toolkit' / 'blender_run.py'
PRODUCER = 'toolkit.occlusion'
FEATURE = 'astra_occlusion'


class OcclusionError(RuntimeError):
    pass


def mask_pixels(path, n):
    """Up to n pixels of a mask, evenly spread over its pixels in row order (top row first)."""
    from PIL import Image
    im = Image.open(path)
    im = im.getchannel('A') if im.mode == 'RGBA' and im.getchannel('A').getextrema()[0] < 255 else im.convert('L')
    yy, xx = np.nonzero(np.asarray(im) > 127)
    if not len(xx):
        return []
    pick = np.linspace(0, len(xx) - 1, min(n, len(xx))).astype(int)
    return [[int(xx[i]), int(yy[i])] for i in pick]


def box_pixels(run, name, camera, frame, n):
    """Up to n pixels on a grid inside an object's projected box in one frame."""
    from toolkit import look
    frames = look.Frames(run)
    f = frames.frames.get((camera, int(frame)))
    if f is None:
        raise OcclusionError(f'no frame {frame} of {camera}')
    uv, depth = frames.project(f, look.object_boxes(run, [name])[name](f['timestamp_us']))
    if (depth < 0.5).any():
        raise OcclusionError(f'{name} is not in front of {camera} in frame {frame}')
    x0, y0 = max(0, uv[:, 0].min()), max(0, uv[:, 1].min())
    x1, y1 = min(f['width'] - 1, uv[:, 0].max()), min(f['height'] - 1, uv[:, 1].max())
    if x1 <= x0 or y1 <= y0:
        raise OcclusionError(f'{name} is outside {camera} frame {frame}')
    k = max(2, int(n ** 0.5))
    return [[float(u), float(v)] for v in np.linspace(y0, y1, k) for u in np.linspace(x0, x1, k)]


def occlusion(run_dir, blend, audit=None, objects=None, below=0.3, obj=None, camera=None, frame=None, rays=100, timeout=900):
    run = pathlib.Path(run_dir).resolve()
    if not feature_enabled(FEATURE, run):
        raise OcclusionError(f'`astra occlusion` is not part of this trial\'s toolkit version ({FEATURE} is off)')
    if not (run / blend).is_file():
        raise OcclusionError(f'missing {blend}')
    spec = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
    frames = {(ch, f['index']): f for ch, c in spec.items() for f in c['frames']}
    jobs = []
    if audit:
        om = run / 'outputs' / 'validation' / f'outline_metrics_{audit}.json'
        if not om.is_file():
            raise OcclusionError(f'no {om.name}: run the audit first')
        for o in json.loads(om.read_text())['objects']:
            wanted = o['object_name'] in objects if objects else (o.get('status') == 'measured' and (o.get('iou') or 0) < below)
            if not wanted or not o.get('source_mask_path'):
                continue
            px = mask_pixels(run / o['source_mask_path'], rays)
            if px:
                jobs.append((o['object_name'], o['camera'], o['index'], px))
        stem = f'occlusion_{audit}'
    elif obj and camera and frame is not None:
        jobs.append((obj, camera, int(frame), box_pixels(run, obj, camera, frame, rays)))
        stem = f'occlusion_{obj}'
    else:
        raise OcclusionError('give --audit TAG, or --object with --camera and --frame')
    if not jobs:
        raise OcclusionError('no object to check')
    val = run / 'outputs' / 'validation'
    n = 1
    while (val / f'{stem}_v{n:03d}.json').exists():
        n += 1
    out = val / f'{stem}_v{n:03d}.json'
    tmp = run / 'runtime'
    tmp.mkdir(exist_ok=True)
    job_file, raw = tmp / f'{out.stem}_jobs.json', tmp / f'{out.stem}_raw.json'
    job_file.write_text(json.dumps([{'object': name, 'camera': ch, 'frame': i, 'blender_frame': frames[(ch, i)]['blender_frame'],
                                     'world_from_cv': frames[(ch, i)]['world_from_cv'], 'K': frames[(ch, i)]['K'], 'pixels': px}
                                    for name, ch, i, px in jobs]))
    cmd = [BLENDER, '--background', '--factory-startup', '--python-exit-code', '1', str(run / blend),
           '--python', str(RUNNER), '--', str(ENTRY), str(job_file), str(raw)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    p = subprocess.run(cmd, cwd=run, env=env, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0 or not raw.is_file():
        raise OcclusionError(f'Blender failed (exit {p.returncode}): {(p.stderr or p.stdout)[-800:]}')
    rows = json.loads(raw.read_text())
    for r in rows:
        r['share'] = {k: round(v / r['rays'], 3) for k, v in r['first_hits'].items()}
        r['itself'] = r['share'].get(r['object'], 0.0)
        others = [(k, v) for k, v in r['share'].items() if k != r['object']]
        r['main_other'] = max(others, key=lambda kv: kv[1])[0] if others else None
    report = {'producer': PRODUCER, 'blend': blend, 'audit': audit, 'rays_per_object': rays, 'objects': rows,
              'method': 'Camera rays through the observed outline (or the projected box) in the exact source camera, cast in the built scene at the frame\'s time; first object hit.'}
    with open(out, 'x') as f:
        json.dump(report, f, indent=1)
    job_file.unlink()
    raw.unlink()
    rel = str(out.relative_to(run))
    RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)('fix', 'occlusion', output=rel, blend=blend, audit=audit, objects=len(rows))
    return {'json': rel, 'objects': [{'object': r['object'], 'view': f'{r["camera"]} {r["frame"]}', 'itself': r['itself'],
                                      'first_hits': dict(list(r['share'].items())[:4])} for r in rows]}


def main():
    ap = argparse.ArgumentParser(description='What an object\'s observed outline hits first in the built scene')
    ap.add_argument('--run', required=True)
    ap.add_argument('--blend', required=True, help='the built scene, e.g. outputs/scene_0103_v002.blend')
    ap.add_argument('--audit', help='audit tag: its outline objects below --below (or --objects)')
    ap.add_argument('--objects', nargs='+', help='with --audit: only these objects')
    ap.add_argument('--below', type=float, default=0.3)
    ap.add_argument('--object', dest='obj', help='one object, with --camera and --frame (rays through its projected box)')
    ap.add_argument('--camera')
    ap.add_argument('--frame', type=int)
    ap.add_argument('--rays', type=int, default=100)
    a = ap.parse_args()
    require_project(a.run)
    try:
        print(json.dumps(occlusion(a.run, a.blend, a.audit, a.objects, a.below, a.obj, a.camera, a.frame, a.rays), indent=1))
    except OcclusionError as e:
        sys.exit(f'astra occlusion: {e}')


if __name__ == '__main__':
    main()
