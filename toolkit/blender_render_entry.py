"""Runs inside headless Blender, started by toolkit/render.py, one process per GPU. Not meant to be run by hand.

    blender --background --factory-startup --python-exit-code 1 BLEND --python toolkit/blender_render_entry.py -- RUN_DIR VERSION PREVIEW FRAMES_JSON

FRAMES_JSON lists [camera, index] pairs in schedule order. The worker walks the whole list and renders each frame it
claims first (atomic <frame>.claim next to the PNG), with render_cameras_v001.render(), so
several GPUs share one list and faster GPUs take more frames. Frames that already exist are skipped (resumable).
"""
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'blender_modules'))

run_dir, version, preview, frames_json = sys.argv[sys.argv.index('--') + 1:][:4]
run_dir, preview = pathlib.Path(run_dir), preview == '1'

import bpy  # noqa: E402
import render_cameras_v001  # noqa: E402
from hdd_runtime_environment import configure, log  # noqa: E402

configure()
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.get_devices()
for device in prefs.devices:
    device.use = device.type == 'OPTIX'
bpy.context.scene.cycles.device = 'GPU'

folder = run_dir / 'outputs' / ('comparisons' if preview else 'frames') / version
done, started = 0, time.time()
for camera, index in json.loads(pathlib.Path(frames_json).read_text()):
    png = folder / camera / f'frame_{index:04d}.png'
    if png.exists():
        continue
    png.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(str(png.with_suffix('.claim')), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        continue
    render_cameras_v001.render(run_dir, version=version, preview=preview, indices=[index], cameras=[camera])
    os.remove(png.with_suffix('.claim'))
    done += 1
log('render', 'worker_complete', version=version, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), frames=done,
    seconds=round(time.time() - started, 1))
print('WORKER_FRAMES', done)
