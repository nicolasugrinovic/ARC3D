"""Runs inside headless Blender, started by toolkit/build.py. Not meant to be run by hand.

    blender --background --factory-startup --python-exit-code 1 --python toolkit/blender_build_entry.py -- RUN_DIR RECIPE VERSION

1. reproduce_scene.build(): factory-empty scene, apply the recipe's modules, save outputs/<scene id>_<VERSION>.blend,
   export the GLB.
2. Camera gate: reopen the saved .blend and compare the Blender cameras with direct K[R|t] projection
   (apply_cameras_v001.validate). Fails the build if any probe is off by 0.1 px or more.
Any exception exits non-zero (--python-exit-code 1), so a failed build can never look like a success.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'blender_modules'))

run_dir, recipe, version = sys.argv[sys.argv.index('--') + 1:][:3]
run_dir = pathlib.Path(run_dir)

import bpy  # noqa: E402
import reproduce_scene  # noqa: E402
from hdd_runtime_environment import log  # noqa: E402

blend = reproduce_scene.build(run_dir, recipe=recipe, version=version, export_glb=True)

bpy.ops.wm.open_mainfile(filepath=str(blend))
import apply_cameras_v001  # noqa: E402
report = apply_cameras_v001.validate(run_dir, output_name=f'camera_gate_{version}.json')
overall = report['overall']
log('build', 'camera_gate', version=version, rms_px=overall['rms_px'], max_px=overall['max_px'], passed=overall['passed_subpixel'])
print('CAMERA_GATE', json.dumps(overall))
if not overall['passed_subpixel']:
    raise SystemExit(f'camera gate failed: max {overall["max_px"]:.4f} px (limit 0.1 px)')
