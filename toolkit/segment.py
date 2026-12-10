"""segment: SAM3 masks of anything named in the project's photos (feature sam3_skill).

    python -m toolkit.segment --run RUN_DIR --prompts sidewalk "traffic sign" [--cameras CAM_FRONT ...] [--frames 0 10 20]

A prompt outdoor3D already segmented for this scene (its 19 prompts, every camera, the 40 keyframes) is not computed:
one line says where its masks are. Any other prompt is segmented by SAM3 in every keyframe photo asked (default: all
cameras and keyframes) on one free GPU, in outdoor3D's `extend3d` environment (toolkit/sam3/segment_worker.py, a
subprocess, as astra sam3d-generate runs SAM3D in its own): one mask per instance with a score of at least 0.5, as
derived/masks/<prompt>/<CAMERA>/<frame>_<k>.jpg (<frame>: the keyframe's number in the source sequence, as outdoor3D
names its masks), scores in index.json. Frames already computed are skipped. One line
per prompt. Needs the GPUs: escalate from the first call.
"""
import argparse
import glob
import json
import os
import pathlib
import subprocess
import sys

from toolkit import machine
from toolkit.runtime import NoGPUError, RunLog, feature_enabled, frame_number, gpu_status, outdoor3d_dir, require_project

PRODUCER = 'toolkit.segment'
FEATURE = 'sam3_skill'
PYTHON = machine.get('scene_inputs_python')  # SAM 3's environment (ASTRA_SAM3_PYTHON overrides it)
WORKER = pathlib.Path(__file__).resolve().parent / 'sam3' / 'segment_worker.py'


class SegmentError(RuntimeError):
    pass


def segment(run_dir, prompts, cameras=None, frames=None, timeout_s=3600):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'segment_start', prompts=prompts, cameras=cameras, frames=frames)
    try:
        if not feature_enabled(FEATURE, run):
            raise SegmentError(f'`astra segment` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        seg = outdoor3d_dir(run, '01_image_seg') / 'segmentation'
        cams = json.loads((run / 'derived' / 'cameras' / 'camera_specs_v001.json').read_text())['cameras']
        lines = []
        for prompt in prompts:
            name = prompt.replace(' ', '_')
            found = glob.glob(str(seg / '*' / f'{name}_[0-9]*'))
            if found:
                lines.append(f'{prompt}: existing outdoor3D masks ({len(found)} objects) in {seg}/<CAMERA>/{name}_NN/'
                             f'<frame>_{name}_NN_mask.jpg')
                continue
            out = run / 'derived' / 'masks' / name
            index = json.loads((out / 'index.json').read_text()) if (out / 'index.json').is_file() else {}
            todo = [f'{c}/{frame_number(f):03d}={f["filename"] if f["filename"].startswith("data/") else "data/" + f["filename"]}'
                    for c in cameras or cams for f in cams[c]['frames']
                    if (not frames or f['index'] in frames) and f'{c}/{frame_number(f):03d}' not in index]
            if todo:
                gpus = gpu_status(min_free_gib=8.0)
                gpu = (gpus['free'] + gpus['helpers'] or [None])[0]
                if gpu is None:
                    raise SegmentError(f'no GPU with 8 GiB free: {gpus["all"]}')
                out.mkdir(parents=True, exist_ok=True)
                with open(out / 'worker.log', 'a') as fh:
                    rc = subprocess.run([PYTHON, str(WORKER), '--run', str(run), '--prompt', prompt, '--frames', *todo],
                                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=fh,
                                        stderr=subprocess.STDOUT, timeout=timeout_s).returncode
                if rc != 0:
                    raise SegmentError(f'SAM3 worker exited {rc}; see {out / "worker.log"}')
                index = json.loads((out / 'index.json').read_text())
            scores = [s for v in index.values() for s in v]
            lines.append(f'{prompt}: {len(todo)} frames computed, {len(index) - len(todo)} already done, {len(scores)} masks'
                         + (f' (mean score {sum(scores) / len(scores):.2f})' if scores else '')
                         + f' in derived/masks/{name}/<CAMERA>/<frame>_<k>.jpg')
            log('specs', 'segment_prompt', prompt=prompt, computed=len(todo), frames=len(index), masks=len(scores))
        log('specs', 'segment_complete', prompts=prompts)
        return lines
    except Exception as e:
        log('specs', 'segment_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='SAM3 masks of anything named in the photos (existing outdoor3D masks first)')
    ap.add_argument('--run', required=True)
    ap.add_argument('--prompts', nargs='+', required=True, help='short nouns, e.g. sidewalk "traffic sign"')
    ap.add_argument('--cameras', nargs='+')
    ap.add_argument('--frames', nargs='+', type=int, help='keyframe indices (default: all 40)')
    a = ap.parse_args()
    require_project(a.run)
    try:
        print('\n'.join(segment(a.run, a.prompts, a.cameras, a.frames)))
    except NoGPUError as e:
        sys.exit(f'astra segment: {e}')


if __name__ == '__main__':
    main()
