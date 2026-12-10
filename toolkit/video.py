"""encode_videos: rendered frames → a video per camera of the rig and the source/render comparison, at the exact source
timestamps.

    python -m toolkit.video --run RUN_DIR --render-version render_v005 --version v005

Needs all frames in outputs/frames/<RENDER_VERSION>/<CAMERA>/ and data/ (source images for the comparison). Writes
outputs/videos/<VERSION>/ (one MP4 per camera, six_view_comparison_<VERSION>.mp4: two rows, a column per camera, the source
photos above the renders and "no photo" above a camera without photos; video_validation.json),
outputs/comparisons/six_view_<VERSION>/ and runtime/video_lists_<VERSION>/, never overwriting. Fails if any video's
decoded timestamps differ from the source timestamps (< 2 µs). Uses assemble_videos_v005 (ffmpeg/ffprobe from
PATH).
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

from toolkit.runtime import RunLog, require_project

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'toolkit' / 'blender_modules' / 'assemble_videos_v005.py'
PRODUCER = 'toolkit.video'


class VideoError(RuntimeError):
    pass


def encode_videos(run_dir, render_version, version, timeout=7200):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('video', 'start', render_version=render_version, version=version)
    t0 = time.time()
    try:
        out = run / 'outputs' / 'videos' / version
        if out.exists():
            raise VideoError(f'{out} exists; encodes never overwrite: choose a new --version')
        env = dict(os.environ, ASTRA_RUN_DIR=str(run), ASTRA_LOG=str(run / 'logs' / 'main_logs.txt'))
        stdout = run / 'logs' / f'video_{version}.stdout'
        stdout.parent.mkdir(parents=True, exist_ok=True)
        with stdout.open('x') as f:
            r = subprocess.run([sys.executable, str(SCRIPT), '--render-version', render_version, '--version', version],
                               cwd=run, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
        if r.returncode != 0:
            raise VideoError(f'encoder exited {r.returncode}; see {stdout}\n{stdout.read_text(errors="replace")[-1500:]}')
        rep = json.loads((out / 'video_validation.json').read_text())
        errors = {ch: v['timing']['max_error_s'] for ch, v in rep['videos'].items()}
        errors['six_view_comparison'] = rep['comparison']['timing']['max_error_s']
        summary = {'folder': str(out.relative_to(run)), 'videos': len(errors), 'max_timing_error_s': max(errors.values()),
                   'seconds': round(time.time() - t0, 1)}
        log('video', 'complete', **summary)
        return summary
    except Exception as e:
        log('video', 'error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Encode rendered frames into source-timed videos')
    ap.add_argument('--run', required=True)
    ap.add_argument('--render-version', required=True)
    ap.add_argument('--version', required=True)
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(encode_videos(a.run, a.render_version, a.version), indent=2))


if __name__ == '__main__':
    main()
