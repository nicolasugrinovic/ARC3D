"""The rig's cameras without photos, rendered by the harness after a trial (the agent never looks from a camera it has
no photos of, and the trial still ends with a video per camera of the rig). Grading side: the agent never runs it.

    python harness/rig_render.py --project PROJECT --rig-data SIX_CAMERA_DATA --out RECORDS/rig [--gpus helpers]

From the trial's delivered scene (its latest astra deliver) and the scene's whole data (every camera's calibration and
timestamps; the trial's data had the cameras with photos only):
  1. the rig's camera specs in the project's world and timeline: ingest's own camera maths on the whole data, with the
     project's pose corrections and time origin (on SS3DM also ingest's thinned drive and its origin lowered to the
     road), so the cameras with photos come out exactly as the project's;
  2. a project of its own under OUT: the delivered .blend with the rig's other cameras added (as the build makes cameras),
     the agent's full render linked for its cameras, the other cameras rendered (toolkit.render, rig=True);
  3. toolkit.video on it: a video per camera of the rig and the comparison, "no photo" above the cameras the agent had no
     photos of.
Never writes into the trial's project; never overwrites (a finished OUT is read back).
"""
import argparse
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from toolkit import ingest as tk_ingest  # noqa: E402
from toolkit import rigid_world  # noqa: E402
from toolkit import render as tk_render  # noqa: E402
from toolkit import video as tk_video  # noqa: E402

ENTRY = ROOT / 'harness' / 'blender_rig_entry.py'
TAG = 'rig'


def rig_spec(project, data):
    """The camera specs of every camera of `data` in `project`'s world and timeline, each with `photos` (a camera of the
    project's camera specs)."""
    project, data = pathlib.Path(project), pathlib.Path(data)
    own = json.loads((project / 'derived/cameras/camera_specs_v001.json').read_text())
    cfg, samples, lift = tk_ingest.load_config(None), None, 0.0
    if tk_ingest.dataset_kind(data) == 'ss3dm':  # as ingest: every sample_stride-th sample, the road below the ego
        samples = tk_ingest.kept_samples(data, cfg)
        lift = tk_ingest.ego_height(data, cfg, samples)
        world = json.loads((project / 'derived/geometry/world_v001.json').read_text())
        if round(float(lift), 4) != world.get('ego_height_m'):
            raise RuntimeError(f"the road {lift:.4f} m below the ego, the project's {world.get('ego_height_m')}: not the same data")
    with tempfile.TemporaryDirectory() as tmp:
        spec = tk_ingest.prepare_cameras(data, pathlib.Path(tmp), cfg, lambda *a, **k: None, samples=samples, lift=lift,
                                         corr=rigid_world.Corrections.load(project) or None)
    t0, fps = own['t0_us'], own['fps']
    for c in spec['cameras'].values():
        for f in c['frames']:
            f.update(time_s=(f['timestamp_us'] - t0) / 1e6, blender_frame=1 + (f['timestamp_us'] - t0) * fps / 1e6)
    spec.update(t0_us=t0, duration_s=max(f['time_s'] for c in spec['cameras'].values() for f in c['frames']))
    spec['frame_end'] = max(own['frame_end'], math.ceil(1 + spec['duration_s'] * fps))
    differ = [ch for ch in own['camera_order'] if spec['cameras'].get(ch) != own['cameras'][ch]]
    if differ or own['world_origin'] != spec['world_origin']:
        raise RuntimeError(f"the rig's cameras {differ or ''} (origin {spec['world_origin']}) are not the project's "
                           f'({own["world_origin"]}): not the same data or world')
    spec['cameras'] = {ch: dict(c, photos=ch in own['cameras']) for ch, c in spec['cameras'].items()}
    spec['photo_cameras'] = own['camera_order']
    return spec


def make(project, data, out, blend=None, render_version=None, gpus='helpers'):
    """The rig's renders and videos for the trial's delivered scene. Returns a summary (read back if OUT is finished)."""
    project, out = pathlib.Path(project).resolve(), pathlib.Path(out).resolve()
    done = out / 'summary.json'
    if done.is_file():
        return json.loads(done.read_text())
    if out.exists():
        raise RuntimeError(f'{out} exists without its summary.json (an interrupted run): remove it first')
    t = time.time()
    if not (blend and render_version):
        d = json.loads(max((project / 'outputs/inventory').glob('delivery_v*.json')).read_text())
        blend, render_version = blend or d['outputs']['blend'], render_version or pathlib.Path(d['outputs']['frames']).name
    spec = rig_spec(project, data)
    others = [ch for ch in spec['camera_order'] if not spec['cameras'][ch]['photos']]
    rp = out / 'project'
    for d in ('derived/cameras', 'logs', 'outputs/frames'):
        (rp / d).mkdir(parents=True)
    marker = json.loads((project / 'astra_project.json').read_text())
    (rp / 'astra_project.json').write_text(json.dumps(dict(marker, project=str(rp), data_target=str(data),
                                                           note='harness/rig_render.py: the rig renders of ' + str(project)), indent=1))
    (rp / 'data').symlink_to(data)
    shutil.copy(project / 'derived/cameras/camera_specs_v001.json', rp / 'derived/cameras/camera_specs_v001.json')
    (rp / 'derived/cameras/camera_rig_v001.json').write_text(json.dumps(spec, indent=1))
    frames = rp / 'outputs/frames' / f'{render_version}_{TAG}'
    for ch in spec['photo_cameras']:  # the agent's full render, as it is
        (frames / ch).mkdir(parents=True)
        for f in spec['cameras'][ch]['frames']:
            name = f'frame_{f["index"]:04d}.png'
            (frames / ch / name).symlink_to(project / 'outputs/frames' / render_version / ch / name)
    sid = marker.get('scene_id', 'scene_0103')
    rig_blend = f'outputs/{sid}_{TAG}.blend'
    r = subprocess.run([tk_render.BLENDER, '--background', '--factory-startup', '--python-exit-code', '1', str(project / blend),
                        '--python', str(ENTRY), '--', str(rp / 'derived/cameras/camera_rig_v001.json'), str(rp / rig_blend), *others],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not (rp / rig_blend).is_file():
        raise RuntimeError(f'adding the rig cameras failed: {r.stdout[-800:]} {r.stderr[-400:]}')
    rendered = tk_render.render(rp, rig_blend, frames.name, cameras=others, gpus=gpus, resume=True, rig=True)
    videos = tk_video.encode_videos(rp, frames.name, TAG)
    summary = {'project': str(rp), 'blend': rig_blend, 'from_blend': str(project / blend), 'render_version': render_version,
               'cameras': spec['camera_order'], 'photo_cameras': spec['photo_cameras'], 'rendered_cameras': others,
               'frames_rendered': rendered.get('frames'), 'videos': videos['folder'], 'video_files': videos['videos'],
               'max_timing_error_s': videos['max_timing_error_s'], 'seconds': round(time.time() - t, 1)}
    done.write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--project', required=True)
    ap.add_argument('--rig-data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--blend')
    ap.add_argument('--render-version')
    ap.add_argument('--gpus', default='helpers')
    a = ap.parse_args()
    print(json.dumps(make(a.project, a.rig_data, a.out, a.blend, a.render_version, a.gpus), indent=1))


if __name__ == '__main__':
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    from toolkit import machine
    machine.toolkit_bin_on_path()  # ffmpeg for the videos
    main()
