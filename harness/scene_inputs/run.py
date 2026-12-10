"""scene_inputs: a scene's image inputs, made before an agent trial: SAM 3 masks, the best view per camera, the
cross-view groups, the best cross-view and one SAM 3D asset per object, written where the toolkit reads them (the
machine config's inputs_root, as <stage>/<bucket>/<scene>).

    <scene_inputs_python> harness/scene_inputs/run.py --dataset DATA_FOLDER [--bucket B] [--gpus 3]

A fixed step: the launcher runs it before Codex starts (harness/agent_trial.py, when the scene's inputs are missing);
the agent neither runs nor sees it. Each stage is outdoor3D's own, ported into o3d/ (outdoor3D d317d1e; changes: the
data's cameras instead of nuScenes' six, no lidar instances), on the data folder the agent gets (the cameras with
photos only). The settings are the paper's inputs' for the dataset (SETTINGS): outdoor3D's data_01 for nuScenes and
KITTI-360 (19 prompts, no truncation rejection, every keyframe), its ss3dm_00 for SS3DM (15 prompts, objects touching
the image border rejected, every second frame); for all, the classes carried across cameras and every object
generated. An SS3DM sequence converted to nuScenes tables reads like any other folder. outdoor3D's LiDAR accumulation
runs first, since the cross-view groups are made from the accumulated cloud. A stage whose result is there is skipped,
so a run that stopped resumes. Last, scene_inputs.json in the assets folder records the settings and times; the
launcher takes the inputs as made only when it is there. Needs the GPUs (it waits for free ones); about an hour per
scene.
"""
import argparse
import datetime
import json
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from o3d.utils import paths as scene_paths  # noqa: E402

BASE_PROMPTS = ['building', 'tree', 'pole', 'traffic light', 'road', 'car', 'truck', 'bus', 'trailer',
                'construction vehicle', 'pedestrian', 'motorcycle', 'bicycle', 'traffic cone', 'barrier']  # outdoor3D's base
# The paper's inputs' settings, by the outdoor3D bucket that made them (its configs/data_proc/<bucket>.yaml)
SETTINGS = {
    'data_01': {'prompts': BASE_PROMPTS + ['fence', 'wall', 'house', 'bus station'], 'reject_truncated': False,
                'frame_stride': 1},
    'ss3dm_00': {'prompts': BASE_PROMPTS, 'reject_truncated': True, 'frame_stride': 2},
}
DATASETS = {'nuscenes': ('data_01', 'data_01'), 'kitti360': ('data_01', 'kitti360_01'),
            'ss3dm': ('ss3dm_00', 'ss3dm_01')}  # dataset -> (settings, bucket the toolkit reads)
PROMPTS = SETTINGS['data_01']['prompts']
CLASSES = ['building', 'car', 'tree', 'pole', 'bicycle']  # outdoor3D's dataset.classes: carried across cameras, generated
VERSION = 'v1.0-trainval'
DONE = 'scene_inputs.json'
STARTED = 'scene_inputs.started.json'  # written first: the scene's folders are this step's, so a stopped run resumes


def dataset_kind(dataset):
    """nuscenes, ss3dm (a CARLA sequence, told apart by its log) or kitti360, from the folder's log table."""
    logs = json.loads((pathlib.Path(dataset) / VERSION / 'log.json').read_text())
    vehicles = {log.get('vehicle') for log in logs}
    return 'ss3dm' if 'carla' in vehicles else 'kitti360' if 'kitti360' in vehicles else 'nuscenes'


def default_bucket(dataset):
    return DATASETS[dataset_kind(dataset)][1]


def stage(module, *positional, **options):
    """outdoor3D's src/pipeline.py stage(): the module's parser defaults, then these options."""
    args = module.build_parser().parse_args([str(v) for v in positional])
    for key, value in options.items():
        if not hasattr(args, key):
            raise SystemExit(f'{module.__name__} takes no --{key}')
        setattr(args, key, value)
    return module.main(args)


def done_file(scene, bucket):
    return scene_paths.stage_scene_dir(scene_paths.DATA_STAGE, bucket, scene) / DONE


def made(scene, bucket):
    """Whether the scene's inputs are complete (the record written after the last stage)."""
    return done_file(scene, bucket).is_file()


def make(dataset, bucket=None, gpus=3, frames=None, prompts=None):
    """`frames`, `prompts`: a subset, for a quick check only (the launcher's run takes the dataset's settings)."""
    from o3d.data.assets import asset_from_mask_scene
    from o3d.data.lidar import acc_lidar
    from o3d.data.segmentation import segment_sequence_fast
    from o3d.data.view_selection import cross_view_assoc, select_best_crossview, select_best_view

    dataset = pathlib.Path(dataset)
    kind = dataset_kind(dataset)
    settings_of, bucket = DATASETS[kind][0], bucket or DATASETS[kind][1]
    cfg = SETTINGS[settings_of]
    scene = json.loads((dataset / VERSION / 'scene.json').read_text())[0]['name']
    n_frames = len(json.loads((dataset / VERSION / 'sample.json').read_text()))
    frames = frames or (list(range(0, n_frames, cfg['frame_stride'])) if cfg['frame_stride'] > 1 else None)
    prompts = prompts or cfg['prompts']
    name = scene_paths.stage_name(scene_paths.DATA_STAGE, bucket)
    # never into inputs made otherwise (outdoor3D's own): a scene folder of any stage that this step did not start
    started = scene_paths.stage_scene_dir(scene_paths.DATA_STAGE, bucket, scene) / STARTED
    there = [str(d) for d in (scene_paths.PROCESSED_ROOT.glob(f'*/{bucket}/{scene}')) if d.is_dir() and any(d.iterdir())]
    if there and not started.is_file():
        raise SystemExit(f'{scene}: {bucket} already holds inputs this step did not make ({there[0]}): refused, a scene\'s '
                         'inputs are never overwritten (another bucket or inputs_root for new ones)')
    started.parent.mkdir(parents=True, exist_ok=True)
    if not started.is_file():
        started.write_text(json.dumps({'dataset': str(dataset), 'bucket': bucket,
                                       'started': datetime.datetime.now(datetime.timezone.utc).isoformat()}, indent=1))
    times, t0 = {}, time.time()

    def timed(key, fn, *a, **k):
        t = time.time()
        out = fn(*a, **k)
        times[key] = round(time.time() - t, 1)
        print(f'[scene_inputs] {key} {times[key]} s', flush=True)
        return out

    if timed('segment', segment_sequence_fast.main, [scene, '--dataroot', str(dataset), '--version', VERSION, '--name', name,
                                                     '--max_gpus', str(gpus), '--objects', *prompts, '--wait',
                                                     *(['--frames', *map(str, frames)] if frames else []),
                                                     '--skip_existing']) is None:
        raise SystemExit(f'{scene}: the segmentation is incomplete (see the worker log named above)')
    timed('accumulate', stage, acc_lidar, scene, name=name, dataroot=str(dataset), version=VERSION, skip_existing=True)
    timed('best_view', stage, select_best_view, scene, name=name, skip_existing=True)
    timed('cross_view', stage, cross_view_assoc, scene, name=name, classes=CLASSES, dataroot=str(dataset), version=VERSION,
          keep_unmatched=True, skip_existing=True)
    timed('best_cross_view', stage, select_best_crossview, scene, name=name, reject_truncated=cfg['reject_truncated'],
          skip_existing=True)
    timed('generate', stage, asset_from_mask_scene, scene, name=name, objects=['all'], seg_root='cross_view_selected',
          max_gpus=gpus, wait=True, skip_existing=True)

    assets = scene_paths.stage_dir(scene, scene_paths.ASSETS, name)
    record = {'producer': 'harness/scene_inputs/run.py', 'dataset': str(dataset), 'scene': scene, 'bucket': bucket,
              'ported_from': 'outdoor3D d317d1e', 'settings_of': settings_of, 'prompts': prompts,
              'frames': frames or 'all', 'classes': CLASSES, 'reject_truncated': cfg['reject_truncated'],
              'assets': len([p for p in assets.iterdir() if p.is_dir()]) if assets.is_dir() else 0,
              'commit': subprocess.run(['git', '-C', str(HERE), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                       text=True).stdout.strip(),
              'seconds': times, 'total_s': round(time.time() - t0, 1),
              'finished': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    done_file(scene, bucket).write_text(json.dumps(record, indent=1))
    print(f'[scene_inputs] {scene} -> {bucket}: {record["assets"]} assets, {record["total_s"]} s', flush=True)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dataset', required=True, help='the scene folder in nuScenes format')
    ap.add_argument('--bucket', help='the bucket to write (default: the one the toolkit reads for the dataset: data_01, '
                                     'ss3dm_01 or kitti360_01)')
    ap.add_argument('--gpus', type=int, default=3, help='GPUs used at most (data_01: 3)')
    ap.add_argument('--frames', type=int, nargs='+', help='keyframes to segment (a quick check only)')
    ap.add_argument('--prompts', nargs='+', help="prompts instead of the dataset's (a quick check only)")
    a = ap.parse_args()
    make(a.dataset, a.bucket, a.gpus, a.frames, a.prompts)


if __name__ == '__main__':
    main()
