"""A scene's minimal nuScenes folder for astra (what `astra setup --dataset` and the trial prompt point at), made from the
local trainval copy. Harness side: the agent never runs it.

    python harness/scene_data.py --scene scene-0230 [--scene scene-0258 ...] [--trainval DIR] [--out DIR]

Writes <out>/<scene>/ as follows:
  LICENSE                      copied
  maps/<map>.png               the scene's semantic map
  samples/<channel>/<file>     the keyframes of the 6 cameras and LIDAR_TOP (40 samples -> 280 files), copied
  v1.0-trainval/<table>.json   attribute, category, sensor, visibility: whole; scene, log, sample: the scene's; map: the
                               scene's, log_tokens cut to its log; sample_data: those keyframes; ego_pose and
                               calibrated_sensor: theirs; sample_annotation: the scene's samples'; instance: theirs.
                               Records in trainval order, written with json.dump (one line, no trailing newline).
Several scenes share one pass over trainval's large tables (sample_data is 1.3 GB). Never overwrites: an existing
folder is refused; the folder is written next to its final place and renamed when complete. Each folder is then checked
against outdoor3D's inputs for the scene (`outdoor3d` in the output: problems, empty when they agree): the segmentation
run's scene token, keyframe count and cameras, and SAM3D asset folders present.

Cameras left out: a copy of a made scene folder
with the photos of the cameras named only, the LiDAR whole and every table whole, so the left-out cameras keep their
calibration and timestamps (the delivery renders them) and only their photos are missing. It keeps the scene's name,
in a folder of its own (`astra setup` names the project after the data folder):

    python harness/scene_data.py --scene scene-0103 --photos CAM_FRONT_LEFT CAM_FRONT CAM_FRONT_RIGHT --out DIR

reads <minimal_for_astra>/<scene>/ and writes <DIR>/<scene>/, never overwriting. Its inputs (masks, selected views,
SAM 3D assets) are made from it by the scene pre-processing (harness/scene_inputs/run.py).

The cameras named only (the agent sees nothing of the other cameras): the photos and the table rows of
those cameras (sample_data, their calibrated_sensor, ego_pose and sensor rows), the LiDAR and the annotations whole.
Ingest cleans the LiDAR with every annotation box; the boxes no photo shows are then not used to place
objects (toolkit/seen.py: the agent's annotations hold the seen boxes, specs check refuses the others):

    python harness/scene_data.py --scene scene-0103 --cameras CAM_FRONT_LEFT CAM_FRONT CAM_FRONT_RIGHT --out DIR

An SS3DM sequence is cut the same way from its made folder, which
names the same six cameras and has no annotations (`--made`: the folder of made scenes, nuScenes' by default):

    python harness/scene_data.py --scene Town01_150 --made <datasets_root>/SS3DM/minimal_for_astra \
        --cameras CAM_FRONT_LEFT CAM_FRONT CAM_FRONT_RIGHT --out DIR
"""
import argparse
import json
import pathlib
import shutil
import sys

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))  # the checkout, for the machine config
from toolkit import machine  # noqa: E402

TRAINVAL = machine.path('datasets_root') / 'nuscenes' / 'trainval'
OUTDOOR3D = machine.path('inputs_root')
OUT = machine.path('datasets_root') / 'nuscenes' / 'minimal_for_astra'
VERSION = 'v1.0-trainval'
CHANNELS = ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT', 'LIDAR_TOP')
WHOLE = ('attribute', 'category', 'sensor', 'visibility')


class SceneDataError(ValueError):
    pass


def _load(trainval, table):
    with open(trainval / VERSION / f'{table}.json') as f:
        return json.load(f)


def outdoor3d_problems(folder, outdoor3d=OUTDOOR3D):
    """How a scene folder disagrees with outdoor3D's inputs for it (segmentation run info, SAM3D assets); [] if not."""
    folder = pathlib.Path(folder)
    scene = json.loads((folder / VERSION / 'scene.json').read_text())[0]
    samples = json.loads((folder / VERSION / 'sample.json').read_text())
    info_f = outdoor3d / '01_image_seg' / 'data_01' / scene['name'] / 'segmentation' / 'run_info.json'
    if not info_f.is_file():
        return [f'no outdoor3D segmentation for {scene["name"]} ({info_f})']
    info = json.loads(info_f.read_text())
    out = []
    if info['scene']['token'] != scene['token']:
        out.append(f'segmentation is of scene token {info["scene"]["token"]}, the folder {scene["token"]}')
    if info.get('n_keyframes') != len(samples) or info.get('frame_indices') != list(range(len(samples))):
        out.append(f'segmentation covers {info.get("n_keyframes")} keyframes, the folder has {len(samples)} samples')
    cams = [c for c in CHANNELS if c.startswith('CAM')]
    if sorted(info.get('cameras', [])) != sorted(cams):
        out.append(f'segmentation cameras {info.get("cameras")}')
    missing = [c for c in cams if not any((folder / 'samples' / c).iterdir())]
    if missing:
        out.append(f'no keyframes for {missing}')
    assets = outdoor3d / '03_assets' / 'data_01' / scene['name'] / 'assets'
    if not (assets.is_dir() and any(assets.iterdir())):
        out.append(f'no SAM3D assets in {assets}')
    return out


def make(scenes, trainval=TRAINVAL, out=OUT):
    """Write <out>/<scene>/ for each scene name; returns {scene: {table: records, 'files': n}}."""
    trainval, out = pathlib.Path(trainval), pathlib.Path(out)
    for name in scenes:
        if (out / name).exists():
            raise SceneDataError(f'{out / name} exists: remove it first, it is never overwritten')
    by_name = {s['name']: s for s in _load(trainval, 'scene')}
    missing = [n for n in scenes if n not in by_name]
    if missing:
        raise SceneDataError(f'not in {trainval / VERSION}/scene.json: {missing}')
    t = {n: {'scene': [by_name[n]]} for n in scenes}
    scene_of = {by_name[n]['token']: n for n in scenes}
    for n in scenes:
        t[n]['log'] = [r for r in _load(trainval, 'log') if r['token'] == by_name[n]['log_token']]
        t[n]['map'] = [dict(r, log_tokens=[by_name[n]['log_token']]) for r in _load(trainval, 'map')
                       if by_name[n]['log_token'] in r['log_tokens']]
    sample_of = {}
    for r in _load(trainval, 'sample'):
        n = scene_of.get(r['scene_token'])
        if n:
            t[n].setdefault('sample', []).append(r)
            sample_of[r['token']] = n
    keep_pose, keep_calib = {}, {}
    rows = _load(trainval, 'sample_data')
    for r in rows:
        n = sample_of.get(r['sample_token'])
        if n and r['is_key_frame'] and r['filename'].split('/')[1] in CHANNELS:
            t[n].setdefault('sample_data', []).append(r)
            keep_pose[r['ego_pose_token']] = n
            keep_calib.setdefault(r['calibrated_sensor_token'], set()).add(n)
    del rows
    for r in _load(trainval, 'ego_pose'):
        if r['token'] in keep_pose:
            t[keep_pose[r['token']]].setdefault('ego_pose', []).append(r)
    for r in _load(trainval, 'calibrated_sensor'):  # shared by the scenes of one log
        for n in sorted(keep_calib.get(r['token'], ())):
            t[n].setdefault('calibrated_sensor', []).append(r)
    keep_inst = {}
    rows = _load(trainval, 'sample_annotation')
    for r in rows:
        n = sample_of.get(r['sample_token'])
        if n:
            t[n].setdefault('sample_annotation', []).append(r)
            keep_inst[r['instance_token']] = n
    del rows
    for r in _load(trainval, 'instance'):
        if r['token'] in keep_inst:
            t[keep_inst[r['token']]].setdefault('instance', []).append(r)
    for table in WHOLE:
        rows = _load(trainval, table)
        for n in scenes:
            t[n][table] = rows
    done = {}
    for n in scenes:
        if len(t[n].get('sample', [])) != by_name[n]['nbr_samples']:
            raise SceneDataError(f'{n}: {len(t[n].get("sample", []))} samples, scene.json says {by_name[n]["nbr_samples"]}')
        tmp = out / f'.{n}.partial'
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / VERSION).mkdir(parents=True)
        for table, rows in t[n].items():
            with open(tmp / VERSION / f'{table}.json', 'w') as f:
                json.dump(rows, f)
        shutil.copyfile(trainval / 'LICENSE', tmp / 'LICENSE')
        files = [m['filename'] for m in t[n]['map']] + [r['filename'] for r in t[n]['sample_data']]
        for rel in files:
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(trainval / rel, tmp / rel)
        tmp.rename(out / n)
        done[n] = {**{k: len(v) for k, v in t[n].items()}, 'files': len(files), 'outdoor3d': outdoor3d_problems(out / n)}
    return done


def photos_only(scene, cameras, out, made=OUT):
    """<out>/<scene>/: a copy of the made scene folder <made>/<scene> with the photos of `cameras` only (the LiDAR, the
    maps and every table whole). Returns {cameras with photos, cameras left out, files}."""
    src, dst = pathlib.Path(made) / scene, pathlib.Path(out) / scene
    if dst.exists():
        raise SceneDataError(f'{dst} exists: remove it first, it is never overwritten')
    if pathlib.Path(out).resolve() == pathlib.Path(made).resolve():
        raise SceneDataError('a folder with cameras left out goes into a folder of its own, not next to the made scenes')
    have = sorted(d.name for d in (src / 'samples').iterdir() if d.name.startswith('CAM_'))
    unknown = [c for c in cameras if c not in have]
    if unknown or not cameras:
        raise SceneDataError(f'cameras {unknown or cameras} not in {src / "samples"} ({have})')
    keep = set(cameras) | {d.name for d in (src / 'samples').iterdir() if not d.name.startswith('CAM_')}
    tmp = dst.parent / f'.{scene}.partial'
    shutil.rmtree(tmp, ignore_errors=True)
    files = 0
    for f in sorted(src.rglob('*')):
        rel = f.relative_to(src)
        if f.is_dir() or (rel.parts[0] == 'samples' and rel.parts[1] not in keep):
            continue
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, tmp / rel)
        files += 1
    tmp.rename(dst)
    return {'folder': str(dst), 'photos': list(cameras), 'left_out': [c for c in have if c not in cameras], 'files': files}


def cameras_only(scene, cameras, out, made=OUT):
    """<out>/<scene>/: the made scene folder <made>/<scene> with the cameras named only (their photos and rows; the LiDAR
    and the annotations whole). Returns a summary."""
    src, dst = pathlib.Path(made) / scene, pathlib.Path(out) / scene
    if dst.exists():
        raise SceneDataError(f'{dst} exists: remove it first, it is never overwritten')
    if pathlib.Path(out).resolve() == pathlib.Path(made).resolve():
        raise SceneDataError('a folder with cameras left out goes into a folder of its own, not next to the made scenes')
    t = {f.stem: json.loads(f.read_text()) for f in (src / VERSION).glob('*.json')}
    channel = lambda r: r['filename'].split('/')[1]  # noqa: E731  samples/<channel>/<file>
    have = sorted({channel(r) for r in t['sample_data'] if channel(r).startswith('CAM_')})
    if not cameras or [c for c in cameras if c not in have]:
        raise SceneDataError(f'cameras {cameras} not all in {src} ({have})')
    sd = [r for r in t['sample_data'] if not channel(r).startswith('CAM_') or channel(r) in cameras]
    cal = {r['token']: r for r in t['calibrated_sensor']}
    used_cal = {r['calibrated_sensor_token'] for r in sd}
    used_pose = {r['ego_pose_token'] for r in sd}
    t.update(sample_data=sd, calibrated_sensor=[r for r in t['calibrated_sensor'] if r['token'] in used_cal],
             ego_pose=[r for r in t['ego_pose'] if r['token'] in used_pose],
             sensor=[s for s in t['sensor'] if s['token'] in {cal[c]['sensor_token'] for c in used_cal}])
    tmp = dst.parent / f'.{scene}.partial'
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / VERSION).mkdir(parents=True)
    for table, rows in t.items():
        with open(tmp / VERSION / f'{table}.json', 'w') as f:
            json.dump(rows, f)
    shutil.copyfile(src / 'LICENSE', tmp / 'LICENSE')
    files = [m['filename'] for m in t['map']] + [r['filename'] for r in sd]
    for rel in files:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, tmp / rel)
    tmp.rename(dst)
    return {'folder': str(dst), 'cameras': list(cameras), 'left_out': [c for c in have if c not in cameras], 'files': len(files) + 1,
            'rows': {k: len(t[k]) for k in ('sample_data', 'calibrated_sensor', 'ego_pose', 'sensor')}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--scene', action='append', required=True, help='scene name, e.g. scene-0230 or Town01_150 (repeatable)')
    ap.add_argument('--trainval', default=str(TRAINVAL))
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--photos', nargs='+', help='keep the photos of these cameras only, in a copy of the made scene folder')
    ap.add_argument('--cameras', nargs='+', help='keep these cameras only (photos and rows; LiDAR and annotations whole)')
    ap.add_argument('--made', default=str(OUT), help='with --photos or --cameras: the folder of made scenes to cut from '
                                                     '(nuScenes\' by default; an SS3DM one for its sequences)')
    a = ap.parse_args()
    try:
        if a.cameras:
            print(json.dumps([cameras_only(s, a.cameras, a.out, a.made) for s in a.scene], indent=1))
            return
        if a.photos:
            print(json.dumps([photos_only(s, a.photos, a.out, a.made) for s in a.scene], indent=1))
            return
        print(json.dumps(make(a.scene, a.trainval, a.out), indent=1))
    except SceneDataError as e:
        raise SystemExit(f'scene_data: {e}')


if __name__ == '__main__':
    main()
