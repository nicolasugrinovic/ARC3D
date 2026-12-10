"""ingest: nuScenes scene → world frame, fused static LiDAR, exact cameras, render schedule, input identity.

    python -m toolkit.ingest --dataset <the scene's data folder> --out RUN_DIR
                             [--config config/ingest_defaults.json] [--no-evidence]

Writes into RUN_DIR (never overwrites):
    derived/geometry/world_v001.json, fusion_frames_v001.json, static_fused_v001.npz
    derived/cameras/camera_specs_v001.json, render_schedule_v001.json (camera_rig_v001.json: cameras without photos)
    derived/input_identity_v001.json
    derived/geometry/source_contact_sheet_v001.jpg/.json, fused_diagnostics_v001.png   (evidence)
    logs/main_logs.txt

Constants come from the config; paths and logging are arguments.

SS3DM (a CARLA sequence converted to nuScenes tables, told apart by its log): the drive is thinned to every
`ss3dm.sample_stride`-th sample (150 frames at 10 Hz -> 38 at 2.5 Hz), each camera frame keeping its number in the
source sequence (`source_index`, which names outdoor3D's masks), and the world origin is lowered by the measured height
of the road below the ego pose (`ego_height_m`: the converted ego frame is the LiDAR's, 2.3 m up), so z = 0 is the road
as on nuScenes. SS3DM's LiDAR also returns the ego car's own body (up to 3.1 m behind the sensor), so its fusion drops
returns within `ss3dm.ego_radius_min_m` of the ego instead of `fusion.ego_radius_min_m`. Global poses are unchanged.

KITTI-360 (a clip converted to nuScenes tables, told apart by its log): its ego frame is the vehicle's GPS/IMU, about
0.7 m above the road, so the world origin is lowered by the measured height of the road below the ego pose
(`ego_height_m`, in `kitti360.height_bin_m` bins of the returns between `kitti360.ego_radius_min_m` and
`ground.path_distance_m` around it), as for SS3DM. Its keyframes are already 2 Hz in the data (nothing thinned), and its
LiDAR does not see the car, so the fusion keeps `fusion.ego_radius_min_m`.

Cameras: the rig is every camera of the data's calibration: those of `cameras.order` in that order, then any other
camera in the calibration's order (KITTI-360's CAM_FRONT_STEREO).

Rigid world (feature `rigid_world`): nuScenes ego poses have z = 0, so on a slope each frame places the same ground at a
different height. With the feature on, ingest first fits one height and tilt correction per LiDAR keyframe from the
ground the sweeps share (toolkit/rigid_world.py), writes it to derived/geometry/pose_corrections_v001.json, and applies
it to the sweeps before fusion, to the cameras (interpolated to each exposure) and to every annotation
(derived/geometry/annotations_v001.json). The ground fit then follows the corrected drive (its height band and the road
profile are taken around the ego path, not around z = 0). With the feature off, the outputs are unchanged.

Cameras without photos: the rig is every camera of the data's calibration (in the configured order); a camera has photos
when its keyframe photos are in the data. The camera specs hold the cameras with photos, so every tool that reads photos
sees only those; when some cameras have none, the whole rig goes to derived/cameras/camera_rig_v001.json (the same per
camera, with `photos`), which the build, the full render, the videos, the GLB and the delivery use
(toolkit.runtime.camera_rig). The render schedule covers the rig. With photos for every camera, nothing changes (no rig
file).

Measured ground (feature `measured_ground`): the road then follows the terrain, not one plane, so ingest also fits a
road-level height grid to the fused LiDAR (toolkit/ground.py), writes it to derived/geometry/ground_surface_v001.json
and names it in world_v001.json (`ground_surface`, with the fit's report in `ground_surface_fit`). Every tool and build
module reads the ground through toolkit.ground.Ground. Without the feature, there is no surface and Ground evaluates the
plane.
"""
import argparse
import hashlib
import json
import math
import pathlib

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from toolkit import ground, rigid_world
from toolkit.runtime import (RunLog, configure_cache, dataset_kind, feature_enabled, require_project, review_frames,
                             write_new_json)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'config' / 'ingest_defaults.json'
PRODUCER = 'toolkit.ingest'


def load_config(path=None):
    return json.loads(pathlib.Path(path or DEFAULT_CONFIG).read_text())


def _rotation_scipy(q):  # fuse_geometry_v001.rotation
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _rotation_explicit(q):  # prepare_cameras_v001.rotation (kept separate: different float path)
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fuse_geometry(data, out_dir, cfg, log, evidence=True, samples=None, lift=0.0, corr=None, surface=False, kind='ss3dm'):
    """LiDAR fusion, street axis, robust ground plane and road profile (fuse_geometry_v001). `samples`: the sample tokens
    kept (SS3DM thinning; None keeps all); `lift`: how far the origin goes below the first ego pose (SS3DM); `corr`: the
    rigid world's corrections (toolkit.rigid_world.Corrections; None: the poses as logged); `surface`: also fit and write
    the measured ground surface (toolkit.ground); `kind`: the dataset a lifted origin is recorded for."""
    fc, gc = cfg['fusion'], cfg['ground']
    if samples is not None:  # SS3DM: leave the ego car's own body out
        fc = dict(fc, ego_radius_min_m=cfg['ss3dm']['ego_radius_min_m'])
    meta = data / 'v1.0-trainval'
    out = out_dir / 'derived' / 'geometry'
    out.mkdir(parents=True, exist_ok=True)
    tables = {name: json.loads((meta / (name + '.json')).read_text()) for name in
              ['sample', 'sample_data', 'sample_annotation', 'ego_pose', 'calibrated_sensor', 'sensor', 'instance', 'category']}
    indexed = {name: {v['token']: v for v in vals} for name, vals in tables.items()}
    sd = tables['sample_data']
    if samples is not None:
        sd = [x for x in sd if x['sample_token'] in samples]
    lidar = sorted([x for x in sd if 'LIDAR_TOP' in x['filename']], key=lambda x: x['timestamp'])
    origin = np.array(indexed['ego_pose'][lidar[0]['ego_pose_token']]['translation'])
    if lift:
        origin = origin - np.array([0, 0, lift])
    track = np.array([indexed['ego_pose'][x['ego_pose_token']]['translation'] for x in lidar]) - origin
    if corr:
        track = np.array([corr.points(p, x['timestamp']) for p, x in zip(track, lidar)])
    centered = track[:, :2] - track[:, :2].mean(0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    if np.dot(axis, track[-1, :2] - track[0, :2]) < 0:
        axis = -axis
    lateral = np.array([-axis[1], axis[0]])
    annotations = {x['token']: [] for x in tables['sample']}
    for a in tables['sample_annotation']:
        annotations[a['sample_token']].append(a)
    frames, allpts, allint = [], [], []
    log('geometry', 'fusion_start', source_scans=len(lidar), origin=origin.tolist())
    margin = np.array(fc['annotation_margin_m'])
    for k, rec in enumerate(lidar):
        raw = np.fromfile(data / rec['filename'], dtype=np.float32).reshape(-1, 5)
        cal = indexed['calibrated_sensor'][rec['calibrated_sensor_token']]
        pose = indexed['ego_pose'][rec['ego_pose_token']]
        pts = (raw[:, :3] @ _rotation_scipy(cal['rotation']).T + np.array(cal['translation'])) @ \
            _rotation_scipy(pose['rotation']).T + np.array(pose['translation']) - origin
        keep = np.ones(len(pts), dtype=bool)
        for a in annotations[rec['sample_token']]:
            # Remove every annotated foreground instance, including excluded people/cyclists.
            local = (pts - (np.array(a['translation']) - origin)) @ _rotation_scipy(a['rotation'])
            dims = np.array([a['size'][1], a['size'][0], a['size'][2]])
            keep &= ~np.all(np.abs(local) < (dims / 2 + margin), axis=1)
        keep &= np.isfinite(pts).all(1) & (np.linalg.norm(pts[:, :2] - track[k, :2], axis=1) > fc['ego_radius_min_m']) & \
            (np.linalg.norm(pts[:, :2] - track[k, :2], axis=1) < fc['ego_radius_max_m'])
        allpts.append((corr.points(pts[keep], rec['timestamp']) if corr else pts[keep]).astype(np.float32))
        allint.append(raw[keep, 3])
        frames.append(dict(sample_token=rec['sample_token'], timestamp=rec['timestamp'], raw_points=len(raw),
                           retained_static_points=int(keep.sum()), ego_local=track[k].tolist()))
    pts = np.concatenate(allpts)
    inten = np.concatenate(allint)
    keys = np.floor(pts / fc['voxel_m']).astype(np.int32)
    _, inds, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    pts = pts[inds]
    inten = inten[inds]
    # Ground fit near driven path, with repeated robust least-squares rejection.
    distance, nearest = cKDTree(track[:, :2]).query(pts[:, :2])
    road = track[:, 2] - lift if corr else np.zeros(len(track))  # the road's height under each ego position
    rel = pts[:, 2] - road[nearest]
    gmask = (distance < gc['path_distance_m']) & (rel > -gc['z_band_m']) & (rel < gc['z_band_m'])
    gp = pts[gmask]
    coeff = np.array([0, 0, 0.])
    inliers = np.ones(len(gp), dtype=bool)
    for _ in range(gc['iterations']):
        coeff = np.linalg.lstsq(np.c_[gp[inliers, :2], np.ones(inliers.sum())], gp[inliers, 2], rcond=None)[0]
        residual = gp[:, 2] - np.c_[gp[:, :2], np.ones(len(gp))] @ coeff
        inliers = np.abs(residual) < max(gc['inlier_floor_m'], gc['inlier_mad_factor'] *
                                         np.median(np.abs(residual[inliers] - np.median(residual[inliers]))))
    # Measured road profile at every ego position. Median near-path points limits sidewalks.
    ground_profile = []
    for k, p in enumerate(track):
        ref = road[k] if corr else gp[:, :2] @ coeff[:2] + coeff[2]  # rigid world: around the drive, not the plane
        near = (np.linalg.norm(gp[:, :2] - p[:2], axis=1) < gc['profile_radius_m']) & \
            (np.abs(gp[:, 2] - ref) < gc['profile_band_m'])
        fallback = road[k] if corr else float(np.r_[p[:2], 1] @ coeff)
        ground_profile.append(dict(x=float(p[0]), y=float(p[1]),
                                   z=float(np.median(gp[near, 2])) if near.any() else float(fallback),
                                   point_count=int(near.sum()), evidence='LiDAR'))
    world = dict(schema='world-v001', origin_global=origin.tolist(),
                 coordinate_convention='nuScenes global XYZ minus origin; metres; Z up' if not lift else
                 'nuScenes global XYZ minus origin (the first LiDAR ego pose lowered to the road by ego_height_m); metres; Z up',
                 street_axis_xy=axis.tolist(), street_lateral_xy=lateral.tolist(),
                 street_axis_evidence=f'PCA of all {len(lidar)} calibrated LiDAR ego positions; sign follows travel',
                 ground_plane_z_from_local_xy=coeff.tolist(), ground_fit_points=int(inliers.sum()),
                 ground_rmse_m=float(np.sqrt(np.mean(residual[inliers] ** 2))), ground_profile=ground_profile,
                 ego_path_local=track.tolist(), frame_count=len(lidar), timestamp_first_us=lidar[0]['timestamp'],
                 timestamp_last_us=lidar[-1]['timestamp'], static_voxels=len(pts),
                 raw_static_points=sum(x['retained_static_points'] for x in frames),
                 bounds=np.percentile(pts, [.2, 99.8], axis=0).tolist(), evidence='LiDAR', confidence=.95)
    if corr:
        world.update(coordinate_convention=world['coordinate_convention'] + '; each LiDAR keyframe\'s height and tilt '
                     'corrected from the LiDAR (rigid world, ' + rigid_world.CORRECTIONS + ')',
                     pose_corrections=rigid_world.CORRECTIONS)
    if samples is not None or lift:
        world.update(dataset=kind, ego_height_m=round(float(lift), 4), kept_samples=len(lidar),
                     source_samples=len(tables['sample']))
        if kind == 'ss3dm':
            world.update(sample_stride=cfg['ss3dm']['sample_stride'])
    if surface:
        prof = np.array([[p['x'], p['y'], p['z']] for p in ground_profile])
        grid = ground.fit(pts, prof, coeff, cfg['ground_surface'])
        write_new_json(out_dir / ground.SURFACE, {'producer': PRODUCER, **grid})
        world.update(ground_surface=ground.SURFACE, ground_surface_fit=grid['fit'])
        log('geometry', 'ground_surface', output=ground.SURFACE, shape=grid['shape'], cell_m=grid['cell_m'], **grid['fit'])
    write_new_json(out / 'world_v001.json', world)
    write_new_json(out / 'fusion_frames_v001.json', frames)
    npz = out / 'static_fused_v001.npz'
    if npz.exists():
        raise FileExistsError(npz)
    np.savez_compressed(npz, points=pts, intensity=inten, observation_count=counts, origin=origin,
                        street_axis=axis, lateral=lateral, ground_coeff=coeff)
    log('geometry', 'fusion_complete', outputs=['derived/geometry/world_v001.json', 'derived/geometry/static_fused_v001.npz'],
        static_voxels=len(pts), ground_rmse=world['ground_rmse_m'], ground_coeff=coeff.tolist(), street_axis=axis.tolist())
    if evidence:
        _evidence_views(data, out, sd, pts, track, axis, lateral, coeff, cfg, log)
    return world


def _evidence_views(data, out, sd, pts, track, axis, lateral, coeff, cfg, log):
    """Contact sheet of source frames and a fused-LiDAR diagnostic plot, for human review only."""
    from PIL import Image, ImageDraw
    cams = [c for c in rig_order(data, cfg['evidence']['cameras']) if _has_photos(data, [x for x in sd if '/' + c + '/' in x['filename']])]
    columns = max(len(review_frames(sum('/' + cam + '/' in x['filename'] for x in sd))) for cam in cams)
    canvas = Image.new('RGB', (480 * columns, len(cams) * 294), (26, 28, 32))
    draw = ImageDraw.Draw(canvas)
    review = []
    for row, cam in enumerate(cams):
        records = sorted([x for x in sd if '/' + cam + '/' in x['filename']], key=lambda x: x['timestamp'])
        idx = review_frames(len(records))
        for col, k in enumerate(idx):
            rec = records[k]
            im = Image.open(data / rec['filename'])
            im.thumbnail((480, 270))
            canvas.paste(im, (col * 480, row * 294 + 24))
            draw.text((col * 480 + 5, row * 294 + 4), f'{cam} index {k} timestamp {rec["timestamp"]}', fill='white')
            review.append(dict(camera=cam, index=k, filename=rec['filename']))
    canvas.save(out / 'source_contact_sheet_v001.jpg', quality=94)
    write_new_json(out / 'source_contact_sheet_v001.json', review)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st = pts[:, :2] @ np.stack([axis, lateral], axis=1)
    z = pts[:, 2] - (pts[:, :2] @ coeff[:2] + coeff[2])
    fig, axs = plt.subplots(2, 1, figsize=(18, 16), gridspec_kw={'height_ratios': [1.3, 1]})
    sample = np.arange(0, len(pts), max(1, len(pts) // 250000))
    sc = axs[0].scatter(st[sample, 0], st[sample, 1], c=z[sample], s=.4, cmap='turbo', vmin=0, vmax=22)
    ego_st = track[:, :2] @ np.stack([axis, lateral], axis=1)
    axs[0].plot(ego_st[:, 0], ego_st[:, 1], 'k.-')
    axs[0].set_aspect('equal')
    axs[0].set(xlabel='Along street (m)', ylabel='Left across street (m)', xlim=(-55, 165), ylim=(-85, 85))
    axs[0].grid()
    fig.colorbar(sc, ax=axs[0], label='Height above fitted road (m)')
    axs[1].scatter(st[sample, 0], z[sample], c=st[sample, 1], s=.5, cmap='coolwarm', vmin=-30, vmax=30)
    axs[1].set(xlabel='Along street (m)', ylabel='Height above road (m)', xlim=(-55, 165), ylim=(-1, 40))
    axs[1].grid()
    fig.tight_layout()
    fig.savefig(out / 'fused_diagnostics_v001.png', dpi=130)
    plt.close(fig)
    log('geometry', 'evidence_views_written',
        outputs=['derived/geometry/source_contact_sheet_v001.jpg', 'derived/geometry/fused_diagnostics_v001.png'])


def rig_order(data, order):
    """The data's cameras: those of `order` (the configured order) that the calibration has, then the calibration's
    other cameras in its own order (KITTI-360's CAM_FRONT_STEREO). nuScenes: `order`'s six."""
    meta = pathlib.Path(data) / 'v1.0-trainval'
    sensors = {r['token']: r['channel'] for r in json.loads((meta / 'sensor.json').read_text())}
    calibrated = []
    for r in json.loads((meta / 'calibrated_sensor.json').read_text()):
        ch = sensors[r['sensor_token']]
        if ch.startswith('CAM_') and ch not in calibrated:
            calibrated.append(ch)
    return [ch for ch in order if ch in calibrated] + [ch for ch in calibrated if ch not in order]


def _has_photos(data, rows):
    """Whether a camera's keyframe photos are in the data: all of them, or none (a camera left out); some missing is an
    error."""
    there = [(pathlib.Path(data) / r['filename']).is_file() for r in rows]
    if any(there) and not all(there):
        raise ValueError(f'{sum(not x for x in there)} of {len(there)} photos of {rows[0]["filename"].split("/")[1]} are missing')
    return bool(there) and all(there)


def prepare_cameras(data, out_dir, cfg, log, samples=None, lift=0.0, corr=None):
    """Exact per-exposure camera poses, intrinsics and the render schedule (prepare_cameras_v001). `samples`, `lift`,
    `corr`: as fuse_geometry's (the correction interpolated to each exposure's time); with `samples`, each frame records
    its number in the source sequence (source_index)."""
    cc = cfg['cameras']
    d = data / 'v1.0-trainval'
    tables = {n: json.loads((d / (n + '.json')).read_text()) for n in ['sample_data', 'calibrated_sensor', 'sensor', 'ego_pose']}
    indexed = {n: {r['token']: r for r in rows} for n, rows in tables.items() if n != 'sample_data'}

    def channel(row):
        return indexed['sensor'][indexed['calibrated_sensor'][row['calibrated_sensor_token']]['sensor_token']]['channel']
    every = sorted([r for r in tables['sample_data'] if channel(r).startswith('CAM_')], key=lambda r: r['timestamp'])
    source = {r['token']: i for ch in {channel(r) for r in every} for i, r in enumerate(x for x in every if channel(x) == ch)}
    kept = tables['sample_data'] if samples is None else [r for r in tables['sample_data'] if r['sample_token'] in samples]
    lidar = sorted([r for r in kept if channel(r) == 'LIDAR_TOP'], key=lambda r: r['timestamp'])
    origin = np.array(indexed['ego_pose'][lidar[0]['ego_pose_token']]['translation'])
    if lift:
        origin = origin - np.array([0, 0, lift])
    rows = sorted([r for r in kept if channel(r).startswith('CAM_')], key=lambda r: r['timestamp'])
    t0 = min(r['timestamp'] for r in rows)
    fps = cc['fps']
    order = [ch for ch in rig_order(data, cc['order']) if any(channel(r) == ch for r in rows)]  # the rig
    photos = [ch for ch in order if _has_photos(data, [r for r in rows if channel(r) == ch])]
    if not photos:
        raise ValueError(f'no camera has its photos in {data}')
    n_key = len([r for r in rows if channel(r) == order[0]])
    out = {'schema': 'independent_camera_specs_v001', 'producer': PRODUCER, 'world_origin': origin.tolist(),
           'world_axes': 'nuScenes global, origin subtracted', 't0_us': t0, 'fps': fps,
           'source_cadence': f'{n_key} available keyframes per camera; no intermediate images supplied',
           'camera_order': order, 'cameras': {},
           'evidence': {'source': 'LiDAR / calibrated_sensor + ego_pose + sample_data', 'confidence': 1.0}}
    for ch in order:
        rr = [r for r in rows if channel(r) == ch]
        cam = {'width': rr[0]['width'], 'height': rr[0]['height'], 'frames': []}
        for i, r in enumerate(rr):
            cs = indexed['calibrated_sensor'][r['calibrated_sensor_token']]
            ego = indexed['ego_pose'][r['ego_pose_token']]
            rg = _rotation_explicit(ego['rotation'])
            rc = rg @ _rotation_explicit(cs['rotation'])
            loc = rg @ cs['translation'] + np.array(ego['translation']) - origin
            pose = np.eye(4)
            pose[:3, :3] = rc
            pose[:3, 3] = loc
            if corr:
                pose = corr.matrix(r['timestamp']) @ pose
            cam['frames'].append({'index': i, 'sample_token': r['sample_token'], 'sample_data_token': r['token'],
                                  'timestamp_us': r['timestamp'], 'time_s': (r['timestamp'] - t0) / 1e6,
                                  'blender_frame': 1 + (r['timestamp'] - t0) * fps / 1e6, 'filename': r['filename'],
                                  'K': cs['camera_intrinsic'], 'world_from_cv': pose.tolist(),
                                  'calibrated_sensor_token': r['calibrated_sensor_token'], 'ego_pose_token': r['ego_pose_token'],
                                  'evidence': 'calibrated_sensor + ego_pose' + (' + rigid world' if corr else ''),
                                  'confidence': 1.0,
                                  **({'source_index': source[r['token']]} if samples is not None else {})})
        diffs = np.diff([r['timestamp'] for r in rr]).astype(float) / 1e6
        cam['cadence_s'] = {'min': float(diffs.min()), 'median': float(np.median(diffs)), 'max': float(diffs.max()),
                            'average_fps': float(1 / diffs.mean())}
        out['cameras'][ch] = cam
    if corr:
        out['world_axes'] += '; each exposure corrected by the rigid world (' + rigid_world.CORRECTIONS + ')'
        out['pose_corrections'] = rigid_world.CORRECTIONS
    if samples is not None:
        out['thinned'] = {'sample_stride': cfg['ss3dm']['sample_stride'], 'source_keyframes_per_camera':
                          len([r for r in every if channel(r) == order[0]]), 'kept_per_camera': n_key,
                          'note': 'frames keep their number in the source sequence as source_index (names outdoor3D masks)'}
    out['duration_s'] = max(r['time_s'] for c in out['cameras'].values() for r in c['frames'])
    out['frame_end'] = math.ceil(1 + out['duration_s'] * fps)
    target = out_dir / 'derived' / 'cameras' / 'camera_specs_v001.json'
    rig = out
    if photos != order:  # cameras without photos: the specs hold those with photos, the rig all
        rig = dict(out, cameras={ch: dict(c, photos=ch in photos) for ch, c in out['cameras'].items()}, photo_cameras=photos)
        rig_file = out_dir / 'derived' / 'cameras' / 'camera_rig_v001.json'
        write_new_json(rig_file, rig)
        out = dict(out, camera_order=photos, cameras={ch: out['cameras'][ch] for ch in photos},
                   rig={'file': str(rig_file.relative_to(out_dir)), 'camera_order': order,
                        'without_photos': [ch for ch in order if ch not in photos]})
        log('calibration', 'camera_rig_prepared', output=str(rig_file), rig=order, photo_cameras=photos)
    write_new_json(target, out)
    schedule = {'producer': PRODUCER, 'camera_specs': str((rig_file if rig is not out else target).relative_to(out_dir)),
                'camera_order': order,
                'entries': [dict(camera=ch, index=f['index'], timestamp_us=f['timestamp_us'], blender_frame=f['blender_frame'],
                                 source=f['filename'], output=cc['render_output_pattern'].format(camera=ch, index=f['index']),
                                 width=c['width'], height=c['height'])
                            for ch, c in rig['cameras'].items() for f in c['frames']]}
    sched = out_dir / 'derived' / 'cameras' / 'render_schedule_v001.json'
    write_new_json(sched, schedule)
    log('calibration', 'camera_specs_prepared', outputs=[str(target), str(sched)], origin=origin.tolist(), t0_us=t0,
        duration_s=out['duration_s'], image_count=sum(len(c['frames']) for c in out['cameras'].values()),
        cadence={ch: c['cadence_s'] for ch, c in out['cameras'].items()})
    return out


def rigid_world_corrections(data, out_dir, cfg, log, samples=None, lift=0.0):
    """Fit the rigid world's corrections, write them and the corrected annotations; return them."""
    meta = data / 'v1.0-trainval'
    sd = json.loads((meta / 'sample_data.json').read_text())
    poses = {r['token']: r for r in json.loads((meta / 'ego_pose.json').read_text())}
    first = min((r for r in sd if 'LIDAR_TOP' in r['filename'] and (samples is None or r['sample_token'] in samples)),
                key=lambda r: r['timestamp'])
    origin = np.array(poses[first['ego_pose_token']]['translation']) - np.array([0, 0, lift])
    report, corr = rigid_world.measure(data, origin, cfg, samples)
    out = out_dir / 'derived' / 'geometry'
    out.mkdir(parents=True, exist_ok=True)
    write_new_json(out / 'pose_corrections_v001.json', {'producer': PRODUCER, 'origin_global': origin.tolist(), **report})
    write_new_json(out / 'annotations_v001.json', {'producer': PRODUCER, **rigid_world.corrected_annotations(data, origin, corr)})
    log('geometry', 'rigid_world', outputs=[rigid_world.CORRECTIONS, rigid_world.ANNOTATIONS], **report['summary'],
        flags=report['flags'])
    return corr


def kept_samples(data, cfg):
    """SS3DM: the tokens of every `ss3dm.sample_stride`-th sample, the first included."""
    samples = sorted(json.loads((data / 'v1.0-trainval' / 'sample.json').read_text()), key=lambda s: s['timestamp'])
    return {s['token'] for s in samples[::cfg['ss3dm']['sample_stride']]}


def ego_height(data, cfg, samples, section='ss3dm'):
    """SS3DM and KITTI-360 (`section`): how far the road is below the ego pose (SS3DM's converted ego frame is the
    LiDAR's, KITTI-360's the GPS/IMU's). The most common height below the ego, in `<section>.height_bin_m` bins, of the
    kept sweeps' returns (`samples`; None: all) between `<section>.ego_radius_min_m` (the ego car's own body is inside it)
    and `ground.path_distance_m` around it (nearer, the LiDAR hardly reaches the road)."""
    meta = data / 'v1.0-trainval'
    tables = {n: {r['token']: r for r in json.loads((meta / f'{n}.json').read_text())} for n in ('calibrated_sensor', 'ego_pose')}
    sd = json.loads((meta / 'sample_data.json').read_text())
    lo, hi = cfg[section]['ego_radius_min_m'], cfg['ground']['path_distance_m']
    heights = []
    for rec in sd:
        if 'LIDAR_TOP' not in rec['filename'] or (samples is not None and rec['sample_token'] not in samples):
            continue
        raw = np.fromfile(data / rec['filename'], dtype=np.float32).reshape(-1, 5)
        cal, pose = tables['calibrated_sensor'][rec['calibrated_sensor_token']], tables['ego_pose'][rec['ego_pose_token']]
        rel = (raw[:, :3] @ _rotation_scipy(cal['rotation']).T + np.array(cal['translation'])) @ \
            _rotation_scipy(pose['rotation']).T
        r = np.linalg.norm(rel[:, :2], axis=1)
        heights.append(rel[(r > lo) & (r < hi) & (rel[:, 2] < 0), 2])
    z = np.concatenate(heights)
    step = cfg[section]['height_bin_m']
    counts, edges = np.histogram(z, bins=np.arange(z.min(), step, step))
    return round(float(-(edges[counts.argmax()] + step / 2)), 4)


def record_input_identity(data, out_dir, log):
    """Hash the metadata tables and list source files with sizes (record_input_identity_v001)."""
    rows = [{'path': str(f.relative_to(data)), 'bytes': f.stat().st_size, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()}
            for f in sorted((data / 'v1.0-trainval').glob('*.json'))]
    files = [{'path': str(f.relative_to(data)), 'bytes': f.stat().st_size}
             for f in sorted((data / 'samples').rglob('*')) if f.is_file()]
    report = {'data_link': str(data), 'resolved_target': str(data.resolve()), 'source_untouched': True,
              'metadata': rows, 'source_observations': files,
              'source_file_inventory_sha256': hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
              'scope': 'Metadata hash plus file names and byte sizes; no assertion of reconstruction fidelity.'}
    out = out_dir / 'derived' / 'input_identity_v001.json'
    write_new_json(out, report)
    log('setup', 'input_identity', output=out, metadata_files=len(rows), observations=len(files))
    return report


def ingest(dataset_dir, out_dir, config=None, evidence=True):
    """Run the whole ingest step. Returns a short summary (the details are in the written files)."""
    data, out_dir = pathlib.Path(dataset_dir), pathlib.Path(out_dir)
    if not (data / 'v1.0-trainval').is_dir():
        raise FileNotFoundError(f'{data} has no v1.0-trainval/ metadata folder')
    configure_cache()
    cfg = load_config(config)
    log = RunLog(out_dir / 'logs' / 'main_logs.txt', PRODUCER)
    log('ingest', 'start', dataset=str(data), out=str(out_dir), config=str(config or DEFAULT_CONFIG))
    try:
        identity = record_input_identity(data, out_dir, log)
        samples, lift, kind = None, 0.0, dataset_kind(data)
        if kind == 'ss3dm':
            samples = kept_samples(data, cfg)
            lift = ego_height(data, cfg, samples)
            log('ingest', 'ss3dm', sample_stride=cfg['ss3dm']['sample_stride'], kept_samples=len(samples), ego_height_m=lift)
        elif kind == 'kitti360':  # the GPS/IMU ego frame, above the road
            lift = ego_height(data, cfg, None, section='kitti360')
            log('ingest', 'kitti360', ego_height_m=lift)
        corr = None
        if feature_enabled(rigid_world.FEATURE, out_dir):
            corr = rigid_world_corrections(data, out_dir, cfg, log, samples=samples, lift=lift)
        cams = prepare_cameras(data, out_dir, cfg, log, samples=samples, lift=lift, corr=corr)
        world = fuse_geometry(data, out_dir, cfg, log, evidence=evidence, samples=samples, lift=lift, corr=corr,
                              surface=feature_enabled(ground.FEATURE, out_dir), kind=kind)
    except Exception as e:
        log('ingest', 'error', error=f'{type(e).__name__}: {e}')
        raise
    summary = {'out': str(out_dir), 'lidar_frames': world['frame_count'], 'static_voxels': world['static_voxels'],
               'ground_rmse_m': round(world['ground_rmse_m'], 4), 'cameras': len(cams['cameras']),
               'images': sum(len(c['frames']) for c in cams['cameras'].values()), 'duration_s': cams['duration_s'],
               'metadata_files': len(identity['metadata'])}
    if cams.get('rig'):
        summary.update(rig_cameras=len(cams['rig']['camera_order']), cameras_without_photos=cams['rig']['without_photos'])
    if samples is not None:
        summary.update(dataset='ss3dm', ego_height_m=lift, kept_samples=len(samples))
    elif kind == 'kitti360':
        summary.update(dataset='kitti360', ego_height_m=lift)
    if corr:
        summary.update(rigid_world=rigid_world.CORRECTIONS)
    if world.get('ground_surface'):
        summary.update(ground_surface=world['ground_surface'])
    log('ingest', 'complete', **summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description='nuScenes scene → world frame, fused LiDAR, cameras, render schedule')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--config')
    ap.add_argument('--no-evidence', action='store_true', help='skip the review images')
    a = ap.parse_args()
    require_project(a.out)
    print(json.dumps(ingest(a.dataset, a.out, a.config, evidence=not a.no_evidence), indent=2))


if __name__ == '__main__':
    main()
