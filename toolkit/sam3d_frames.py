"""sam3d-frames: for every vehicle in a spec, its views in the source images, ranked by visibility, and the existing SAM3D
assets those views belong to.

    python -m toolkit.sam3d_frames --run RUN_DIR --spec derived/agents/vehicle_specs_v001.json
                                   --out derived/agents/sam3d_frames_v001.json [--workers 6]

For each vehicle and each camera keyframe, the vehicle's box (`dimensions_lwh_m`, its pose at that time) is projected
through the exact camera. Among the tracked segmentation masks of that frame (outdoor3D `01_image_seg`, vehicle classes),
the one that fits the box best is the vehicle's view there:
    coverage  share of the projected box the mask fills (low: occluded or a different object)
    inside    share of the mask inside the box (low: the mask is another object, or two merged)
    mask_px   mask area at the photo's full resolution; truncated: the box leaves the image
A view is `usable_for_generation` when mask_px >= 1500, coverage >= 0.4, inside >= 0.7 and it is not truncated.
Existing assets (outdoor3D `03_assets/.../<group>_<camera>/asset.glb`) are matched asset by asset: each
asset was generated from one view; every vehicle's box is projected into that view and the best fit takes the asset
(IoU > 0.08, mask inside the box > 0.4). A vehicle's assets are ranked by 0.7 x match score + 0.3 x SAM3D's layout IoU.
Per vehicle the out file gives the best views (image, mask, cutout, scores), its matched assets (with turntable and
cutout to look at), and a suggestion:
    reuse <asset>                an existing asset matches this vehicle (look at its turntable before accepting)
    generate from <view>         no asset, but a usable view exists (astra sam3d-generate)
    low visibility               no usable view in any frame (procedural is allowed, with this as its evidence)
Reading only; writes the out file. Never overwrites.
"""
import argparse
import json
import math
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from toolkit.runtime import RunLog, frame_number, outdoor3d_dir, require_project, write_new_json

PRODUCER = 'toolkit.sam3d_frames'
VEHICLE_CLASSES = ('car', 'truck', 'bus', 'trailer', 'construction_vehicle', 'construction', 'van', 'motorcycle', 'bicycle')
W, H = 400, 225                # working resolution (16:9, as the photos); its scale is the photo's width / W
MIN_PX, MIN_COVER, MIN_INSIDE = 1500, 0.4, 0.7
BEST = 8


def _pose_at(v, t):
    """(x, y, centre z, yaw) at time t, or None outside the pose span of a dynamic vehicle."""
    poses = v['poses']
    h = v['dimensions_lwh_m'][2]
    zc = lambda p: p['annotation_center_z'] if 'annotation_center_z' in p else p['location'][2] + h / 2  # noqa: E731
    if v.get('static'):
        p = poses[len(poses) // 2]
        return p['location'][0], p['location'][1], zc(p), p['yaw']
    ts = np.array([p['timestamp_us'] for p in poses], float)
    if t < ts[0] - 2.5e5 or t > ts[-1] + 2.5e5:
        return None
    yaw = np.unwrap([p['yaw'] for p in poses])
    f = lambda arr: float(np.interp(t, ts, arr))  # noqa: E731
    return (f([p['location'][0] for p in poses]), f([p['location'][1] for p in poses]), f([zc(p) for p in poses]), f(yaw))


def _hull(v, pose, frame, S):
    """Filled projected box at 400x225 (bool), and whether it is truncated; None if not in view. S: photo width / W."""
    import cv2
    l, w, h = v['dimensions_lwh_m']
    x, y, zc, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    corners = np.array([[sx * l / 2, sy * w / 2, sz * h / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    world = corners @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [x, y, zc]
    cam = np.linalg.inv(np.array(frame['world_from_cv']))
    pc = (np.c_[world, np.ones(8)] @ cam.T)[:, :3]
    front = pc[:, 2] > 0.5
    if front.sum() < 3:
        return None
    K = np.array(frame['K'], float)
    uv = (pc[front] @ K.T)[:, :2] / pc[front][:, 2:] / S
    truncated = bool(front.sum() < 8 or (uv[:, 0] < 1).any() or (uv[:, 0] > W - 2).any() or (uv[:, 1] < 1).any()
                     or (uv[:, 1] > H - 2).any())
    if uv[:, 0].max() < 0 or uv[:, 0].min() > W or uv[:, 1].max() < 0 or uv[:, 1].min() > H:
        return None
    hull = cv2.convexHull(np.clip(uv, -4 * W, 4 * W).astype(np.float32)).astype(np.int32)
    im = np.zeros((H, W), np.uint8)
    cv2.fillPoly(im, [hull], 1)
    m = im > 0
    return (m, truncated) if m.sum() >= 4 else None


def _load_mask(path):
    from PIL import Image
    with Image.open(path) as im:
        im.draft('L', (W, H))
        return np.asarray(im.convert('L').resize((W, H), Image.Resampling.NEAREST)) > 127


def _camera_job(args):
    """All vehicles x all keyframes of one camera -> {object_name: [view, ...]}."""
    camera, frames, vehicles, seg_dir, objects_json, S = args
    objs = json.loads(objects_json.read_text())
    images = {f['frame_idx']: f for f in objs['frames']}
    by_step = {}
    for d in seg_dir.iterdir():
        if d.is_dir() and d.name.rsplit('_', 1)[0] in VEHICLE_CLASSES:
            for mp in d.glob(f'*_{d.name}_mask.jpg'):
                by_step.setdefault(int(mp.name[:3]), []).append((d.name, mp))
    out = {}
    for fr in frames:
        idx, number = fr['index'], frame_number(fr)  # outdoor3D names its masks by the source keyframe number
        hulls = {}
        for v in vehicles:
            pose = _pose_at(v, fr['timestamp_us'])
            hv = _hull(v, pose, fr, S) if pose else None
            if hv:
                hulls[v['object_name']] = hv
        if not hulls or number not in by_step:
            continue
        masks = {name: _load_mask(mp) for name, mp in by_step[number]}
        for vname, (hull, truncated) in hulls.items():
            harea = hull.sum()
            best = None
            for oname, m in masks.items():
                inter = (m & hull).sum()
                if not inter:
                    continue
                cover, inside = inter / harea, inter / max(1, m.sum())
                score = cover * inside
                if best is None or score > best[0]:
                    best = (score, oname, cover, inside, round(int(m.sum()) * S * S))
            if best is None:
                continue
            score, oname, cover, inside, px = best
            img = images.get(number, {}).get('image', '')
            view = {'camera': camera, 'index': idx, 'sample_data_token': fr['sample_data_token'],
                    'timestamp_us': fr['timestamp_us'], 'segmentation_object': oname,
                    'mask': str(seg_dir / oname / f'{number:03d}_{oname}_mask.jpg'),
                    'cutout': str(seg_dir / oname / f'{number:03d}_{oname}.jpg'),
                    'image': 'data/' + fr['filename'] if 'source_index' in fr else  # SS3DM: outdoor3D names the raw sequence
                    f'data/samples/{camera}/{pathlib.Path(img).name}' if img else fr['filename'],
                    'coverage': round(float(cover), 3), 'inside': round(float(inside), 3), 'mask_px': px,
                    'truncated': truncated, 'score': round(float(score), 4)}
            view['usable_for_generation'] = bool(px >= MIN_PX and cover >= MIN_COVER and inside >= MIN_INSIDE and not truncated)
            out.setdefault(vname, []).append(view)
    return out


def _assets(run):
    """{(camera, per-camera object): (group, asset dir or None)} from the cross-view groups and existing assets."""
    assoc = json.loads((outdoor3d_dir(run, '02_cross_view') / 'associations.json').read_text())
    sel = json.loads((outdoor3d_dir(run, '02_cross_view_selected') / 'selection.json').read_text())
    best_cam = {o['object']: o['camera'] for o in sel['objects']}
    root = outdoor3d_dir(run, '03_assets') / 'assets'
    out = {}
    for g in assoc['groups']:
        d = root / f'{g["group"]}_{best_cam.get(g["group"], "")}'
        asset = str(d) if (d / 'asset.glb').is_file() else None
        for view in g.get('views', []):
            out[(view['camera'], view['object'])] = (g['group'], asset)
    return out


def _asset_matches(vehicles, cams, run):
    """Matching asset by asset: each existing asset was generated from one view
    (run_info.json: camera, frame, mask). Project every vehicle's box into that view; the best fit is
    score = 0.72 * IoU(box, mask) + 0.2 * share of the mask inside the box (the centroid term is left out), accepted when
    the IoU > 0.08 and the share > 0.4. Returns {object_name: [asset match, ...]}."""
    root = outdoor3d_dir(run, '03_assets') / 'assets'
    frames = {ch: {frame_number(f): f for f in c['frames']} for ch, c in cams.items()}  # by source keyframe number
    out = {}
    for d in sorted(root.iterdir()):
        if not (d.name.split('_', 1)[0] in ('car', 'bicycle') and (d / 'asset.glb').is_file() and (d / 'run_info.json').is_file()):
            continue
        info = json.loads((d / 'run_info.json').read_text())
        fr = frames.get(info.get('camera'), {}).get(int(info.get('frame_idx', -1)))
        if not fr or not pathlib.Path(info.get('mask_source', '')).is_file():
            continue
        mask = _load_mask(info['mask_source'])
        best = None
        for v in vehicles:
            pose = _pose_at(v, fr['timestamp_us'])
            hv = _hull(v, pose, fr, cams[info['camera']]['width'] / W) if pose else None
            if not hv:
                continue
            inter = (hv[0] & mask).sum()
            iou = inter / max(1, (hv[0] | mask).sum())
            cover = inter / max(1, mask.sum())
            score = .72 * iou + .2 * cover
            if best is None or score > best[0]:
                best = (score, v['object_name'], iou, cover)
        if best and best[2] > .08 and best[3] > .4:
            layout = json.loads((d / 'layout.json').read_text()) if (d / 'layout.json').is_file() else {}
            liou = float(layout.get('iou') or 0)
            out.setdefault(best[1], []).append({
                'asset_dir': str(d), 'asset_glb': str(d / 'asset.glb'), 'source_camera': info['camera'],
                'source_frame_index': int(info['frame_idx']), 'source_mask': info['mask_source'],
                'turntable': str(d / 'inspect' / 'turntable.png'), 'cutout': str(d / 'cutout.png'),
                'box_iou': round(float(best[2]), 3), 'mask_inside_box': round(float(best[3]), 3),
                'match_score': round(float(best[0]), 4), 'sam3d_layout_iou': liou,
                'rank_score': round(float(best[0]) * .7 + liou * .3, 4)})
    for v in out.values():
        v.sort(key=lambda a: -a['rank_score'])
    return out


def sam3d_frames(run_dir, spec, out, workers=6):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'sam3d_frames_start', spec=spec, out=out)
    try:
        if (run / out).exists():
            raise FileExistsError(f'{out} exists; never overwrite: choose a new --out version')
        vehicles = [v for v in json.loads((run / spec).read_text())['vehicles']
                    if v.get('poses') and v.get('dimensions_lwh_m')]
        cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
        seg = outdoor3d_dir(run, '01_image_seg') / 'segmentation'
        jobs = [(ch, c['frames'], vehicles, seg / ch, seg / ch / 'objects.json', c['width'] / W) for ch, c in cams.items()]
        views = {}
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
            for part in pool.map(_camera_job, jobs):
                for k, vs in part.items():
                    views.setdefault(k, []).extend(vs)
        groups = _assets(run)
        matched = _asset_matches(vehicles, cams, run)
        claimed = {}  # (camera, index, object) -> vehicles whose best view it is
        for name, vs in views.items():
            for x in vs:
                claimed.setdefault((x['camera'], x['index'], x['segmentation_object']), []).append(name)
        result = {}
        for v in vehicles:
            name = v['object_name']
            vs = sorted(views.get(name, []), key=lambda x: -x['score'])
            seen_groups = {}
            for x in vs:
                g, asset = groups.get((x['camera'], x['segmentation_object']), (None, None))
                x['cross_view_group'], x['existing_asset'] = g, asset
                x['shared_with'] = [n for n in claimed[(x['camera'], x['index'], x['segmentation_object'])] if n != name]
                if asset:
                    seen_groups[asset] = seen_groups.get(asset, 0) + 1
            assets = matched.get(name, [])
            usable = [x for x in vs if x['usable_for_generation']]
            if assets:
                suggestion = f'reuse {assets[0]["asset_dir"]}'
            elif usable:
                suggestion = f'generate from {usable[0]["camera"]} frame {usable[0]["index"]}'
            else:
                suggestion = 'low visibility'
            result[name] = {'instance_token': v.get('instance_token'), 'views_seen': len(vs), 'usable_views': len(usable),
                            'max_coverage': max((x['coverage'] for x in vs), default=0.0),
                            'max_mask_px': max((x['mask_px'] for x in vs), default=0),
                            'existing_assets': assets, 'suggestion': suggestion,
                            'groups_seen_in_views': dict(sorted(seen_groups.items(), key=lambda kv: -kv[1])[:5]),
                            'best_views': vs[:BEST], 'best_usable_views': usable[:BEST]}
        counts = {k: sum(r['suggestion'].startswith(k) for r in result.values()) for k in ('reuse', 'generate', 'low visibility')}
        write_new_json(run / out, {'producer': PRODUCER, 'source_spec': spec, 'thresholds': {
            'mask_px': MIN_PX, 'coverage': MIN_COVER, 'inside': MIN_INSIDE}, 'counts': counts, 'vehicles': result})
        summary = {'out': out, 'vehicles': len(result), **counts}
        log('specs', 'sam3d_frames_complete', **summary)
        return summary
    except Exception as e:
        log('specs', 'sam3d_frames_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description="Each vehicle's views ranked by visibility, and its existing SAM3D assets")
    ap.add_argument('--run', required=True)
    ap.add_argument('--spec', required=True, help='vehicle spec with dimensions and poses, relative to the run folder')
    ap.add_argument('--out', required=True, help='e.g. derived/agents/sam3d_frames_v001.json')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(sam3d_frames(a.run, a.spec, a.out, a.workers), indent=2))


if __name__ == '__main__':
    main()
