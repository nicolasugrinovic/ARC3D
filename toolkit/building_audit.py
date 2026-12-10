"""buildings: every building of a built scene against the photos' building masks, per building and per view (feature
`building_audit`).

    astra buildings --run RUN_DIR --blend outputs/scene_0103_vNNN.blend --out outputs/validation/buildings_vNNN.json
                    [--frames CAM:INDEX ...]

The scene is rendered from the source cameras with one flat colour per building and one each for vehicles and the rest
(blender_modules/building_ids_v001.py: buildings are the objects whose root carries `building_id`, or the Architecture
and Landmarks / Far_context collections), in every fifth keyframe and every keyframe with a sky mask (astra segment sky).
Per view, over the pixels where no SAM3 mask shows an occluder (vehicle, person, pole, tree, sign, cone, fence):
  per building  IoU against the photos' building masks matched to it (each mask goes to the built building covering
                most of it, if that covers MATCH_SHARE of it); its photo share (the part of it the masks call building);
                flagged where the photos show none: the part on the sky or road masks over EXTRA_SHARE, or, for a block
                beyond FAR_M (no LiDAR there; its base should hide behind nearer things), the part below the photos'
                lowest building pixel in its columns over BELOW_SHARE (a far block reaching down into the street). Not
                for near buildings: SAM's building masks often stop at the storefronts, so the same measure fires on
                correct façades
  missing       photo building regions that no built object covers (connected, at least MISSING_PX), with the median
                depth of the fused LiDAR there when it has returns; flagged when that is within NEAR_M (a near building,
                not the skyline) or the region covers LARGE_SHARE of the view
  whole view    the buildings' IoU against all the building masks (what grading measures)
Reported, not pass/fail. Writes the report (never overwrites), a review sheet <out>.jpg of the flagged views (green: built
and seen; magenta: built where the photos show something else; red: seen and not built; blue: built on sky or road) and
returns a summary. The audit runs it with the feature on; `astra problems` lists the flags.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

from toolkit import machine
from toolkit import photo_stats as ps
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.building_audit'
FEATURE = 'building_audit'
ROOT = pathlib.Path(__file__).resolve().parents[1]
BLENDER = machine.get('blender')
MODULE = ROOT / 'toolkit' / 'blender_modules' / 'building_ids_v001.py'
RUNNER = ROOT / 'toolkit' / 'blender_run.py'
BUILDING_B = 200
BUILDING_PROMPTS = ('building', 'wall')
OCCLUDER_PROMPTS = ('car', 'truck', 'bus', 'trailer', 'van', 'vehicle', 'motorcycle', 'bicycle', 'pedestrian', 'person', 'pole',
                    'traffic_light', 'traffic_cone', 'tree', 'fence', 'sign', 'traffic_sign', 'street_light')
MIN_PX, MATCH_SHARE, EXTRA_SHARE, EXTRA_PX, MISSING_PX, LOW_IOU = 1500, 0.2, 0.3, 3000, 6000, 0.3
BELOW_PX, BELOW_SHARE, BELOW_MARGIN, FAR_M, BELOW_VIEWS = 1000, 0.08, 6, 60.0, 2
NEAR_M, LARGE_SHARE = 60.0, 0.03  # a missing region is flagged with LiDAR returns within NEAR_M, or over LARGE_SHARE of the view


class BuildingAuditError(RuntimeError):
    pass


def check_frames(run, cams):
    """[(camera, index, step)]: every fifth keyframe, and every keyframe with a sky mask. With the feature sky_hdri,
    only the sky masks astra skyline asked for count (derived/masks/sky/skyline_views.json): astra sky-hdri needs them
    on every keyframe, which would triple the views."""
    steps = {(c, f['index']): st for c, f, st in ps.keyframes(run)}
    sky = run / 'derived' / 'masks' / 'sky'
    skyline = None
    if feature_enabled('sky_hdri', run):
        rec = sky / 'skyline_views.json'
        skyline = {(c, int(i)) for c, i in json.loads(rec.read_text())} if rec.is_file() else set()
    out = []
    for cam, c in cams.items():
        for f in c['frames']:
            st = steps.get((cam, f['index']))
            if st is None:
                continue
            has_sky = any((sky / cam).glob(f'{st}_*.jpg')) if (sky / cam).is_dir() else False
            if skyline is not None:
                has_sky = has_sky and (cam, f['index']) in skyline
            if has_sky or f['index'] % 5 == 0:
                out.append((cam, f['index'], st))
    return out


def render_ids(run, blend, out_dir, frames, log=None, timeout=1800):
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ASTRA_RUN_DIR=str(run), ASTRA_LOG=str(run / 'logs' / 'main_logs.txt'))
    cmd = [BLENDER, '--background', '--factory-startup', str(run / blend), '--python', str(RUNNER), '--', str(MODULE), str(run),
           str(out_dir)] + [f'{c}:{i}' for c, i, _ in frames]
    with (run / 'logs' / 'buildings_render.stdout').open('w') as fh:
        r = subprocess.run(cmd, cwd=run, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    if r.returncode != 0 or not (out_dir / 'ids.json').is_file():
        raise BuildingAuditError(f'building ID render failed (exit {r.returncode}); see logs/buildings_render.stdout')
    return {int(k): v for k, v in json.loads((out_dir / 'ids.json').read_text()).items()}


def photo_masks(run, cam, step, shape):
    """(building instances [(name, mask)], occluders, road, sky) of one photo."""
    from PIL import Image
    load = lambda f: np.asarray(Image.open(f).convert('L').resize((shape[1], shape[0]))) > 127  # noqa: E731
    seg = ps.segmentation(run)
    inst, occ, road = [], np.zeros(shape, bool), np.zeros(shape, bool)
    if seg and (seg / cam).is_dir():
        for d in sorted((seg / cam).iterdir()):
            f = d / f'{step}_{d.name}_mask.jpg'
            if not (d.is_dir() and f.is_file()):
                continue
            prompt = d.name.rsplit('_', 1)[0]
            if prompt in BUILDING_PROMPTS:
                inst.append((d.name, load(f)))
            elif prompt in OCCLUDER_PROMPTS:
                occ |= load(f)
            elif prompt == 'road':
                road |= load(f)
    for pdir in sorted((run / 'derived' / 'masks').glob('*')):
        for f in sorted((pdir / cam).glob(f'{step}_*.jpg')):
            if pdir.name in BUILDING_PROMPTS:
                inst.append((f'{pdir.name}:{f.stem}', load(f)))
            elif pdir.name in OCCLUDER_PROMPTS:
                occ |= load(f)
            elif pdir.name == 'road':
                road |= load(f)
    sky = np.zeros(shape, bool)
    for f in sorted((run / 'derived' / 'masks' / 'sky' / cam).glob(f'{step}_*.jpg')):
        sky |= load(f)
    return inst, occ, road, sky


def depth_image(points, frame, shape, step=4):
    """Nearest fused-LiDAR depth per STEP x STEP block (inf where none)."""
    T, K = np.array(frame['world_from_cv']), np.array(frame['K'])
    c3 = (points - T[:3, 3]) @ T[:3, :3]
    c3 = c3[c3[:, 2] > 0.5]
    uv = c3 @ K.T
    u, v = (uv[:, 0] / uv[:, 2] / step).astype(int), (uv[:, 1] / uv[:, 2] / step).astype(int)
    h, w = shape[0] // step, shape[1] // step
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    d = np.full(h * w, np.inf)
    np.minimum.at(d, v[ok] * w + u[ok], c3[ok, 2])
    return d.reshape(h, w)


def score_view(run, cam, frame, step, png, ids, points):
    import cv2
    from PIL import Image
    rgba = np.asarray(Image.open(png).convert('RGBA'))
    shape = rgba.shape[:2]
    built = rgba[..., 3] > 127
    bld = built & (rgba[..., 2] == BUILDING_B)
    kidx = np.where(bld, rgba[..., 0].astype(int) * 256 + rgba[..., 1].astype(int), 0)
    inst, occ, road, sky = photo_masks(run, cam, step, shape)
    valid = ~occ
    P = np.zeros(shape, bool)
    for _, m in inst:
        P |= m
    P &= valid
    B = bld & valid
    ks, counts = np.unique(kidx[B], return_counts=True)
    vis = {int(k): int(n) for k, n in zip(ks, counts) if k > 0 and n >= MIN_PX}
    assigned = {k: np.zeros(shape, bool) for k in vis}
    for _, m in inst:
        mv = m & valid
        area = mv.sum()
        if area == 0:
            continue
        kk, cc = np.unique(kidx[mv & B], return_counts=True)
        if len(kk) and kk[cc.argmax()] in assigned and cc.max() >= MATCH_SHARE * area:
            assigned[int(kk[cc.argmax()])] |= mv
    rows_ = np.arange(shape[0])[:, None]
    bottom = np.where(P.any(0), (P * rows_).max(0), -1)  # the photos' lowest building pixel per column
    buildings = []
    for k, n in vis.items():
        Bk = (kidx == k) & valid
        Mk = assigned[k]
        on = (Bk & (sky | road)).sum()
        ys, xs = np.nonzero(Bk)
        below = int(((bottom[xs] >= 0) & (ys > bottom[xs] + BELOW_MARGIN) & ~P[ys, xs]).sum())
        box = ids.get(k, {}).get('bbox')
        cam_at = np.array(frame['world_from_cv'])[:3, 3]
        dist = float(np.linalg.norm(cam_at - np.clip(cam_at, box[0], box[1]))) if box else None
        far = dist is not None and dist > FAR_M
        buildings.append({'index': k, 'building_id': ids.get(k, {}).get('building_id', str(k)), 'pixels': n,
                          'iou': round(float((Bk & Mk).sum() / max((Bk | Mk).sum(), 1)), 4),
                          'photo_share': round(float((Bk & P).sum() / n), 4),
                          'on_sky_or_road': round(float(on / n), 4), 'on_sky_or_road_px': int(on),
                          'below_buildings': round(float(below / n), 4), 'below_buildings_px': below,
                          'distance_m': round(dist, 1) if dist is not None else None,
                          'on_sky_or_road_flag': bool(on / n >= EXTRA_SHARE and on >= EXTRA_PX),
                          'below_flag': bool(far and below / n >= BELOW_SHARE and below >= BELOW_PX)})
        buildings[-1]['extra'] = buildings[-1]['on_sky_or_road_flag'] or buildings[-1]['below_flag']
    U = (P & ~built).astype(np.uint8)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(U, connectivity=8)
    dimg = depth_image(points, frame, shape) if points is not None else None
    missing = []
    for j in range(1, nlab):
        x, y, w, h, area = stats[j]
        if area < MISSING_PX:
            continue
        depth = None
        if dimg is not None:
            m4 = lab[::4, ::4] == j
            h4, w4 = min(m4.shape[0], dimg.shape[0]), min(m4.shape[1], dimg.shape[1])
            sub = dimg[:h4, :w4][m4[:h4, :w4]]
            sub = sub[np.isfinite(sub)]
            depth = round(float(np.median(sub)), 1) if len(sub) >= 5 else None
        missing.append({'bbox': [int(x), int(y), int(w), int(h)], 'pixels': int(area), 'share_of_view': round(float(area / U.size), 4),
                        'lidar_depth_m': depth})
    view = {'camera': cam, 'index': frame['index'], 'building_iou': round(float((B & P).sum() / max((B | P).sum(), 1)), 4),
            'photo_building_px': int(P.sum()), 'built_building_px': int(B.sum()), 'buildings': buildings, 'missing': missing,
            'missing_share': round(float((P & ~built).sum() / max(P.sum(), 1)), 4)}
    layers = {'seen': B & P, 'other': B & ~P & ~(sky | road), 'missing': P & ~built, 'sky_road': B & (sky | road)}
    return view, layers


def sheet(run, views, layers, path, n=6):
    import cv2
    from PIL import Image
    flagged = sorted(views, key=lambda v: -(sum(m['pixels'] for m in v['missing']) + sum(b['on_sky_or_road_px'] for b in v['buildings'] if b['extra'])))
    flagged = [v for v in flagged if any(m.get('flagged', True) for m in v['missing']) or any(b['extra'] for b in v['buildings'])][:n]
    tiles = []
    cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
    for v in flagged:
        f = cams[v['camera']]['frames'][v['index']]
        img = np.asarray(Image.open(run / 'data' / f['filename']).convert('RGB')).astype(float) * 0.6
        L = layers[(v['camera'], v['index'])]
        for key, col in (('seen', (40, 220, 60)), ('other', (255, 40, 200)), ('missing', (255, 40, 40)), ('sky_road', (40, 140, 255))):
            img[L[key]] = img[L[key]] * 0.45 + np.array(col) * 0.55
        img = img.clip(0, 255).astype(np.uint8)
        label = f'{v["camera"]} {v["index"]}: IoU {v["building_iou"]:.2f}, missing {len(v["missing"])}, ' \
                f'on sky/road {sum(b["extra"] for b in v["buildings"])}'
        cv2.putText(img, label, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (800, 450)))
    if not tiles:
        return 0
    rows = (len(tiles) + 1) // 2
    out = np.full((rows * 460, 1610, 3), 30, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, 2)
        out[r * 460:r * 460 + 450, c * 810:c * 810 + 800] = t
    Image.fromarray(out).save(path, quality=85)
    return len(tiles)


def check(run_dir, blend, out, frames=None, log=None, keep_renders=False):
    run = pathlib.Path(run_dir).resolve()
    if (run / out).exists():
        raise FileExistsError(f'{out} exists; never overwrite')
    cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
    steps = {(c, f['index']): st for c, f, st in ps.keyframes(run)}
    chosen = [(c, i, steps[(c, i)]) for c, i in frames if (c, i) in steps] if frames else check_frames(run, cams)
    if not chosen:
        raise BuildingAuditError('no keyframe with photo masks to check')
    tmp = run / 'runtime' / 'tmp' / f'building_ids_{pathlib.Path(out).stem}'
    ids = render_ids(run, blend, tmp, chosen, log)
    pts = run / 'derived/geometry/static_fused_v001.npz'
    points = np.load(pts)['points'].astype(float) if pts.is_file() else None
    views, layers = [], {}
    for cam, i, st in chosen:
        v, lay = score_view(run, cam, cams[cam]['frames'][i], st, tmp / f'{cam}_{i:02d}.png', ids, points)
        views.append(v)
        layers[(cam, i)] = lay
    per = {}
    for v in views:
        for b in v['buildings']:
            per.setdefault(b['building_id'], []).append(dict(b, camera=v['camera'], index=v['index']))
    blds = []
    for bid, rows in per.items():
        blds.append({'building_id': bid, 'views': len(rows), 'median_iou': round(float(np.median([r['iou'] for r in rows])), 4),
                     'median_photo_share': round(float(np.median([r['photo_share'] for r in rows])), 4),
                     'sky_or_road_views': [[r['camera'], r['index'], r['on_sky_or_road']] for r in rows if r['on_sky_or_road_flag']],
                     'below_views': [[r['camera'], r['index'], r['below_buildings']] for r in rows if r['below_flag']],
                     'worst': min(rows, key=lambda r: r['iou'])['camera'] + f' {min(rows, key=lambda r: r["iou"])["index"]}'})
    for b in blds:
        b['flagged'] = bool(b['sky_or_road_views'] or len(b['below_views']) >= BELOW_VIEWS)
    blds.sort(key=lambda b: b['median_iou'])
    missing = [dict(m, camera=v['camera'], index=v['index']) for v in views for m in v['missing']]
    for m in missing:
        m['flagged'] = bool((m['lidar_depth_m'] is not None and m['lidar_depth_m'] < NEAR_M) or m['share_of_view'] >= LARGE_SHARE)
    missing.sort(key=lambda m: -m['pixels'])
    summary = {'views': len(views), 'buildings_built': len(ids), 'buildings_seen': len(blds),
               'median_building_iou': round(float(np.median([b['median_iou'] for b in blds])), 4) if blds else None,
               'median_photo_share': round(float(np.median([b['median_photo_share'] for b in blds])), 4) if blds else None,
               'mean_view_iou': round(float(np.mean([v['building_iou'] for v in views])), 4),
               'missing_regions': len(missing), 'missing_flagged': sum(m['flagged'] for m in missing),
               'missing_near': sum(1 for m in missing if m['lidar_depth_m'] is not None and m['lidar_depth_m'] < NEAR_M),
               'extra_buildings': sorted(b['building_id'] for b in blds if b['flagged']),
               'low_iou_buildings': sorted(b['building_id'] for b in blds if b['median_iou'] < LOW_IOU)}
    report = {'producer': PRODUCER, 'blend': blend, 'summary': summary, 'buildings': blds, 'missing': missing, 'views': views,
              'ids': ids}
    write_new_json(run / out, report)
    tiles = sheet(run, views, layers, (run / out).with_suffix('.jpg'))
    report['review_sheet'] = str((run / out).with_suffix('.jpg').relative_to(run)) if tiles else None
    if not keep_renders:
        for f in tmp.glob('*.png'):
            f.unlink()
    if log:
        log('buildings', 'checked', blend=blend, out=out, **{k: v for k, v in summary.items() if not isinstance(v, list)})
    return report


def main():
    ap = argparse.ArgumentParser(description="Every building of a built scene against the photos' building masks")
    ap.add_argument('--run', required=True)
    ap.add_argument('--blend', required=True)
    ap.add_argument('--out', required=True, help='report (outputs/validation/buildings_vNNN.json); never overwritten')
    ap.add_argument('--frames', nargs='+', help='CAM:INDEX views (default: every fifth keyframe and every keyframe with a sky mask)')
    a = ap.parse_args()
    require_project(a.run)
    run = pathlib.Path(a.run).resolve()
    frames = [(x.split(':')[0], int(x.split(':')[1])) for x in a.frames] if a.frames else None
    rep = check(run, a.blend, a.out, frames, RunLog(run / 'logs' / 'main_logs.txt', PRODUCER))
    s = rep['summary']
    print(f'{s["buildings_seen"]} of {s["buildings_built"]} buildings seen in {s["views"]} views: median IoU {s["median_building_iou"]}, '
          f'photo share {s["median_photo_share"]}; {s["missing_flagged"]} photo building regions not built flagged (of '
          f'{s["missing_regions"]}); where the photos show none: {s["extra_buildings"] or "none"}; review sheet {rep["review_sheet"]}')


if __name__ == '__main__':
    sys.exit(main())
