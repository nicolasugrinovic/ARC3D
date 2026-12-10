"""tree check: every tree of a built scene against the photos' tree masks, per tree and per view (feature
tree_check; reported only).

    python -m toolkit.tree_audit --run RUN_DIR --blend outputs/scene_0076_vNNN.blend --out outputs/validation/trees_vNNN.json

The scene is rendered from the source cameras in every EVERY-th keyframe with one flat colour per tree and one each for
vehicles and the rest (blender_modules/tree_ids_v001.py: trees are the roots built with kind 'tree'). On the photos'
grid (photo_stats.STEP), over the pixels where no photo mask shows a nearer occluder (vehicle, person, pole, sign), the
photos' trees are outdoor3D's (and astra segment's) tree masks:
  whole view   the built trees' IoU against all tree masks
  per tree     each tree mask goes to the built tree covering most of it (MATCH_SHARE of it at least); per view the tree's
               IoU with its masks, its share on any tree mask, and against its masks: the horizontal shift of its centre
               (in metres at the tree's distance), its width and height ratios. Over the views that see it (median):
               flagged shifted (over SHIFT_M), too wide or narrow (WIDE, NARROW), too tall or short (TALL, SHORT), or
               extra (under EXTRA_SHARE of it on tree masks in EXTRA_VIEWS views or more)
  missing      tree masks no built tree covers (under COVER_SHARE of them, at least MISSING_SHARE of the view), with the
               median LiDAR depth there; flagged within NEAR_M (a tree the scene should have)
Writes the report (never overwrites), a review sheet <out>.jpg of the worst views (green: built and seen; red: built
where the photos show no tree; blue: a photo tree not built) and returns a summary. Reported, never pass or fail.
"""
import argparse
import json
import os
import pathlib
import subprocess

import numpy as np

from toolkit import machine, photo_stats as ps
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.tree_audit'
FEATURE = 'tree_check'
ROOT = pathlib.Path(__file__).resolve().parents[1]
BLENDER = machine.get('blender')
MODULE = ROOT / 'toolkit' / 'blender_modules' / 'tree_ids_v001.py'
RUNNER = ROOT / 'toolkit' / 'blender_run.py'
TREE_B = 180
EVERY = 4
TREE_PROMPTS = ('tree',)
OCCLUDER_PROMPTS = ('car', 'truck', 'bus', 'trailer', 'van', 'vehicle', 'motorcycle', 'bicycle', 'pedestrian', 'person', 'pole',
                    'traffic_light', 'traffic_cone', 'sign', 'traffic_sign', 'street_light', 'construction_vehicle')
MIN_PX, MATCH_SHARE = 40, 0.2
SHIFT_M, WIDE, NARROW, TALL, SHORT = 1.0, 1.35, 0.7, 1.25, 0.8
EXTRA_SHARE, EXTRA_VIEWS = 0.2, 2
COVER_SHARE, MISSING_SHARE, NEAR_M = 0.2, 0.004, 40.0


class TreeAuditError(RuntimeError):
    pass


def check_frames(run, every=EVERY):
    return [(c, f['index'], st) for c, f, st in ps.keyframes(run, every)]


def render_ids(run, blend, out_dir, frames, log=None, timeout=1800, kinds=('tree',), label='trees'):
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ASTRA_RUN_DIR=str(run), ASTRA_LOG=str(run / 'logs' / 'main_logs.txt'), ASTRA_ID_KINDS=','.join(kinds))
    cmd = [BLENDER, '--background', '--factory-startup', str(run / blend), '--python', str(RUNNER), '--', str(MODULE), str(run),
           str(out_dir)] + [f'{c}:{i}' for c, i, _ in frames]
    with (run / 'logs' / f'{label}_render.stdout').open('w') as fh:
        r = subprocess.run(cmd, cwd=run, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    if r.returncode != 0 or not (out_dir / 'ids.json').is_file():
        raise TreeAuditError(f'{label} ID render failed (exit {r.returncode}); see logs/{label}_render.stdout')
    return {int(k): v for k, v in json.loads((out_dir / 'ids.json').read_text()).items()}


def photo_masks(run, cam, step, shape, prompts=TREE_PROMPTS):
    """(tree instances [(name, mask)], occluders) of one photo, on the mask grid."""
    from PIL import Image
    load = lambda f: np.asarray(Image.open(f).convert('L').resize((shape[1], shape[0]))) > 127  # noqa: E731
    seg = ps.segmentation(run)
    inst, occ = [], np.zeros(shape, bool)
    if seg and (seg / cam).is_dir():
        for d in sorted((seg / cam).iterdir()):
            f = d / f'{step}_{d.name}_mask.jpg'
            if not (d.is_dir() and f.is_file()):
                continue
            prompt = d.name.rsplit('_', 1)[0]
            if prompt in prompts:
                inst.append((d.name, load(f)))
            elif prompt in OCCLUDER_PROMPTS:
                occ |= load(f)
    for pdir in sorted((run / 'derived' / 'masks').glob('*')):
        for f in sorted((pdir / cam).glob(f'{step}_*.jpg')):
            if pdir.name in prompts:
                inst.append((f'{pdir.name}:{f.stem}', load(f)))
            elif pdir.name in OCCLUDER_PROMPTS:
                occ |= load(f)
    return inst, occ


def _ids(png, shape):
    """Per mask-grid pixel the tree index (0 none) of an ID render."""
    from PIL import Image
    a = np.asarray(Image.open(png).convert('RGBA'))
    a = a[ps.STEP // 2::ps.STEP, ps.STEP // 2::ps.STEP][:shape[0], :shape[1]]
    tree = (a[..., 3] > 0) & (np.abs(a[..., 2].astype(int) - TREE_B) <= 2)
    return np.where(tree, a[..., 0].astype(int) * 256 + a[..., 1].astype(int), 0)


def _depth(frame, xyz):
    T = np.array(frame['world_from_cv'], float)
    return float(((np.asarray(xyz) - T[:3, 3]) @ T[:3, :3])[2])


def _lidar_depth(points, frame, region, step=ps.STEP):
    T, K = np.array(frame['world_from_cv'], float), np.array(frame['K'], float)
    c = (points - T[:3, 3]) @ T[:3, :3]
    ok = c[:, 2] > 0.5
    uv = (c[ok] @ K.T)[:, :2] / c[ok, 2:]
    i, j = (uv[:, 1] / step).astype(int), (uv[:, 0] / step).astype(int)
    inside = (i >= 0) & (i < region.shape[0]) & (j >= 0) & (j < region.shape[1])
    hit = np.zeros(len(i), bool)
    hit[inside] = region[i[inside], j[inside]]
    return float(np.median(c[ok][hit, 2])) if hit.sum() >= 5 else None


def score_view(run, cam, frame, step, png, ids, points, prompts=TREE_PROMPTS):
    tm0 = ps.mask(run, cam, step, prompts)
    if tm0 is None:
        return None
    shape = tm0.shape
    inst, occ = photo_masks(run, cam, step, shape, prompts)
    idm = _ids(png, shape)
    valid = ~occ
    photo = np.zeros(shape, bool)
    for _, m in inst:
        photo |= m
    built = idm > 0
    view_iou = float((built & photo & valid).sum() / max(((built | photo) & valid).sum(), 1))
    fx = float(np.array(frame['K'])[0, 0]) / ps.STEP
    # each photo tree to the built tree covering most of it
    matched = {}
    covered_inst = []
    for name, m in inst:
        ks, n = np.unique(idm[m & valid], return_counts=True)
        best = [(c, k) for k, c in zip(ks, n) if k > 0]
        c, k = max(best) if best else (0, 0)
        cover = c / max((m & valid).sum(), 1)
        covered_inst.append((name, m, cover))
        if k and cover >= MATCH_SHARE:
            matched.setdefault(int(k), np.zeros(shape, bool))
            matched[int(k)] |= m
    trees = {}
    for k in np.unique(idm[idm > 0]):
        mine = (idm == k) & valid
        if mine.sum() < MIN_PX or int(k) not in ids:
            continue
        row = {'pixels': int(mine.sum()), 'on_trees': float((mine & photo).sum() / mine.sum())}
        tgt = matched.get(int(k))
        if tgt is not None and (tgt & valid).sum() >= MIN_PX:
            t = tgt & valid
            row['iou'] = float((mine & t).sum() / max((mine | t).sum(), 1))
            ys, xs = np.nonzero(mine)
            yt, xt = np.nonzero(t)
            depth = max(_depth(frame, ids[int(k)]['crown_centre']), 1.0)
            row['shift_m'] = float((xs.mean() - xt.mean()) / fx * depth)
            row['width_ratio'] = float(np.ptp(xs) + 1) / float(np.ptp(xt) + 1)
            row['height_ratio'] = float(np.ptp(ys) + 1) / float(np.ptp(yt) + 1)
            row['top_px'] = int(ys.min() - yt.min())
        trees[ids[int(k)]['tree_id']] = row
    missing = []
    for name, m, cover in covered_inst:
        mm = m & valid
        if cover >= COVER_SHARE or mm.sum() < MISSING_SHARE * mm.size:
            continue
        ys, xs = np.nonzero(mm)
        missing.append({'camera': cam, 'index': frame['index'], 'mask': name, 'share_of_view': round(float(mm.sum() / mm.size), 4),
                        'bbox': [int(xs.min() * ps.STEP), int(ys.min() * ps.STEP), int((np.ptp(xs) + 1) * ps.STEP),
                                 int((np.ptp(ys) + 1) * ps.STEP)],
                        'lidar_depth_m': _lidar_depth(points, frame, mm)})
    return {'camera': cam, 'index': frame['index'], 'view_iou': round(view_iou, 4), 'trees': trees, 'missing': missing,
            'layers': (built & photo & valid, built & ~photo & valid, photo & ~built & valid)}


def sheet(run, views, path, n=6):
    from PIL import Image
    cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
    worst = sorted([v for v in views if v.get('layers') is not None], key=lambda v: v['view_iou'])[:n]
    tiles = []
    for v in worst:
        fr = cams[v['camera']]['frames'][v['index']]
        ph = np.asarray(Image.open(run / 'data' / fr['filename']).convert('RGB'))
        g = ph[ps.STEP // 2::ps.STEP, ps.STEP // 2::ps.STEP].astype(float) * 0.45
        both, extra, miss = v['layers']
        g = g[:both.shape[0], :both.shape[1]]
        g[both] = (40, 200, 40)
        g[extra] = (230, 40, 40)
        g[miss] = (40, 90, 240)
        tiles.append(Image.fromarray(g.astype(np.uint8)))
    if not tiles:
        return None
    w, h = tiles[0].size
    im = Image.new('RGB', (2 * w, h * ((len(tiles) + 1) // 2)), (255, 255, 255))
    for k, t in enumerate(tiles):
        im.paste(t, ((k % 2) * w, (k // 2) * h))
    im.save(path, quality=85)
    return path.name


def check(run_dir, blend, out, frames=None, log=None, keep_renders=False, kinds=('tree',), prompts=TREE_PROMPTS, label='trees',
          write=True):
    """The tree check (`kinds` tree, `prompts` tree); vegetation_audit runs the same for vegetation."""
    import shutil
    run = pathlib.Path(run_dir).resolve()
    log = log or RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    if (run / out).exists():
        raise TreeAuditError(f'{out} exists; never overwrite: choose a new version')
    frames = frames or check_frames(run)
    cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
    tmp = run / 'runtime' / (f'{label}_ids_' + pathlib.Path(out).stem)
    ids = render_ids(run, blend, tmp, frames, log, kinds=kinds, label=label)
    points = np.load(run / 'derived/geometry/static_fused_v001.npz')['points']
    views = []
    for cam, index, step in frames:
        png = tmp / f'{cam}_{index:02d}.png'
        if png.is_file():
            r = score_view(run, cam, cams[cam]['frames'][index], step, png, ids, points, prompts)
            if r is not None:
                views.append(r)
    per = {}
    for v in views:
        for tid, row in v['trees'].items():
            per.setdefault(tid, []).append(dict(row, camera=v['camera'], index=v['index']))
    trees = []
    for tid, rows in sorted(per.items()):
        m = [r for r in rows if 'iou' in r]
        med = lambda k: round(float(np.median([r[k] for r in m])), 3) if m else None  # noqa: E731
        t = {'tree_id': tid, 'views': len(rows), 'matched_views': len(m), 'median_iou': med('iou'),
             'median_on_trees': round(float(np.median([r['on_trees'] for r in rows])), 3), 'shift_m': med('shift_m'),
             'width_ratio': med('width_ratio'), 'height_ratio': med('height_ratio'),
             'worst': min(m, key=lambda r: r['iou'])['camera'] + f' {min(m, key=lambda r: r["iou"])["index"]}' if m else None}
        flags = []
        if sum(r['on_trees'] < EXTRA_SHARE for r in rows) >= EXTRA_VIEWS and not m:
            flags.append('extra')
        if m:
            if abs(t['shift_m']) > SHIFT_M:
                flags.append('shifted')
            if t['width_ratio'] > WIDE:
                flags.append('too wide')
            if t['width_ratio'] < NARROW:
                flags.append('too narrow')
            if t['height_ratio'] > TALL:
                flags.append('too tall')
            if t['height_ratio'] < SHORT:
                flags.append('too short')
        t['flags'] = flags
        trees.append(t)
    missing = [m for v in views for m in v['missing']]
    for m in missing:
        m['flagged'] = (m['lidar_depth_m'] is not None and m['lidar_depth_m'] <= NEAR_M)
    missing.sort(key=lambda m: (not m['flagged'], -m['share_of_view']))
    sheet_name = sheet(run, views, (run / out).with_suffix('.jpg'))
    flagged = [t for t in trees if t['flags']]
    summary = {'views': len(views), 'trees_built': len(ids), 'trees_seen': len(trees),
               'mean_view_iou': round(float(np.mean([v['view_iou'] for v in views])), 4) if views else None,
               'median_tree_iou': round(float(np.median([t['median_iou'] for t in trees if t['median_iou'] is not None])), 3)
               if any(t['median_iou'] is not None for t in trees) else None,
               'flagged_trees': len(flagged), **{f: sum(f in t['flags'] for t in trees) for f in
                                                ('shifted', 'too wide', 'too narrow', 'too tall', 'too short', 'extra')},
               'missing_regions': len(missing), 'missing_near': sum(m['flagged'] for m in missing)}
    report = {'producer': PRODUCER, 'blend': str(blend), 'method': __doc__.split('\n\n')[2].strip(), 'summary': summary,
              'trees': trees, 'missing': missing[:60],
              'views': [{k: v[k] for k in ('camera', 'index', 'view_iou')} for v in views], 'review_sheet': sheet_name}
    if write:
        write_new_json(run / out, report)
    if not keep_renders:
        shutil.rmtree(tmp, ignore_errors=True)
    if write:
        log('audit', 'tree_check', out=out, **summary)
    return report


def main():
    ap = argparse.ArgumentParser(description='Every tree of a built scene against the photos\' tree masks (reported)')
    ap.add_argument('--run', required=True)
    ap.add_argument('--blend', required=True)
    ap.add_argument('--out', required=True, help='e.g. outputs/validation/trees_v001.json')
    a = ap.parse_args()
    require_project(a.run)
    if not feature_enabled(FEATURE, a.run):
        raise SystemExit(f'the tree check is not part of this trial\'s toolkit version ({FEATURE} is off)')
    print(json.dumps(check(a.run, a.blend, a.out)['summary'], indent=1))


if __name__ == '__main__':
    main()
