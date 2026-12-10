"""skyline: the buildings the photos show that the built scene does not have, as candidate towers (feature
skyline_candidates).

    python -m toolkit.skyline --run RUN_DIR --blend outputs/scene_0230_v004.blend --out derived/buildings/skyline_v001.json
                              [--frames 0 19 39] [--cameras CAM_FRONT ...]

In each chosen keyframe of each camera, a ray goes through every GRID_PX-th pixel that outdoor3D's masks call building
(building, wall, house) and is cast in the built scene (headless Blender, CPU): a ray that meets nothing is a building
pixel the scene misses. Missed pixels are grouped per view into regions of MIN_CELLS or more; each region is a candidate
tower: its outline's left, right and top give its width and height at its distance. The distance comes from the LiDAR
where the fused static points fall inside the region (MIN_POINTS or more, their median depth: `lidar`), else it is
assumed: ASSUMED_BEHIND_M behind the building the scene builds just below the region in the same columns
(`assumed_behind`; ground, water and street parts do not count), or ASSUMED_M where no building is built below it
(`assumed`). Candidates from several views that land within MERGE_SHARE of their distance of each other are merged.
Writes the JSON (summary, candidates with centre, width, height, distance and its source, the views that see them; per
view the building and missed pixels) and a .jpg sheet (each view's photo with the missed pixels in red and the
candidates' ids), never overwriting; logs. Inside a trial the feature `skyline_candidates` switches it.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np

from toolkit import machine
from toolkit import photo_stats as ps
from toolkit.look import Frames
from toolkit.runtime import RunLog, feature_enabled, require_project, review_frames, write_new_json

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLENDER = machine.get('blender')
ENTRY = ROOT / 'toolkit' / 'blender_skyline_entry.py'
RUNNER = ROOT / 'toolkit' / 'blender_run.py'
PRODUCER = 'toolkit.skyline'
FEATURE = 'skyline_candidates'
BUILDING = ('building', 'wall', 'house')
GRID_PX, MIN_CELLS, MIN_POINTS = 8, 40, 20
ASSUMED_BEHIND_M, ASSUMED_M, MERGE_SHARE = 15.0, 120.0, 0.2


class SkylineError(RuntimeError):
    pass


def _views(run, frames, indices, cameras):
    """[(frame record, building mask at the photo-stats grid)] for the chosen keyframes and cameras with masks."""
    steps = {(c, f['index']): s for c, f, s in ps.keyframes(run)}
    out = []
    for (cam, idx), f in sorted(frames.frames.items()):
        if idx not in indices or (cameras and cam not in cameras) or (cam, idx) not in steps:
            continue
        m = ps.mask(run, cam, steps[(cam, idx)], BUILDING)
        if m is not None and m.any():
            out.append((f, m))
    return out


def _cells(f, mask):
    """The ray grid: (rows, cols) of the building cells every GRID_PX pixels, and their pixel centres."""
    k = max(1, GRID_PX // ps.STEP)
    sub = mask[::k, ::k]
    rr, cc = np.nonzero(sub)
    sx, sy = f['width'] / mask.shape[1], f['height'] / mask.shape[0]
    px = np.c_[(cc * k + .5 * k) * sx, (rr * k + .5 * k) * sy]
    return sub.shape, rr, cc, px


def _cast(run, blend, jobs, timeout=1800):
    tmp = run / 'runtime'
    tmp.mkdir(exist_ok=True)
    job_file, raw = tmp / 'skyline_jobs.json', tmp / 'skyline_raw.json'
    for p in (job_file, raw):
        if p.exists():
            p.unlink()
    job_file.write_text(json.dumps(jobs))
    cmd = [BLENDER, '--background', '--factory-startup', '--python-exit-code', '1', str(run / blend),
           '--python', str(RUNNER), '--', str(ENTRY), str(job_file), str(raw)]
    p = subprocess.run(cmd, cwd=run, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True,
                       timeout=timeout)
    if p.returncode != 0 or not raw.is_file():
        raise SkylineError(f'Blender failed (exit {p.returncode}): {(p.stderr or p.stdout)[-800:]}')
    rows = json.loads(raw.read_text())
    job_file.unlink()
    raw.unlink()
    return rows


def _lidar_cells(f, points, shape):
    """The fused static LiDAR points in front of the camera: their grid cell (flat index) and camera depth."""
    c = points @ f['R'].T + f['T']
    c = c[c[:, 2] > 1]
    uv = c @ f['Kmat'].T
    uv = uv[:, :2] / uv[:, 2:3]
    col = np.floor(uv[:, 0] / f['width'] * shape[1]).astype(int)
    row = np.floor(uv[:, 1] / f['height'] * shape[0]).astype(int)
    ok = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    return row[ok] * shape[1] + col[ok], c[ok, 2]


def _ray(f, u, v):
    d = f['R'].T @ np.linalg.inv(f['Kmat']) @ np.array([u, v, 1.0])
    return d / np.linalg.norm(d)


def candidates(run, frames, views, hits, points, ground):
    """Per view the missed building regions as candidate towers, then merged across views."""
    from scipy.ndimage import label
    found, per_view = [], []
    for (f, mask), row in zip(views, hits):
        shape, rr, cc, px = _cells(f, mask)
        dist = np.array(row['distance_m'], float)
        missed = np.zeros(shape, bool)
        missed[rr[dist < 0], cc[dist < 0]] = True
        hit_d = np.full(shape, np.nan)  # distance to a built building (ground, water and street parts left out)
        bld = np.array(row.get('building', [True] * len(dist)), bool) & (dist >= 0)
        hit_d[rr[bld], cc[bld]] = dist[bld]
        lab, n = label(missed)
        per_view.append({'camera': f['camera'], 'frame': f['index'], 'building_cells': int(len(rr)),
                         'missed_cells': int(missed.sum())})
        cell = np.array([f['width'] / shape[1], f['height'] / shape[0]])
        cam = -f['R'].T @ f['T']
        pt_cell, pt_depth = _lidar_cells(f, points, shape)
        for k in range(1, n + 1):
            r_, c_ = np.nonzero(lab == k)
            if len(r_) < MIN_CELLS:
                continue
            inside = np.isin(pt_cell, r_ * shape[1] + c_)
            npts = int(inside.sum())
            depth = float(np.median(pt_depth[inside])) if npts else None
            below = hit_d[min(shape[0] - 1, r_.max() + 1):min(shape[0], r_.max() + 7), c_.min():c_.max() + 1]
            below = below[np.isfinite(below)]
            u_mid, v_bot, v_top = (c_.mean() + .5) * cell[0], (r_.max() + .5) * cell[1], (r_.min() + .5) * cell[1]
            d_mid = _ray(f, u_mid, v_bot)
            horiz = np.linalg.norm(d_mid[:2])
            if npts >= MIN_POINTS:
                rng, source = depth * horiz / max(d_mid @ (f['R'][2]), 1e-6), 'lidar'
            elif len(below):
                rng, source = float(np.median(below)) * horiz + ASSUMED_BEHIND_M, 'assumed_behind'
            else:
                rng, source = ASSUMED_M, 'assumed'
            centre = cam[:2] + d_mid[:2] / max(horiz, 1e-6) * rng
            left, right = _ray(f, (c_.min()) * cell[0], v_bot), _ray(f, (c_.max() + 1) * cell[0], v_bot)
            ang = abs(np.arctan2(left[0] * right[1] - left[1] * right[0], left[:2] @ right[:2]))
            top = _ray(f, u_mid, v_top)
            z_top = cam[2] + rng * top[2] / max(np.linalg.norm(top[:2]), 1e-6)
            z0 = float(ground.z(np.array([centre[0]]), np.array([centre[1]]))[0])
            found.append({'centre_xy': centre.tolist(), 'width_m': float(rng * ang), 'height_m': float(max(0.0, z_top - z0)),
                          'base_z': z0, 'distance_m': float(rng), 'distance_source': source, 'lidar_points': npts,
                          'missed_pixels': int(len(r_) * cell[0] * cell[1]), 'views': [f'{f["camera"]}/{f["index"]:03d}'],
                          'outline_px': {'view': f'{f["camera"]}/{f["index"]:03d}', 'left': float(c_.min() * cell[0]),
                                         'right': float((c_.max() + 1) * cell[0]), 'top': float(r_.min() * cell[1]),
                                         'bottom': float((r_.max() + 1) * cell[1])}})
    merged = []
    for c in sorted(found, key=lambda c: -c['missed_pixels']):
        for m in merged:
            if np.hypot(*(np.array(m['centre_xy']) - c['centre_xy'])) <= MERGE_SHARE * max(m['distance_m'], c['distance_m']):
                m['views'] += c['views']
                m['outlines_px'].append(c['outline_px'])
                m['missed_pixels'] += c['missed_pixels']
                m['height_m'] = max(m['height_m'], c['height_m'])
                if m['distance_source'] != 'lidar' and c['distance_source'] == 'lidar':
                    m.update({k: c[k] for k in ('centre_xy', 'width_m', 'distance_m', 'distance_source', 'lidar_points', 'base_z')})
                break
        else:
            merged.append(dict(c, outlines_px=[c.pop('outline_px')]))
    for i, m in enumerate(merged):
        m['id'] = f'skyline_{i + 1:02d}'
        m.pop('outline_px', None)
        for k in ('width_m', 'height_m', 'distance_m', 'base_z'):
            m[k] = round(m[k], 1)
        m['centre_xy'] = [round(x, 1) for x in m['centre_xy']]
    return merged, per_view


def _sheet(run, views, merged, hits, path):
    from PIL import Image, ImageDraw
    from toolkit.look import _source
    tiles = []
    for (f, mask), row in zip(views, hits):
        shape, rr, cc, px = _cells(f, mask)
        dist = np.array(row['distance_m'], float)
        img = _source(run, f).convert('RGB')
        d = ImageDraw.Draw(img, 'RGBA')
        k = max(1, GRID_PX // ps.STEP)
        step = (f['width'] / mask.shape[1] * k, f['height'] / mask.shape[0] * k)
        for (u, v), dd in zip(px, dist):
            if dd < 0:
                d.rectangle([u - step[0] / 2, v - step[1] / 2, u + step[0] / 2, v + step[1] / 2], fill=(230, 40, 40, 110))
        view = f'{f["camera"]}/{f["index"]:03d}'
        for m in merged:
            for o in m['outlines_px']:
                if o['view'] == view:
                    d.rectangle([o['left'], o['top'], o['right'], o['bottom']], outline=(255, 230, 0, 255), width=4)
                    d.text((o['left'] + 6, o['top'] + 4), f'{m["id"]} {m["distance_m"]:.0f} m {m["distance_source"]}', fill=(255, 255, 0, 255))
        d.text((10, 10), view, fill=(255, 255, 255, 255))
        tiles.append(img.resize((800, round(800 * img.size[1] / img.size[0]))))
    if not tiles:
        return None
    cols = 3
    sheet = Image.new('RGB', (cols * 800, ((len(tiles) + cols - 1) // cols) * tiles[0].size[1]), 'black')
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 800, (i // cols) * t.size[1]))
    sheet.save(path, quality=85)
    return path


def skyline(run_dir, blend, out_rel, indices=None, cameras=None, check_indices=None, gains=None):
    run = pathlib.Path(run_dir).resolve()
    if feature_enabled('far_context', run):  # far blocks at measured distances (toolkit/far_context.py)
        from toolkit import far_context
        return far_context.far_context(run, blend, out_rel, indices, cameras, check_indices, gains)
    if indices is None:  # the first, middle and last keyframe of the drive
        spec = json.loads((run / 'derived' / 'cameras' / 'camera_specs_v001.json').read_text())
        indices = review_frames(min(len(c['frames']) for c in spec['cameras'].values()))
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('fix', 'skyline_start', blend=blend, out=out_rel, frames=list(indices), cameras=cameras)
    try:
        if not feature_enabled(FEATURE, run):
            raise SkylineError(f'`astra skyline` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        out = run / out_rel
        if not re.search(r'_v\d+\.json$', out.name):
            raise SkylineError('--out must be a versioned .json, e.g. derived/buildings/skyline_v001.json')
        sheet_path = out.with_suffix('.jpg')
        if out.exists() or sheet_path.exists():
            raise SkylineError(f'{out_rel} exists; never overwritten: choose a new version')
        if not (run / blend).is_file():
            raise SkylineError(f'{blend} not found')
        frames = Frames(run)
        views = _views(run, frames, set(indices), cameras)
        if not views:
            raise SkylineError('no chosen keyframe has building masks')
        jobs = [{'camera': f['camera'], 'frame': f['index'], 'blender_frame': f['blender_frame'], 'world_from_cv': f['world_from_cv'],
                 'K': f['K'], 'pixels': _cells(f, m)[3].round(1).tolist()} for f, m in views]
        hits = _cast(run, blend, jobs)
        from toolkit.sidewalks import Ground
        points = np.load(run / 'derived/geometry/static_fused_v001.npz')['points']
        merged, per_view = candidates(run, frames, views, hits, points, Ground(run))
        building = sum(v['building_cells'] for v in per_view)
        summary = {'views': len(per_view), 'missed_share': round(sum(v['missed_cells'] for v in per_view) / max(building, 1), 3),
                   'candidates': len(merged), 'by_distance_source': {s: sum(m['distance_source'] == s for m in merged)
                                                                     for s in ('lidar', 'assumed_behind', 'assumed')}}
        out.parent.mkdir(parents=True, exist_ok=True)
        _sheet(run, views, merged, hits, sheet_path)
        report = {'producer': PRODUCER, 'blend': blend, 'method': __doc__.split('\n\n')[2].replace('\n', ' '),
                  'summary': summary, 'candidates': merged, 'views': per_view, 'sheet': sheet_path.name}
        write_new_json(out, report)
        log('fix', 'skyline_complete', out=out_rel, **{k: v for k, v in summary.items() if k != 'by_distance_source'})
        return report
    except Exception as e:
        log('fix', 'skyline_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def lines(report, out_rel):
    s = report['summary']
    out = [f'{s["views"]} views: {s["missed_share"]:.0%} of the photos\' building pixels have nothing built -> {out_rel} '
           f'(+ .jpg sheet: missed pixels red, candidates yellow)',
           f'{s["candidates"]} candidate towers (distance from LiDAR {s["by_distance_source"]["lidar"]}, assumed behind the built '
           f'scene {s["by_distance_source"]["assumed_behind"]}, assumed {s["by_distance_source"]["assumed"]}); biggest first:']
    for m in report['candidates'][:8]:
        out.append(f'  {m["id"]}: centre {m["centre_xy"]}, {m["width_m"]:g} m wide, {m["height_m"]:g} m high, '
                   f'{m["distance_m"]:g} m away ({m["distance_source"]}), seen in {", ".join(m["views"][:3])}')
    if len(report['candidates']) > 8:
        out.append(f'  ... {len(report["candidates"]) - 8} more in the JSON')
    return out


def main():
    ap = argparse.ArgumentParser(description='Buildings the photos show that the built scene misses, as candidate towers')
    ap.add_argument('--run', required=True)
    ap.add_argument('--blend', help='the built scene, e.g. outputs/scene_0230_v004.blend')
    ap.add_argument('--out', required=True, help='e.g. derived/buildings/skyline_v001.json')
    ap.add_argument('--frames', nargs='+', type=int, help='keyframe indices (default: the first, middle and last, 0 19 39 of 40)')
    ap.add_argument('--cameras', nargs='+')
    ap.add_argument('--check-frames', nargs='+', type=int, help='far context: keyframes to check the '
                    'blocks in (default: the quarter frames that are not review frames)')
    ap.add_argument('--gains', help='far context with measured_colors: astra camera-gains\' file, for the blocks\' albedos')
    ap.add_argument('--from', dest='src', help='far context (stage_review): correct this file instead of measuring: --drop, --near')
    ap.add_argument('--drop', nargs='+', default=[], help='with --from: blocks to leave out')
    ap.add_argument('--near', nargs='+', default=[], help='with --from: blocks that are something nearer the build misses')
    a = ap.parse_args()
    require_project(a.run)
    from toolkit import far_context, segment
    if a.src:
        try:
            rep = far_context.correct(a.run, a.src, a.out, a.drop, a.near)
            print('\n'.join(far_context.lines(rep, a.out)))
        except far_context.FarContextError as e:
            sys.exit(f'astra skyline: {e}')
        return
    if not a.blend:
        sys.exit('astra skyline: --blend is required (or --from to correct a far context file)')
    try:
        report = skyline(a.run, a.blend, a.out, a.frames, a.cameras, a.check_frames, a.gains)
        print('\n'.join((far_context.lines if report['producer'] == far_context.PRODUCER else lines)(report, a.out)))
    except (SkylineError, far_context.FarContextError, segment.SegmentError) as e:
        sys.exit(f'astra skyline: {e}')


if __name__ == '__main__':
    main()
