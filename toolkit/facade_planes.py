"""facade-planes: vertical building faces (street walls) in the fused LiDAR, with review images.

    python -m toolkit.facade_planes --run RUN_DIR --out derived/buildings/facade_planes_v001.json [--max-planes 20]

In street coordinates (from the fused LiDAR's street axis), points between 3 and 35 m above the local origin are searched
for vertical planes by RANSAC (seeded, so the result is reproducible): up to --max-planes planes, each refined by SVD,
with >= 250 points within 0.22 m. Each plane: id, point_count, normal_st, offset (normal . st), direction_st, range_m
along it, z_percentile [0, 50, 95, 99, 100] of its points' heights, rms_m, endpoints_st. A plane's heights hint at the
building height; its range at the frontage extent. With the feature lidar_openings each plane is also split where
the LiDAR sees no wall: `segments`, one per stretch of
its points with no gap longer than SEGMENT_GAP_M (at least SEGMENT_MIN_POINTS points and SEGMENT_MIN_M long), each with
id (plane id + letter), point_count, range_m, endpoints_st, endpoints_xy (world) and z_percentile; a plane never spans
a side street, and `astra walls` reads the segments. Review: a plan view of all planes over the LiDAR (.png) and a sheet
with each plane's points drawn on the camera frame that sees it best (.jpg + .json). Which plane belongs to which
building, and where buildings end, is your judgement.

RANSAC with a fixed seed (103), so a run is reproducible.
"""
import argparse
import json
import pathlib

import numpy as np

from toolkit.rigid_world import Corrections
from toolkit.runtime import CAMERA_SPECS, RunLog, configure_cache, feature_enabled, quarter_frames, require_project, write_new_json

PRODUCER = 'toolkit.facade_planes'
SEGMENTS_FEATURE = 'lidar_openings'
SEGMENT_GAP_M, SEGMENT_MIN_POINTS, SEGMENT_MIN_M = 2.5, 40, 2.0
CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')


def _rot(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def segments(plane, coord, elev, basis):
    """A plane's wall segments: its points along it (coord) split where none lie within SEGMENT_GAP_M."""
    o = np.argsort(coord)
    c, z = coord[o], elev[o]
    cuts = np.flatnonzero(np.diff(c) > SEGMENT_GAP_M) + 1
    out = []
    normal, direction = np.array(plane['normal_st']), np.array(plane['direction_st'])
    for k, (a, b) in enumerate(zip(np.r_[0, cuts], np.r_[cuts, len(c)])):
        if b - a < SEGMENT_MIN_POINTS:
            continue
        lo, hi = np.percentile(c[a:b], [.5, 99.5]) if b - a >= 200 else (c[a], c[b - 1])
        if hi - lo < SEGMENT_MIN_M:
            continue
        ends = np.outer([lo, hi], direction) + plane['offset'] * normal
        out.append(dict(id=f'{plane["id"]}{chr(97 + len(out)) if len(out) < 26 else len(out)}', point_count=int(b - a),
                        range_m=[float(lo), float(hi)], endpoints_st=ends.tolist(), endpoints_xy=(ends @ basis.T).tolist(),
                        z_percentile=np.percentile(z[a:b], [0, 50, 95, 99, 100]).tolist()))
    return out


def find_planes(cloud, max_planes=20, with_segments=False):
    """RANSAC + SVD vertical-plane extraction; with_segments: each
    plane's wall segments too."""
    p = cloud['points']
    basis = np.stack([cloud['street_axis'], cloud['lateral']], axis=1)
    st = p[:, :2] @ basis
    use = (p[:, 2] > 3) & (p[:, 2] < 35)
    source, xy = p[use], st[use]
    rng = np.random.default_rng(103)
    active = np.ones(len(xy), bool)
    planes = []
    for k in range(max_planes):
        avail = np.flatnonzero(active)
        if len(avail) < 250:
            break
        pool = rng.choice(avail, min(14000, len(avail)), replace=False)
        test = xy[pool]
        best = None
        for _ in range(550):
            a, b = test[rng.integers(len(test), size=2)]
            direction = b - a
            length = np.linalg.norm(direction)
            if length < 5:
                continue
            direction /= length
            if min(abs(direction[0]), abs(direction[1])) > .3:
                continue
            normal = np.array([-direction[1], direction[0]])
            offset = np.dot(normal, a)
            score = (np.abs(test @ normal - offset) < .18).sum()
            if best is None or score > best[0]:
                best = (score, normal, offset)
        if best is None:
            break
        normal, offset = best[1], best[2]
        sel = active & (np.abs(xy @ normal - offset) < .23)
        if sel.sum() < 250:
            break
        for _ in range(3):
            pts = xy[sel]
            center = pts.mean(0)
            _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
            normal = vt[1]
            offset = center @ normal
            sel = active & (np.abs(xy @ normal - offset) < .22)
        direction = np.array([normal[1], -normal[0]])
        direction *= 1 if direction[np.argmax(np.abs(direction))] > 0 else -1
        coord = xy[sel] @ direction
        bounds = np.percentile(coord, [.5, 99.5])
        elev = source[sel, 2]
        planes.append(dict(id=f'plane_{k:02d}', point_count=int(sel.sum()), normal_st=normal.tolist(), offset=float(offset),
                           direction_st=direction.tolist(), range_m=bounds.tolist(),
                           z_percentile=np.percentile(elev, [0, 50, 95, 99, 100]).tolist(),
                           rms_m=float(np.sqrt(np.mean((xy[sel] @ normal - offset) ** 2))),
                           endpoints_st=(np.outer(bounds, direction) + offset * normal).tolist()))
        if with_segments:
            planes[-1]['segments'] = segments(planes[-1], coord, elev, basis)
        active[sel] = False
    return planes, st, xy, source, basis


def facade_planes(run_dir, out, max_planes=20, review=True):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'facade_planes_start', out=out)
    try:
        if (run / out).exists():
            raise FileExistsError(f'{out} exists; never overwrite: choose a new --out version')
        configure_cache()
        cloud = np.load(run / 'derived/geometry/static_fused_v001.npz')
        planes, st, xy, source, basis = find_planes(cloud, max_planes, with_segments=feature_enabled(SEGMENTS_FEATURE, run))
        write_new_json(run / out, planes)
        files = []
        if review:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from PIL import Image, ImageDraw
            stem = (run / out).with_suffix('')
            p = cloud['points']
            fig, ax = plt.subplots(figsize=(18, 12))
            ax.scatter(st[::3, 0], st[::3, 1], c=np.minimum(p[::3, 2], 22), s=.3, cmap='turbo', vmin=0, vmax=22)
            for d in planes:
                ep = np.array(d['endpoints_st'])
                ax.plot(ep[:, 0], ep[:, 1], lw=1.5)
                ax.text(*ep.mean(0), d['id'] + ' ' + str(round(d['z_percentile'][3], 1)), fontsize=8,
                        bbox=dict(fc='white', alpha=.8, pad=.2))
            ax.set_aspect('equal')
            ax.grid()
            fig.tight_layout()
            fig.savefig(stem.with_name(stem.name + '_plan.png'), dpi=150)
            plt.close(fig)
            files.append(str(stem.with_name(stem.name + '_plan.png').relative_to(run)))
            meta = run / 'data' / 'v1.0-trainval'
            sd = json.loads((meta / 'sample_data.json').read_text())
            cal = {x['token']: x for x in json.loads((meta / 'calibrated_sensor.json').read_text())}
            poses = {x['token']: x for x in json.loads((meta / 'ego_pose.json').read_text())}
            corr = Corrections.load(run)
            records = []
            photo_cams = json.loads((run / CAMERA_SPECS).read_text())['camera_order']  # cameras with photos
            for cam in [c for c in CAMERAS if c in photo_cams] + [c for c in photo_cams if c not in CAMERAS]:
                seq = sorted([r for r in sd if '/' + cam + '/' in r['filename']], key=lambda r: r['timestamp'])
                records += [(cam, k, seq[k]) for k in quarter_frames(len(seq))]
            sheet = Image.new('RGB', (1280, ((len(planes) + 1) // 2) * 385 or 385), (20, 20, 20))
            draw = ImageDraw.Draw(sheet)
            evidence = []
            for k, d in enumerate(planes):
                normal, direction = np.array(d['normal_st']), np.array(d['direction_st'])
                sel = ((np.abs(xy @ normal - d['offset']) < .24) & ((xy @ direction) >= d['range_m'][0])
                       & ((xy @ direction) <= d['range_m'][1]))
                points = source[sel][::max(1, sel.sum() // 3000)]
                best = None
                for cam, i, r in records:
                    c, e = cal[r['calibrated_sensor_token']], poses[r['ego_pose_token']]
                    logged = corr.unpoints(points, r['timestamp']) if corr else points  # feature rigid_world
                    local = ((logged + cloud['origin'] - np.array(e['translation'])) @ _rot(e['rotation'])
                             - np.array(c['translation'])) @ _rot(c['rotation'])
                    pr = local @ np.array(c['camera_intrinsic']).T
                    uv = pr[:, :2] / np.maximum(pr[:, 2, None], .0001)
                    inside = (local[:, 2] > 1) & (uv[:, 0] > 0) & (uv[:, 0] < r['width']) & (uv[:, 1] > 0) & (uv[:, 1] < r['height'])
                    if best is None or inside.sum() > best[0]:
                        best = (inside.sum(), cam, i, r, uv[inside])
                _, cam, i, r, uv = best
                im = Image.open(run / 'data' / r['filename']).resize((640, 360))
                dd = ImageDraw.Draw(im)
                s = 640 / r['width']  # photo pixels -> the 640x360 tile
                for u, v in uv[::2]:
                    dd.ellipse((u * s - 1, v * s - 1, u * s + 1, v * s + 1), fill=(255, 60, 20))
                x, y = (k % 2) * 640, (k // 2) * 385
                sheet.paste(im, (x, y + 25))
                draw.text((x + 5, y + 5), f'{d["id"]} n={d["point_count"]} {cam} {i} z99={d["z_percentile"][3]:.1f}', fill='white')
                evidence.append(dict(plane=d['id'], camera=cam, index=i, filename=r['filename']))
            sheet.save(stem.with_name(stem.name + '_projections.jpg'), quality=94)
            write_new_json(stem.with_name(stem.name + '_projections.json'), evidence)
            files += [str(stem.with_name(stem.name + '_projections.jpg').relative_to(run))]
        summary = {'out': out, 'planes': len(planes), 'review': files}
        if any('segments' in d for d in planes):
            summary['segments'] = sum(len(d['segments']) for d in planes)
        log('specs', 'facade_planes_complete', **summary)
        return summary
    except Exception as e:
        log('specs', 'facade_planes_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Vertical building faces in the fused LiDAR, with review images')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/buildings/facade_planes_v001.json')
    ap.add_argument('--max-planes', type=int, default=20)
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(facade_planes(a.run, a.out, a.max_planes), indent=2))


if __name__ == '__main__':
    main()
