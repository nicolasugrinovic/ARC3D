"""street-candidates: vertical structures in the fused LiDAR (poles, lamp posts, sign posts, trunks) as candidates for street
objects, with review overlays on the source images.

    python -m toolkit.street_candidates --run RUN_DIR --out derived/static/street_candidates_v001.json
                                        [--s-range -45 180] [--t-range -15 20]

In street coordinates (s along the street axis, t across it, from world_v001.json), the static LiDAR between 0.5 and 12 m
above the fitted ground is binned into 0.30 m columns. A column is vertical structure when it has >= 8 points spanning
>= 2.5 m over >= 6 distinct half-metre levels. Columns closer than 0.7 m are merged; a group of more than 12 columns is
dropped (a wall or a building edge, not a pole). Each candidate: id, xy, s, t, height above the ground plane, columns,
points. Overlays: every candidate drawn on each camera at five frames a quarter of the drive apart (0, 10, 20, 30, 39 of 40; review folder next to the out file).
--s-range defaults to the ego path's extent extended by 45 m behind and 60 m ahead; --t-range to -15..20 m. With
feature drive_candidates and neither given: the LiDAR within REACH_M (20 m) of the drive itself, extended 45 m behind
and 60 m ahead, so a drive that turns keeps its candidates (its later streets can lie outside the t -15..20 m box).
Classifying the candidates (lamp, tree, sign, ...) and finding objects without LiDAR is your judgement.

Points are grouped by connected components (as DBSCAN with eps 0.7, min_samples 1), so no scikit-learn is needed.
"""
import argparse
import json
import pathlib

import numpy as np

from toolkit.ground import Ground
from toolkit.runtime import RunLog, feature_enabled, quarter_frames, require_project, write_new_json

PRODUCER = 'toolkit.street_candidates'
DRIVE_FEATURE = 'drive_candidates'
REACH_M, BACK_M, AHEAD_M = 20.0, 45.0, 60.0


def _components(points, eps):
    """Labels of the connected components of points within eps, numbered by first occurrence (= DBSCAN min_samples=1)."""
    from scipy.spatial import cKDTree
    parent = list(range(len(points)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in cKDTree(points).query_pairs(eps):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots, labels = {}, []
    for i in range(len(points)):
        labels.append(roots.setdefault(find(i), len(roots)))
    return np.array(labels)


def drive_corridor(w, reach=REACH_M, back=BACK_M, ahead=AHEAD_M):
    """Points along the ego path every metre, extended straight `back` m behind its start and `ahead` m beyond its end
    (drive_candidates): a corridor that turns with the drive."""
    ego = np.asarray(w['ego_path_local'], float)[:, :2]
    keep = np.r_[True, np.hypot(*np.diff(ego, axis=0).T) > 1e-3]
    ego = ego[keep]
    pts = [np.linspace(a, b, max(2, int(np.hypot(*(b - a)) + 1))) for a, b in zip(ego[:-1], ego[1:])] or [ego]
    path = np.concatenate(pts)
    d0 = path[min(3, len(path) - 1)] - path[0]  # the heading of its first and last 3 m (a drive may end in a turn)
    d1 = path[-1] - path[max(0, len(path) - 4)]
    d0, d1 = d0 / max(np.hypot(*d0), 1e-9), d1 / max(np.hypot(*d1), 1e-9)
    start = path[0] - np.arange(back, 0, -1.0)[:, None] * d0
    end = path[-1] + np.arange(1.0, ahead + 1e-9, 1.0)[:, None] * d1
    return np.concatenate([start, path, end])


def street_candidates(run_dir, out, s_range=None, t_range=None, review=True):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    drive = s_range is None and t_range is None and feature_enabled(DRIVE_FEATURE, run)
    if t_range is None:
        t_range = (-15.0, 20.0)
    log('specs', 'street_candidates_start', out=out, s_range=s_range, t_range=None if drive else list(t_range),
        corridor_m=REACH_M if drive else None)
    try:
        if (run / out).exists():
            raise FileExistsError(f'{out} exists; never overwrite: choose a new --out version')
        w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
        points = np.load(run / 'derived/geometry/static_fused_v001.npz')['points']
        ax, side = np.array(w['street_axis_xy']), np.array(w['street_lateral_xy'])
        if s_range is None:
            ego_s = np.array(w['ego_path_local'])[:, :2] @ ax
            s_range = (float(ego_s.min()) - 45.0, float(ego_s.max()) + 60.0)
        st = points[:, :2] @ np.array([ax, side]).T
        ground, plane = Ground.load(run, w), w['ground_plane_z_from_local_xy']  # measured surface, else plane
        z = points[:, 2] - (ground.z(points[:, 0], points[:, 1]) if ground.measured else
                            points[:, :2] @ np.array(plane[:2]) + plane[2])
        if drive:  # within REACH_M of the drive (it may turn), not a box along one street
            from scipy.spatial import cKDTree
            near = (z > .5) & (z < 12)
            dist = np.full(len(points), np.inf)
            dist[near] = cKDTree(drive_corridor(w)).query(points[near, :2])[0]
            valid = near & (dist <= REACH_M)
        else:
            valid = ((st[:, 0] > s_range[0]) & (st[:, 0] < s_range[1]) & (st[:, 1] > t_range[0]) & (st[:, 1] < t_range[1])
                     & (z > .5) & (z < 12))
        q, sz, zz = points[valid], st[valid], z[valid]
        cells = np.floor(sz / .30).astype(int)
        unique, inverse = np.unique(cells, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        candidates = []
        for i in range(len(unique)):
            mask = inverse == i
            heights = zz[mask]
            if len(heights) < 8 or np.ptp(heights) < 2.5 or len(np.unique(np.floor(heights / .5))) < 6:
                continue
            a = q[mask]
            candidates.append((np.median(a[:, :2], axis=0), heights.max(), len(a)))
        rows = []
        if candidates:
            cc = np.array([x[0] for x in candidates])
            lab = _components(cc, .7)
            for label in np.unique(lab):
                ids = np.where(lab == label)[0]
                xy = np.median(cc[ids], axis=0)
                if len(ids) > 12:
                    continue
                rows.append(dict(id=f'vertical_{len(rows):03d}', xy=xy.tolist(), s=float(xy @ ax), t=float(xy @ side),
                                 height=float(max(candidates[i][1] for i in ids)), cells=len(ids),
                                 point_count=sum(candidates[i][2] for i in ids), evidence='LiDAR', confidence=.6))
        write_new_json(run / out, rows)
        overlays = []
        if review:
            from PIL import Image, ImageDraw
            cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
            folder = (run / out).with_suffix('')
            folder = folder.parent / (folder.name + '_review')
            folder.mkdir()
            for name, c in cams.items():
                for index in quarter_frames(len(c['frames'])):
                    f = c['frames'][index]
                    im = Image.open(run / 'data' / f['filename']).convert('RGB')
                    dr = ImageDraw.Draw(im)
                    inv = np.linalg.inv(f['world_from_cv'])
                    K = np.array(f['K'])
                    for row in rows:
                        xy = np.array(row['xy'])
                        cam = inv[:3, :3] @ np.array([*xy, ground.z(*xy) + 1]) + inv[:3, 3]
                        if cam[2] < 1:
                            continue
                        uv = K @ cam
                        u, v = uv[:2] / uv[2]
                        if 0 < u < c['width'] and 0 < v < c['height']:
                            dr.ellipse((u - 8, v - 8, u + 8, v + 8), outline='red', width=3)
                            dr.text((u + 9, v - 10), row['id'][9:], fill='yellow', stroke_width=1, stroke_fill='black')
                    dst = folder / f'candidates_{name}_{index:03d}.jpg'
                    im.resize((1200, 675)).save(dst, quality=90)
                    overlays.append(str(dst.relative_to(run)))
        summary = {'out': out, 'candidates': len(rows), 'review_images': len(overlays),
                   **({'corridor': f'within {REACH_M:g} m of the drive ({BACK_M:g} m behind, {AHEAD_M:g} m ahead)'} if drive
                      else {'s_range': list(s_range), 't_range': list(t_range)})}
        log('specs', 'street_candidates_complete', **summary)
        return summary
    except Exception as e:
        log('specs', 'street_candidates_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Vertical LiDAR structures as street-object candidates, with review overlays')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/static/street_candidates_v001.json')
    ap.add_argument('--s-range', nargs=2, type=float, help='along the street, metres (a box; default: with the feature '
                    'drive_candidates, within 20 m of the whole drive; without it, the ego path -45 / +60 m)')
    ap.add_argument('--t-range', nargs=2, type=float, help='across the street, metres (a box; default -15 20 with --s-range '
                    'or without the feature drive_candidates)')
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(street_candidates(a.run, a.out, a.s_range, a.t_range), indent=2))


if __name__ == '__main__':
    main()
