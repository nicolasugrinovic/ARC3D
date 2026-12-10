"""triangulate: points you picked in the source images -> 3D points in the scene frame, through the exact cameras.

    python -m toolkit.triangulate --run RUN_DIR --obs derived/buildings/observations_v001.json
                                  --out derived/buildings/points_v001.json [--planes derived/buildings/facade_planes_v001.json]

The observations file is a list of {id, views: [{camera, index, pixel: [u, v]}], mode, plane}:
    mode "multi"   (>= 2 views of the same point, e.g. a roof corner from two frames): least-squares intersection of the rays
    mode "ground"  (1+ views of a point on the ground, e.g. an object's base): ray / ground intersection (the measured
                   surface with feature measured_ground, else the fitted plane; toolkit.ground)
    mode "plane"   (1+ views of a point on a building face): ray / vertical plane intersection; `plane` is a facade-planes id
                   (with --planes) or {normal_st, offset} in street coordinates
`index` is the camera frame index in derived/cameras/camera_specs_v001.json; pixels are source-photo pixels (1600x900 on nuScenes).
Per id: world_local [x, y, z], height_above_ground_m (above the ground at that x, y), st (street coordinates),
per-view reprojection error (px), and for "multi" the rays' largest distance from the point (m). Never overwrites.

Ray / facade-plane intersection, least squares, with the toolkit's exact cameras.
"""
import argparse
import json
import pathlib

import numpy as np

from toolkit.ground import Ground
from toolkit.runtime import RunLog, require_project, write_new_json

PRODUCER = 'toolkit.triangulate'


class Cameras:
    def __init__(self, run):
        cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
        self.frames = {(ch, f['index']): f for ch, c in cams.items() for f in c['frames']}

    def ray(self, camera, index, uv):
        f = self.frames[(camera, int(index))]
        m = np.array(f['world_from_cv'])
        d = m[:3, :3] @ np.linalg.inv(np.array(f['K'])) @ np.r_[uv, 1.0]
        return m[:3, 3], d / np.linalg.norm(d)

    def project(self, camera, index, x):
        f = self.frames[(camera, int(index))]
        cam = np.linalg.inv(np.array(f['world_from_cv']))
        q = np.array(f['K']) @ (cam[:3, :3] @ x + cam[:3, 3])
        return q[:2] / q[2]


def triangulate(run_dir, obs, out, planes=None):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'triangulate_start', obs=obs, out=out)
    try:
        if (run / out).exists():
            raise FileExistsError(f'{out} exists; never overwrite: choose a new --out version')
        world = json.loads((run / 'derived/geometry/world_v001.json').read_text())
        ground = Ground.load(run, world)  # the measured surface (measured_ground), else the plane
        axis, lateral = np.array(world['street_axis_xy']), np.array(world['street_lateral_xy'])
        basis = np.stack([axis, lateral], axis=1)
        known = {p['id']: p for p in json.loads((run / planes).read_text())} if planes else {}
        cams = Cameras(run)
        rows = []
        for o in json.loads((run / obs).read_text()):
            rays = [cams.ray(v['camera'], v['index'], np.array(v['pixel'], float)) for v in o['views']]
            mode = o.get('mode', 'multi' if len(rays) > 1 else 'ground')
            pts = []
            if mode == 'multi':
                if len(rays) < 2:
                    raise ValueError(f'{o["id"]}: mode multi needs >= 2 views')
                A, rhs = np.zeros((3, 3)), np.zeros(3)
                for C, d in rays:
                    P = np.eye(3) - np.outer(d, d)
                    A += P
                    rhs += P @ C
                x = np.linalg.solve(A, rhs)
            else:
                for C, d in rays:
                    if mode == 'ground' and not ground.measured:
                        a, b, c = ground.plane
                        t = (a * C[0] + b * C[1] + c - C[2]) / (d[2] - a * d[0] - b * d[1])
                    elif mode == 'ground':
                        t = float(ground.intersect(C, d[None], t_max=1e6)[1][0])
                        if not np.isfinite(t):
                            raise ValueError(f'{o["id"]}: a ray does not meet the measured ground')
                    else:
                        pl = o['plane'] if isinstance(o['plane'], dict) else known[o['plane']]
                        n = basis @ np.array(pl['normal_st'])
                        t = (pl['offset'] - n @ C[:2]) / (n @ d[:2])
                    pts.append(C + t * d)
                x = np.mean(pts, axis=0)
            reproj = [float(np.linalg.norm(cams.project(v['camera'], v['index'], x) - np.array(v['pixel'], float))) for v in o['views']]
            row = {'id': o['id'], 'mode': mode, 'world_local': x.tolist(), 'height_above_ground_m': float(x[2] - ground.z(x[0], x[1])),
                   'st': [float(x[:2] @ axis), float(x[:2] @ lateral)], 'reprojection_px': reproj, 'views': o['views']}
            if mode == 'multi':
                row['ray_distance_m'] = float(max(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (x - C)) for C, d in rays))
            if len(pts) > 1:
                row['view_spread_m'] = float(max(np.linalg.norm(p - x) for p in pts))
            rows.append(row)
        write_new_json(run / out, {'producer': PRODUCER, 'observations': obs, 'points': rows})
        summary = {'out': out, 'points': len(rows), 'max_reprojection_px': max((max(r['reprojection_px']) for r in rows), default=0)}
        log('specs', 'triangulate_complete', **summary)
        return summary
    except Exception as e:
        log('specs', 'triangulate_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Picked image points -> 3D points through the exact cameras')
    ap.add_argument('--run', required=True)
    ap.add_argument('--obs', required=True, help='observations file, relative to the run folder')
    ap.add_argument('--out', required=True, help='e.g. derived/buildings/points_v001.json')
    ap.add_argument('--planes', help='facade-planes file, for plane observations given by id')
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(triangulate(a.run, a.obs, a.out, a.planes), indent=2))


if __name__ == '__main__':
    main()
