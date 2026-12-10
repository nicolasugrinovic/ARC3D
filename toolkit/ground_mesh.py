"""ground-mesh: the ground around the street (everything that is not road, sidewalk or plaza) as a mesh from the fused LiDAR.

    python -m toolkit.ground_mesh --run RUN_DIR --spec derived/static/static_specs_v001.json
                                  --out derived/static/ground_mesh_v001.json

Reads the street spec's road (curbs, slabs, sidewalk layout, ground patches) and its `ground` block (docs/spec_formats.md):
  1. a grid in street coordinates over `domain_s` x `domain_t` (step `cell_m`); each vertex takes the `percentile` of the
     near-ground LiDAR heights within `lidar_radius_m` (at least `min_returns`), else the ground (the measured surface
     with measured_ground, else the fitted plane; toolkit.ground) minus `fallback_below_plane_m` (recorded as assumed)
  2. `road_plane_regions` (e.g. a cross street beyond a curb) follow the road plane
  3. `local_planes` (e.g. under parked cars, where the cars hide the ground from the LiDAR) blend in a local plane, fitted
     here from the LiDAR around `center_xy` (or `coeff` if given), weight 1 inside `inner_radius_m` fading to 0 at
     `outer_radius_m`
  4. `access_crossings` blend to the road plane over a flat part with ramps (a driveway through the sidewalk)
  5. `extensions` add grid blocks at road-plane height beyond the domain
  6. every vertex is kept `clip_below_support_m` below the road, sidewalks and plaza patches, so the ground never covers
     them; the mesh covers every grid cell
Writes the ground file the street generator reads (`mainland_ground` in the street spec): vertices, triangles,
face_materials (1: road-plane regions), per-vertex evidence (LiDAR returns, measured or assumed), summary. Never overwrites.

Every scene-specific value (domain, cross streets, driveway, extension, vehicle list) comes from the spec.
"""
import argparse
import json
import math
import pathlib

import numpy as np

from toolkit.ground import Ground
from toolkit.runtime import RunLog, require_project, write_new_json

PRODUCER = 'toolkit.ground_mesh'
SUPPORT_ROOTS = ('Metric_ground_and_road', 'Sidewalk_left', 'Sidewalk_right', 'Measured_pedestrian_plaza_support')
DEFAULTS = {'cell_m': 1.0, 'lidar_radius_m': 1.8, 'percentile': 40, 'min_returns': 12, 'fallback_below_plane_m': 0.02,
            'clip_below_support_m': 0.025, 'near_ground_band_m': [-0.9, 0.28], 'local_plane_min_points': 80}


def _clamp01(*xs):
    return max(0.0, min(1.0, *xs))


class Support:
    """The modelled support surfaces of a street spec (static_support_v001, layout read from the spec)."""

    def __init__(self, spec, run=None):
        self.spec = spec
        w = spec['world']
        self.axis, self.lateral, self.plane = w['street_axis_xy'], w['street_lateral_xy'], w['ground_plane_z_from_local_xy']
        self.ground_model = Ground.load(run, w) if run is not None else Ground(self.plane)  # the surface needs the run
        road = spec['road']
        self.srange = road.get('sidewalk_s_range', [15, 220])
        self.gaps = road.get('sidewalk_gaps') or {}  # the spec's own (no default gaps)
        self.curb_h = spec.get('style', {}).get('curb_height', .145)
        # sidewalk_strips: the sidewalks are strips along their curb lines, road.sidewalk_strips
        # or the curb_fits sidewalks with the spec's gaps (toolkit/sidewalk_strips.py), the same the build makes
        from toolkit import sidewalk_strips
        self.strips = sidewalk_strips.from_spec(spec)
        self.walks = sidewalk_strips.Index(self.strips)

    def ground(self, x, y):
        return self.ground_model.z(x, y)

    def st(self, x, y):
        return x * self.axis[0] + y * self.axis[1], x * self.lateral[0] + y * self.lateral[1]

    def edge(self, which, s):
        fit = self.spec['road']['curb_fits'][which]
        t = fit['intercept'] + fit['slope'] * s
        for a in self.spec['road'].get('local_curb_adjustments', []):
            if a['side'] == which:
                d = abs(s - a['s_center']) / a['half_length_m']
                t += a['offset_t_m'] * max(0, 1 - d * d) ** 2
        return t

    def _gap(self, which, s):
        return any(a < s < b for a, b in self.gaps.get(which, []))

    def sidewalk_z(self, x, y, curb_h=None):
        s, t = self.st(x, y)
        z = self.ground(x, y) + (self.curb_h if curb_h is None else curb_h)
        if t > self.edge('left', s) or t < self.edge('right', s):
            for p in self.spec.get('ground_patches', []):
                d = math.hypot(x - p['center_xy'][0], y - p['center_xy'][1]) / p['radius_m']
                if d < 1:
                    z += p['offset_from_nominal_sidewalk_m'] * (1 - d * d) ** 2
        return z

    def at(self, x, y):
        s, t = self.st(x, y)
        lo, hi = self.edge('right', s), self.edge('left', s)
        walk = self.walks.at(x, y)
        if walk is not None:
            return {'z': self.sidewalk_z(x, y, walk['curb_h']), 'surface': walk['root'], 'strip': walk['id']}
        outside = t > hi or t < lo
        patches = [p for p in self.spec.get('ground_patches', [])
                   if math.hypot(x - p['center_xy'][0], y - p['center_xy'][1]) < p['radius_m']]
        if outside and patches:
            return {'z': self.sidewalk_z(x, y), 'surface': 'Measured_pedestrian_plaza_support'}
        for slab in self.spec['road']['slabs']:
            if slab['s_start'] <= s <= slab['s_end']:
                lower, upper = (lo, hi) if slab.get('corridor_from_curbs') else (slab['t_min'], slab['t_max'])
                if lower <= t <= upper:
                    return {'z': self.ground(x, y), 'surface': 'Metric_ground_and_road'}
        return {'z': None, 'surface': None}


def _in_region(sup, r, s, t):
    if not r['s'][0] <= s <= r['s'][1]:
        return False
    side = r.get('beyond_curb')
    if side == 'left':
        return t > sup.edge('left', s)
    if side == 'right':
        return t < sup.edge('right', s)
    return r.get('t', [-1e9, 1e9])[0] <= t <= r.get('t', [-1e9, 1e9])[1]


def _access_weight(c, s, t):
    (rs0, rs1), (fs0, fs1) = c['ramp_s'], c['flat_s']
    (rt0, rt1), (ft0, ft1) = c['ramp_t'], c['flat_t']
    sw = _clamp01((s - rs0) / max(fs0 - rs0, 1e-9), (rs1 - s) / max(rs1 - fs1, 1e-9))
    tw = _clamp01((t - rt0) / max(ft0 - rt0, 1e-9), (rt1 - t) / max(rt1 - ft1, 1e-9))
    return sw * tw


def ground_mesh(run_dir, spec_rel, out):
    from scipy.spatial import cKDTree
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'ground_mesh_start', spec=spec_rel, out=out)
    try:
        if (run / out).exists():
            raise FileExistsError(f'{out} exists; never overwrite: choose a new --out version')
        spec = json.loads((run / spec_rel).read_text())
        g = {**DEFAULTS, **spec['ground']}
        sup = Support(spec, run)
        cloud = np.load(run / 'derived/geometry/static_fused_v001.npz')['points']
        if sup.ground_model.measured:
            residual = cloud[:, 2] - sup.ground(cloud[:, 0], cloud[:, 1])
        else:  # the plane
            plane = np.array(sup.plane)
            residual = cloud[:, 2] - cloud[:, :2] @ plane[:2] - plane[2]
        band = g['near_ground_band_m']
        near = cloud[(residual > band[0]) & (residual < band[1])]
        tree = cKDTree(near[:, :2])
        axis, lateral = np.array(sup.axis), np.array(sup.lateral)
        ss = np.arange(g['domain_s'][0], g['domain_s'][1] + 1e-3, g['cell_m'])
        tt = np.arange(g['domain_t'][0], g['domain_t'][1] + 1e-3, g['cell_m'])
        regions = g.get('road_plane_regions', [])

        # 1-2. LiDAR grid, road-plane regions
        vertices, evidence = [], []
        for s in ss:
            for t in tt:
                xy = axis * s + lateral * t
                ids = tree.query_ball_point(xy, g['lidar_radius_m'])
                z = sup.ground(*xy)
                measured = len(ids) >= g['min_returns']
                z = float(np.percentile(near[ids, 2], g['percentile'])) if measured else z - g['fallback_below_plane_m']
                if any(_in_region(sup, r, s, t) for r in regions):
                    z = sup.ground(*xy)
                vertices.append([float(xy[0]), float(xy[1]), z])
                evidence.append({'lidar_points': len(ids), 'measured': measured})
        nt = len(tt)

        # 3. local planes
        planes, blended = [], 0
        for lp in g.get('local_planes', []):
            row = dict(lp)
            if 'coeff' not in row:
                c = np.array(lp['center_xy'])
                ids = tree.query_ball_point(c, lp['inner_radius_m'])
                if len(ids) < g['local_plane_min_points']:
                    row['skipped'] = f'{len(ids)} near-ground LiDAR returns < {g["local_plane_min_points"]}'
                    planes.append(row)
                    continue
                pts = near[ids]
                A = np.c_[pts[:, 0] - c[0], pts[:, 1] - c[1], np.ones(len(pts))]
                coeff = np.linalg.lstsq(A, pts[:, 2], rcond=None)[0]
                for _ in range(3):  # robust: drop the worst 20 % and refit
                    r = np.abs(A @ coeff - pts[:, 2])
                    keep = r <= np.percentile(r, 80)
                    coeff = np.linalg.lstsq(A[keep], pts[keep, 2], rcond=None)[0]
                row.update(coeff=coeff.tolist(), evidence={'type': 'LiDAR', 'points': len(ids),
                                                           'source': 'robust local plane of near-ground LiDAR'})
            planes.append(row)
        for v in vertices:
            props = []
            for p in planes:
                if 'coeff' not in p:
                    continue
                dx, dy = v[0] - p['center_xy'][0], v[1] - p['center_xy'][1]
                d = math.hypot(dx, dy)
                if d >= p['outer_radius_m']:
                    continue
                w = 1. if d <= p['inner_radius_m'] else (1 - (d - p['inner_radius_m']) / (p['outer_radius_m'] - p['inner_radius_m'])) ** 2
                a, b, c = p['coeff']
                props.append((w, a * dx + b * dy + c))
            if props:
                amount = max(w for w, _ in props)
                target = sum(w * z for w, z in props) / sum(w for w, _ in props)
                v[2] = v[2] * (1 - amount) + target * amount
                blended += 1

        # 4. access crossings
        overridden = []
        for i, v in enumerate(vertices):
            s, t = sup.st(v[0], v[1])
            w = max([_access_weight(c, s, t) for c in g.get('access_crossings', [])] or [0])
            if w:
                v[2] = v[2] * (1 - w) + sup.ground(v[0], v[1]) * w
                evidence[i]['height_override'] = 'access crossing (assumed)'
                overridden.append(i)

        # 5. extensions
        triangles, materials = [], []
        for i in range(len(ss) - 1):
            for j in range(nt - 1):
                n = i * nt + j
                triangles += [[n, n + nt, n + nt + 1], [n, n + nt + 1, n + 1]]
                cs, ct = (ss[i] + ss[i + 1]) / 2, (tt[j] + tt[j + 1]) / 2
                materials += [1 if any(_in_region(sup, r, cs, ct) for r in regions) else 0] * 2
        extended = 0
        for ext in g.get('extensions', []):
            es = np.arange(ext['s'][0], ext['s'][1] + 1e-3, g['cell_m'])
            et = np.arange(ext['t'][0], ext['t'][1] + 1e-3, g['cell_m'])
            start = len(vertices)
            for s in es:
                for t in et:
                    x, y = axis[0] * s + lateral[0] * t, axis[1] * s + lateral[1] * t
                    vertices.append([float(x), float(y), sup.ground(x, y)])
                    evidence.append({'measured': False, 'lidar_points': 0, 'basis': 'extension at road-plane height (assumed)'})
            m = len(et)
            for i in range(len(es) - 1):
                for j in range(m - 1):
                    n = start + i * m + j
                    triangles += [[n, n + m, n + m + 1], [n, n + m + 1, n + 1]]
                    materials += [1, 1]
            extended += len(vertices) - start

        # 6. clip below the modelled support
        clip, clipped, over = g['clip_below_support_m'], 0, set(overridden)
        for i, v in enumerate(vertices):
            q = sup.at(v[0], v[1])
            if q['z'] is None:
                continue
            target = q['z']
            if i in over and q['surface'] in ('Sidewalk_left', 'Sidewalk_right'):
                s, t = sup.st(v[0], v[1])
                for c in g.get('access_crossings', []):
                    if q['surface'] == 'Sidewalk_' + c['side']:
                        (rs0, rs1), (fs0, fs1) = c['ramp_s'], c['flat_s']
                        target -= c['lowering_m'] * _clamp01((s - rs0) / max(fs0 - rs0, 1e-9), (rs1 - s) / max(rs1 - fs1, 1e-9))
            if v[2] > target - clip:
                v[2] = target - clip
                clipped += 1
        summary = {'vertices': len(vertices), 'triangles': len(triangles), 'measured_vertices': sum(e['measured'] for e in evidence),
                   'assumed_vertices': sum(not e['measured'] for e in evidence), 'local_plane_vertices': blended,
                   'access_override_vertices': len(overridden), 'extension_vertices': extended,
                   'clipped_below_support_vertices': clipped}
        method = (f'astra ground-mesh: {g["cell_m"]} m street grid over s {g["domain_s"]}, t {g["domain_t"]}; heights from near-ground LiDAR '
                  f'(measured where returns exist, else the fitted plane); {len(g.get("local_planes", []))} local planes, '
                  f'{len(g.get("road_plane_regions", []))} road-plane regions, {len(g.get("access_crossings", []))} access crossings, '
                  f'{len(g.get("extensions", []))} extensions; clipped below the built road and sidewalks')
        write_new_json(run / out, {'producer': PRODUCER, 'method': method, 'source_spec': spec_rel,
                                   'source': 'derived/geometry/static_fused_v001.npz',
                                   'parameters': g, 'vertices': vertices, 'triangles': triangles, 'face_materials': materials,
                                   'vertex_evidence': evidence, 'local_planes': planes, 'summary': summary})
        log('specs', 'ground_mesh_complete', out=out, **summary)
        return {'out': out, **summary}
    except Exception as e:
        log('specs', 'ground_mesh_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Ground around the street as a mesh from the fused LiDAR')
    ap.add_argument('--run', required=True)
    ap.add_argument('--spec', required=True, help='street spec with road and ground blocks, relative to the run folder')
    ap.add_argument('--out', required=True, help='e.g. derived/static/ground_mesh_v001.json')
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(ground_mesh(a.run, a.spec, a.out), indent=2))


if __name__ == '__main__':
    main()
