"""vehicle-fit: vehicle mesh heights fitted to the car in the photos, bounded by its LiDAR, not stretched to its annotated box
(feature `fitted_meshes`).

    astra vehicle-fit --run RUN_DIR --spec derived/agents/vehicle_specs_vNNN.json --out derived/agents/vehicle_specs_vMMM.json
                      [--vehicles NAME ...]

vehicle-mesh stretches each SAM3D mesh to its annotated box. Those meshes can render taller than the cars in the photos:
their tops sit above the masks' tops, their bottoms below the masks' bottoms (the masks stop short of the tyres' contact
and shadow; the base itself is on the measured ground, within a few cm of the boxes' bottoms). For every meshed vehicle
with at least MIN_PHOTOS photos where its own mask is confirmed and not cut by the image border
(toolkit.vehicle_alignment), the height scale (about its base, which stays on the ground) is set so that the rendered
top edge meets the mask's top edge (the median over those photos; bisection), held within [MIN_SCALE, MAX_SCALE] and
never under its LiDAR roof (98th percentile of its returns in the upper half, at least MIN_ROOF of them, plus
ROOF_ALLOW_M): the LiDAR's highest returns sit under the photo's roof line, so the roof is a floor, not the height.
Length and width stay: astra align fits the footprint, bounded by the LiDAR. The meshes are not trimmed: the decimation
leaves them in hundreds of pieces and the wheels are separate pieces, so dropping small pieces would drop wheels.
The mesh is written as metric_meshes_<out version>/<instance_token>_<out version>.npz (colours, UVs and texture kept); the
out spec gets the new `metric_mesh_path`, `dimensions_lwh_m` and `mesh_fit`. Writes the report <out>_fit.json; never
overwrites. Run it after vehicle-mesh, before astra align.
"""
import argparse
import copy
import json
import pathlib
import re

import numpy as np

from toolkit import vehicle_alignment as va
from toolkit.align import lidar_points
from toolkit.runtime import RunLog, require_project, write_new_json

PRODUCER = 'toolkit.vehicle_fit'
FEATURE = 'fitted_meshes'
MIN_PHOTOS, MIN_ROOF, ROOF_ALLOW_M = 2, 20, 0.02
MIN_SCALE, MAX_SCALE = 0.85, 1.05
_JOB = None  # (scene, obs) for the worker processes (fork)


def lidar_roof(scene, v):
    """The 98th percentile of the car's own returns in the upper half of its box, in its frame (None: too few)."""
    l, w, h = v['dimensions_lwh_m']
    z = []
    for t, p in lidar_points(scene, v):
        R, T = scene.placement(v, t)
        loc = (p - T) @ R
        z.append(loc[(np.abs(loc[:, 0]) < l / 2 + 0.1) & (np.abs(loc[:, 1]) < w / 2 + 0.1) & (loc[:, 2] > 0.5 * h), 2])
    z = np.concatenate(z) if z else np.zeros(0)
    return (float(np.percentile(z, 98)), int(len(z))) if len(z) >= MIN_ROOF else (None, int(len(z)))


def top_gap(scene, v, obs, sz):
    """Median over the photos of the rendered top edge minus the mask's (px; negative: the render reaches higher)."""
    gaps = []
    for ob in obs:
        R, T = scene.placement(v, ob.frame['timestamp_us'])
        r = va.render_in(scene, v, ob, R, T, (1.0, 1.0, sz))
        if r is None:
            continue
        valid = ~ob.ignore
        rr, m = r & valid, ob.mask & valid
        if rr.any() and m.any():
            gaps.append(np.percentile(np.nonzero(rr)[0], 2) - np.percentile(np.nonzero(m)[0], 2))
    return float(np.median(gaps)) if gaps else None


def fit_one(name):
    scene, obs_all = _JOB
    v = next(x for x in scene.spec['vehicles'] if x['object_name'] == name)
    obs = [o for o in obs_all.get(name, []) if not o.cut]
    roof, n_roof = lidar_roof(scene, v)
    h = v['dimensions_lwh_m'][2]
    floor = max(MIN_SCALE, (roof + ROOF_ALLOW_M) / h) if roof is not None else MIN_SCALE
    row = {'object_name': name, 'photos': len(obs), 'roof_returns': n_roof, 'lidar_roof_m': round(roof, 3) if roof else None,
           'box_height_m': h, 'top_gap_px_before': top_gap(scene, v, obs, 1.0) if len(obs) >= MIN_PHOTOS else None}
    if len(obs) < MIN_PHOTOS or row['top_gap_px_before'] is None:
        return dict(row, scale_h=1.0, source='box (too few photos)')
    lo, hi = MIN_SCALE, MAX_SCALE
    for _ in range(12):  # the gap falls as the mesh grows
        mid = (lo + hi) / 2
        g = top_gap(scene, v, obs, mid)
        if g is None:
            break
        lo, hi = (lo, mid) if g < 0 else (mid, hi)
    sz = float(np.clip((lo + hi) / 2, floor, MAX_SCALE))
    return dict(row, scale_h=round(sz, 4), top_gap_px_after=top_gap(scene, v, obs, sz),
                source='photos' + (' (LiDAR roof floor)' if abs(sz - floor) < 1e-9 and floor > MIN_SCALE else ''))


def fit(run_dir, spec_rel, out, vehicles=None, workers=16, log=None):
    run = pathlib.Path(run_dir).resolve()
    if (run / out).exists():
        raise FileExistsError(f'{out} exists; never overwrite: choose a new version')
    spec = json.loads((run / spec_rel).read_text())
    scene = va.Scene(run, spec)
    obs = va.collect(scene, vehicles, workers=workers)
    names = [v['object_name'] for v in spec['vehicles'] if v.get('metric_mesh_path') and va.measurable(v)
             and (not vehicles or v['object_name'] in vehicles)]
    global _JOB
    _JOB = (scene, obs)
    if workers > 1 and len(names) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(workers, len(names))) as pool:
            rows = pool.map(fit_one, names, chunksize=1)
    else:
        rows = [fit_one(n) for n in names]
    m = re.search(r'_(v\d+)\.json$', out)
    tag = m.group(1) if m else 'fit'
    mesh_dir = run / 'derived' / 'agents' / f'metric_meshes_{tag}'
    new = copy.deepcopy(spec)
    by = {r['object_name']: r for r in rows}
    for i, v in enumerate(spec['vehicles']):
        r = by.get(v['object_name'])
        if not r or abs(r['scale_h'] - 1) < 1e-4:
            continue
        mesh = dict(np.load(run / v['metric_mesh_path']))
        mesh['vertices'] = (mesh['vertices'] * np.array([1.0, 1.0, r['scale_h']], np.float32)).astype(np.float32)
        mesh_dir.mkdir(parents=True, exist_ok=True)
        dst = mesh_dir / f'{v["instance_token"]}_{tag}.npz'
        if dst.exists():
            raise FileExistsError(dst)
        np.savez_compressed(dst, **mesh)
        l, w, h = v['dimensions_lwh_m']
        nv = new['vehicles'][i]
        nv['metric_mesh_path'] = str(dst.relative_to(run))
        nv['dimensions_lwh_m'] = [l, w, h * r['scale_h']]
        nv['mesh_fit'] = {'scale_h': r['scale_h'], 'source': r['source'], 'box_height_m': h, 'lidar_roof_m': r['lidar_roof_m'],
                          'evidence': 'astra vehicle-fit: mesh height fitted to the top edge of the car\'s own masks in its '
                                      'photos, never under its LiDAR roof, instead of its annotated box'}
    fitted = [r for r in rows if r['source'].startswith('photos')]
    new['producer_vehicle_fit'] = {'producer': PRODUCER, 'from': spec_rel, 'fitted': len(fitted)}
    write_new_json(run / out, new)
    summary = {'meshed': len(rows), 'fitted': len(fitted),
               'median_scale_h': round(float(np.median([r['scale_h'] for r in fitted])), 3) if fitted else None,
               'at_lidar_floor': sum('floor' in r['source'] for r in fitted),
               'median_top_gap_px_before': round(float(np.median([r['top_gap_px_before'] for r in fitted])), 1) if fitted else None,
               'median_top_gap_px_after': round(float(np.median([r['top_gap_px_after'] for r in fitted if r.get('top_gap_px_after') is not None])), 1) if fitted else None}
    write_new_json(run / out.replace('.json', '_fit.json'), {'producer': PRODUCER, 'spec': spec_rel, 'out': out,
                                                             'summary': summary, 'vehicles': rows})
    if log:
        log('vehicle_fit', 'complete', spec=spec_rel, out=out, **summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description='Vehicle mesh heights fitted to the car in the photos, bounded by its LiDAR')
    ap.add_argument('--run', required=True)
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True, help='new vehicle spec version; never overwritten')
    ap.add_argument('--vehicles', nargs='+')
    a = ap.parse_args()
    require_project(a.run)
    run = pathlib.Path(a.run).resolve()
    s = fit(run, a.spec, a.out, a.vehicles, log=RunLog(run / 'logs' / 'main_logs.txt', PRODUCER))
    print(f'{s["fitted"]} of {s["meshed"]} mesh heights fitted to the photos (median scale {s["median_scale_h"]}, '
          f'{s["at_lidar_floor"]} held at the LiDAR roof); top edge {s["median_top_gap_px_before"]} -> '
          f'{s["median_top_gap_px_after"]} px from the masks\' (median); wrote {a.out}')


if __name__ == '__main__':
    main()
