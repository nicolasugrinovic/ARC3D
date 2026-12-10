"""camera_gains: each photo's exposure and white balance, as one gain per camera, frame and colour channel (feature
camera_gains).

    python -m toolkit.camera_gains --run RUN_DIR --out derived/light/camera_gains_v001.json [--every 2]

The six cameras expose and white-balance on their own and change over the drive (on a nuScenes scene: the right cameras
about one stop above CAM_FRONT, CAM_BACK half a stop below and warmer, the left ones drifting 0.6-0.8 stop with the auto
exposure). So a colour measured in one photo is not comparable with another's. The road is seen by every camera: the
fused static LiDAR's ground points (within GROUND_M of the road height) are projected into every EVERY-th keyframe photo
of every camera, where they are in view RANGE_M away and the nearest static point in their cell (a depth buffer of the
whole static cloud), and their colour is read at a quarter of the photo's resolution (each value the mean of a 4 x 4
pixel block), linear RGB. Per channel, log colour = log albedo(point) + log gain(photo) is solved by alternating medians
(cars and people over the road are outliers they ignore); the reference camera's median gain is 1. Writes per photo the
gains [r, g, b] (dividing a photo's linear colour by its gains gives the reference camera's exposure and white balance),
per camera its exposure in stops and white balance, the frames in between by interpolation in time, and how much the
gains explain (a road point's spread across photos before and after). A gain only: an offset (black level) would need
brighter surfaces than the road to separate. Never overwrites.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

from toolkit import photo_stats as ps
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.camera_gains'
FEATURE = 'camera_gains'
REFERENCE = 'CAM_FRONT'
GROUND_M = 0.15
RANGE_M = (3.0, 30.0)
N_POINTS = 30000
N_BUFFER = 150000
CELL = 2           # depth-buffer cell, in quarter-resolution pixels
ITERATIONS = 12
MIN_OBS = 150      # a photo with fewer road observations takes its gains from its neighbours in time


class CameraGainsError(RuntimeError):
    pass


def _group_median(values, groups, n):
    order = np.argsort(groups, kind='stable')
    bounds = np.searchsorted(groups[order], np.arange(n + 1))
    out = np.zeros(n)
    for i in range(n):
        s = values[order[bounds[i]:bounds[i + 1]]]
        out[i] = np.median(s) if len(s) else np.nan
    return out


def observations(run, every=2, n_points=N_POINTS, seed=0):
    """(point index, photo index, linear rgb) of the road points seen in every chosen photo, and the photos."""
    from toolkit.sidewalks import Ground
    cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())
    pts = np.load(run / 'derived/geometry/static_fused_v001.npz')['points'].astype(np.float64)
    ground = Ground(run)
    dz = pts[:, 2] - ground.z(pts[:, 0], pts[:, 1])
    rng = np.random.default_rng(seed)
    road = np.flatnonzero(np.abs(dz) < GROUND_M)
    road = rng.choice(road, min(n_points, len(road)), replace=False)
    buf = pts[rng.choice(len(pts), min(N_BUFFER, len(pts)), replace=False)]
    P, F, C, photos = [], [], [], []
    for cam in cams['camera_order']:
        spec = cams['cameras'][cam]
        W, H = spec['width'] // ps.STEP, spec['height'] // ps.STEP
        bottom = 0.82 if cam == 'CAM_BACK' else 0.95  # the ego car's body at the bottom of the frame
        for f in spec['frames'][::every]:
            K = np.array(f['K'])
            M = np.linalg.inv(np.array(f['world_from_cv']))

            def project(x):
                c = x @ M[:3, :3].T + M[:3, 3]
                uv = (c[:, :2] / np.maximum(c[:, 2:3], 1e-6)) @ K[:2, :2].T + K[:2, 2]
                return uv / ps.STEP, c[:, 2]
            buv, bz = project(buf)
            ok = (bz > 0.5) & (buv[:, 0] >= 0) & (buv[:, 0] < W) & (buv[:, 1] >= 0) & (buv[:, 1] < H)
            gw = W // CELL + 1
            depth = np.full((H // CELL + 1) * gw, np.inf)
            np.minimum.at(depth, (buv[ok, 1] // CELL).astype(int) * gw + (buv[ok, 0] // CELL).astype(int), bz[ok])
            uv, z = project(pts[road])
            keep = (z > RANGE_M[0]) & (z < RANGE_M[1]) & (uv[:, 0] >= 1) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < H * bottom)
            cell = (uv[keep, 1] // CELL).astype(int) * gw + (uv[keep, 0] // CELL).astype(int)
            idx = np.flatnonzero(keep)[z[keep] <= depth[cell] * 1.03 + 0.25]
            if len(idx) < 20:
                continue
            img = ps.photo(run, dict(f))  # linear RGB at quarter resolution
            rgb = img[uv[idx, 1].astype(int), uv[idx, 0].astype(int)]
            s = (rgb.max(1) < ps.linear(np.array(0.95))) & (rgb.min(1) > ps.linear(np.array(0.02)))
            P.append(idx[s]); C.append(rgb[s]); F.append(np.full(s.sum(), len(photos)))
            photos.append({'camera': cam, 'frame': f['index'], 'time_s': f.get('time_s')})
    if not photos:
        raise CameraGainsError('no photo sees the LiDAR road')
    P, F, C = np.concatenate(P), np.concatenate(F), np.concatenate(C)
    _, P = np.unique(P, return_inverse=True)
    return P, F, C, photos, cams


def fit(P, F, C, photos, reference=REFERENCE):
    """Per-photo log gains (n, 3) and per-point log albedos, by alternating medians."""
    L = np.log(np.maximum(C, 1e-5))
    n_pt, n_ph = P.max() + 1, len(photos)
    ref = np.array([p['camera'] == reference for p in photos])
    if not ref.any():
        ref[:] = True
    gains, albedo = np.zeros((n_ph, 3)), np.zeros((n_pt, 3))
    for ch in range(3):
        g = np.zeros(n_ph)
        for _ in range(ITERATIONS):
            a = _group_median(L[:, ch] - g[F], P, n_pt)
            g = _group_median(L[:, ch] - a[P], F, n_ph)
            g -= np.nanmedian(g[ref])
        gains[:, ch], albedo[:, ch] = g, a
    return gains, albedo, L


def camera_gains(run_dir, out_rel, every=2):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('light', 'camera_gains_start', out=out_rel, every=every)
    t0 = time.time()
    try:
        if not feature_enabled(FEATURE, run):
            raise CameraGainsError(f'`astra camera-gains` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        if (run / out_rel).exists():
            raise CameraGainsError(f'{out_rel} exists; never overwrite: choose a new version')
        P, F, C, photos, cams = observations(run, every)
        gains, albedo, L = fit(P, F, C, photos)
        counts = np.bincount(F, minlength=len(photos))
        mad = lambda x: float(np.median(np.abs(x - np.median(x))))  # noqa: E731
        before = L.mean(1) - _group_median(L.mean(1), P, P.max() + 1)[P]
        after = (L - gains[F] - albedo[P]).mean(1)
        per_frame, per_camera = {}, {}
        for cam in cams['camera_order']:
            rows = [(p['frame'], gains[i], counts[i]) for i, p in enumerate(photos) if p['camera'] == cam]
            good = [(fr, g) for fr, g, n in rows if n >= MIN_OBS]
            if not good:
                continue
            frs = np.array([fr for fr, _ in good])
            gs = np.array([g for _, g in good])
            every_frame = {}
            for f in cams['cameras'][cam]['frames']:  # the frames in between (and the poorly observed) by interpolation
                every_frame[f['index']] = [round(float(np.exp(np.interp(f['index'], frs, gs[:, ch]))), 4) for ch in range(3)]
            per_frame[cam] = every_frame
            stops = gs.mean(1) / np.log(2)
            per_camera[cam] = {'stops_median': round(float(np.median(stops)), 3), 'stops_sd': round(float(stops.std()), 3),
                               'stops_range': [round(float(stops.min()), 3), round(float(stops.max()), 3)],
                               'r_over_g': round(float(np.exp(np.median(gs[:, 0] - gs[:, 1]))), 4),
                               'b_over_g': round(float(np.exp(np.median(gs[:, 2] - gs[:, 1]))), 4),
                               'photos_fitted': len(good), 'photos_poor': len(rows) - len(good)}
        report = {'producer': PRODUCER, 'reference_camera': REFERENCE, 'every': every,
                  'method': __doc__.split('\n\n')[1].replace('\n', ' '),
                  'summary': {'observations': int(len(L)), 'road_points': int(P.max() + 1), 'photos': len(photos),
                              'spread_log_before': round(mad(before), 4), 'spread_log_after': round(mad(after), 4),
                              'seconds': round(time.time() - t0, 1)},
                  'cameras': per_camera, 'gains': per_frame,
                  'use': 'photo linear colour / gains[camera][frame] = the colour in the reference camera\'s exposure'}
        write_new_json(run / out_rel, report)
        log('light', 'camera_gains_complete', out=out_rel, **report['summary'])
        return report
    except Exception as e:
        log('light', 'camera_gains_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def load(run, rel):
    """gain(camera, frame) -> np.array([r, g, b]) from a camera_gains file (ones where the file has none)."""
    d = json.loads((pathlib.Path(run) / rel).read_text())['gains']
    return lambda cam, frame: np.array(d.get(cam, {}).get(str(frame), d.get(cam, {}).get(frame, [1.0, 1.0, 1.0])), float)


def lines(report, out_rel):
    s = report['summary']
    out = [f'{s["photos"]} photos, {s["observations"]} road observations of {s["road_points"]} LiDAR points -> {out_rel} '
           f'({s["seconds"]} s); a road point\'s spread across photos {s["spread_log_before"]} -> {s["spread_log_after"]} (log)']
    for cam, c in report['cameras'].items():
        out.append(f'  {cam}: {c["stops_median"]:+.2f} stops against {report["reference_camera"]} (sd {c["stops_sd"]:.2f} '
                   f'over the drive), R/G {c["r_over_g"]:.3f}, B/G {c["b_over_g"]:.3f}')
    return out


def main():
    ap = argparse.ArgumentParser(description='Each photo\'s exposure and white balance as gains, from the road all cameras see')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/light/camera_gains_v001.json')
    ap.add_argument('--every', type=int, default=2, help='every n-th keyframe (default 2)')
    a = ap.parse_args()
    require_project(a.run)
    try:
        print('\n'.join(lines(camera_gains(a.run, a.out, a.every), a.out)))
    except CameraGainsError as e:
        sys.exit(f'astra camera-gains: {e}')


if __name__ == '__main__':
    main()
