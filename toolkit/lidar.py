"""lidar: measurements in the fused static LiDAR, in street coordinates (s along the street axis, t across it).

    python -m toolkit.lidar --run RUN_DIR profile --s 94 101 --t -8 -2 [--z -0.4 0.7] [--bin 0.2] [--name right_curb]
    python -m toolkit.lidar --run RUN_DIR ground  --s 86 117 --t -46 -8 [--z -0.2 1.45] [--cell 1.5] [--quantile 0.2]
                            [--exclude-vehicles derived/agents/vehicle_specs_v014.json] [--at 101 -8 101 -17 ...] [--name courtyard]
    python -m toolkit.lidar --run RUN_DIR radial  --center 28.9 3.3 [--fit-center] [--z 0 13] [--bin 0.25] [--r-max 6]
                            [--base-z 0.1] [--name bottle]

Street coordinates: s = x·street_axis + y·street_lateral … from derived/geometry/world_v001.json (`street_axis_xy`,
`street_lateral_xy`); z is the local height. Points come from derived/geometry/static_fused_v001.npz.
profile  heights across a section: per t bin (width --bin, from the low end of --t), the point count and the 10/30/50/70/90 %
         height quantiles; the largest step between neighbouring bins in the 30 % line (a curb), and a plot.
ground   a robust plane over a region: the --quantile height of each --cell grid cell (5 points at least), parked vehicles'
         footprints left out (static vehicles of --exclude-vehicles, at their middle pose, plus 0.35 m), a RANSAC plane
         z = a·s + b·t + c (cells within 0.075 m; slopes within --max-slope), refined by least squares (cells within
         0.085 m), its RMSE, the same plane in local x, y, and the plane's height at each --at s t.
radial   a turned body's profile around a vertical axis through --center (local x, y; with
         --fit-center a robust circle fit moves it to the points' axis): per z bin, the point count, the 50 and 90 %
         radius and the azimuth span the LiDAR saw, and `profile_m` [[z above --base-z, median radius], ...] ready for a
         composite lathe part (--base-z defaults to the ground plane under the centre). With `smooth_composites`
         also `profile_smooth_m`: points away from the body (awnings, signs, people, trees) left out,
         a local quadratic fit over about 2 m kept sharp at real steps (a cap, a ledge), thinned to the fewest points
         within 1 cm; the bins the raw medians stray from it by more than 5 cm are listed as `smooth.spikes`.
Writes derived/lidar/<name>_<mode>_vNNN.json (+ .png for a profile or radial), never overwriting, logs to logs/main_logs.txt and
prints a short summary. Same method as the agents' own curb, courtyard and crossroad scripts, so its numbers can be
cited as `lidar` evidence.
Inside a trial the feature `astra_lidar` switches it (toolkit.runtime.feature_enabled); `radial` also needs
`composite_objects`, and its smoothed profile `smooth_composites`.
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np

from toolkit.ground import Ground
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.lidar'
FEATURE = 'astra_lidar'
SMOOTH_FEATURE = 'smooth_composites'
QUANTILES = [0.1, 0.3, 0.5, 0.7, 0.9]
# radial smoothing: a real step between adjacent bins, points kept near the curve, local fit half-width, thinning
# tolerance, and how far a raw median may stray before it is listed
STEP_M, INLIER_M, HALF_M, TOL_M, SPIKE_M = 0.15, 0.10, 1.0, 0.01, 0.05


class LidarError(RuntimeError):
    pass


def street_points(run):
    """(xyz, st, axis, lateral): the fused static points and their street coordinates."""
    w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    a, b = np.array(w['street_axis_xy'], float), np.array(w['street_lateral_xy'], float)
    xyz = np.load(run / 'derived/geometry/static_fused_v001.npz')['points']
    return xyz, xyz[:, :2] @ np.stack([a, b], axis=1), a, b


def _select(xyz, st, s, t, z):
    return (st[:, 0] >= s[0]) & (st[:, 0] < s[1]) & (st[:, 1] > t[0]) & (st[:, 1] < t[1]) & (xyz[:, 2] > z[0]) & (xyz[:, 2] < z[1])


def profile(run, s, t, z=(-0.4, 0.7), bin_m=0.2, min_points=3):
    xyz, st, _, _ = street_points(run)
    q = _select(xyz, st, s, t, z)
    bins = []
    for t0 in np.arange(t[0], t[1], bin_m):
        zz = xyz[q & (st[:, 1] >= t0) & (st[:, 1] < t0 + bin_m), 2]
        if len(zz) >= min_points:
            bins.append({'t': float(t0 + bin_m / 2), 'count': int(len(zz)), 'quantiles': np.quantile(zz, QUANTILES).tolist()})
    step = None
    for b0, b1 in zip(bins, bins[1:]):
        d = b1['quantiles'][1] - b0['quantiles'][1]
        if step is None or abs(d) > abs(step['height_change_m']):
            step = {'t': (b0['t'] + b1['t']) / 2, 'height_change_m': float(d), 'low_side_z': float(min(b0['quantiles'][1], b1['quantiles'][1])),
                    'high_side_z': float(max(b0['quantiles'][1], b1['quantiles'][1]))}
    return {'mode': 'profile', 's': list(s), 't': list(t), 'z': list(z), 'bin_m': bin_m, 'points': int(q.sum()),
            'quantile_levels': QUANTILES, 'bins': bins, 'largest_step': step,
            'method': 'Fused static LiDAR in the s/t box and z window; per t bin, point count and height quantiles; largest step of the 30 % line between neighbouring bins.'}, (xyz[q], st[q])


def _footprints_out(xyz, spec_path, margin=0.35):
    keep = np.ones(len(xyz), bool)
    for v in json.loads(pathlib.Path(spec_path).read_text())['vehicles']:
        if not v.get('static') or 'unannotated' in v['object_name']:
            continue
        p = v['poses'][len(v['poses']) // 2]
        c, si = math.cos(p['yaw']), math.sin(p['yaw'])
        d = (xyz[:, :2] - np.array(p['location'][:2])) @ np.array([[c, -si], [si, c]])
        length, width, _ = v['dimensions_lwh_m']
        keep &= ~((abs(d[:, 0]) < length / 2 + margin) & (abs(d[:, 1]) < width / 2 + margin))
    return keep


def ground(run, s, t, z=(-0.2, 1.45), cell=1.5, quantile=0.2, exclude=None, at=(), max_slope=(0.05, 0.07), seed=23, tries=1800):
    xyz, st, a, b = street_points(run)
    q = _select(xyz, st, s, t, z)
    xyz, st = xyz[q], st[q]
    keep = _footprints_out(xyz, run / exclude) if exclude else np.ones(len(xyz), bool)
    rows = []
    for s0 in np.arange(s[0], s[1], cell):
        for t0 in np.arange(t[0], t[1], cell):
            i = keep & (st[:, 0] >= s0) & (st[:, 0] < s0 + cell) & (st[:, 1] >= t0) & (st[:, 1] < t0 + cell)
            if i.sum() >= 5:
                rows.append([float(np.median(st[i, 0])), float(np.median(st[i, 1])), float(np.quantile(xyz[i, 2], quantile)), int(i.sum())])
    if len(rows) < 3:
        raise LidarError(f'only {len(rows)} grid cells with 5+ points in s {s}, t {t}: widen the region or the z window')
    arr = np.array(rows)
    X, zc = np.c_[arr[:, :2], np.ones(len(arr))], arr[:, 2]
    rng, best = np.random.default_rng(seed), None
    for _ in range(tries):
        ix = rng.choice(len(arr), 3, replace=False)
        try:
            coef = np.linalg.solve(X[ix], zc[ix])
        except np.linalg.LinAlgError:
            continue
        if abs(coef[0]) > max_slope[0] or abs(coef[1]) > max_slope[1]:
            continue
        inl = abs(X @ coef - zc) < 0.075
        score = float(np.sum(np.minimum(arr[inl, 3], 20)))
        if best is None or score > best[0]:
            best = (score, inl)
    if best is None:
        raise LidarError('no plane within the slope limits: raise --max-slope or check the region')
    inl = best[1]
    for _ in range(5):
        coef = np.linalg.lstsq(X[inl], zc[inl], rcond=None)[0]
        inl = abs(X @ coef - zc) < 0.085
    coef = np.linalg.lstsq(X[inl], zc[inl], rcond=None)[0]
    res = X @ coef - zc
    grad = a * coef[0] + b * coef[1]  # z = a*s + b*t + c with s = xy·axis, t = xy·lateral
    heights = [{'s': float(a_), 't': float(b_), 'z': float(coef[0] * a_ + coef[1] * b_ + coef[2])} for a_, b_ in zip(at[::2], at[1::2])]
    return {'mode': 'ground', 's': list(s), 't': list(t), 'z': list(z), 'cell_m': cell, 'quantile': quantile, 'excluded_vehicles_from': exclude,
            'points': int(len(xyz)), 'points_outside_vehicles': int(keep.sum()), 'cells': len(rows), 'inlier_cells': int(inl.sum()),
            'plane_s_t_1': coef.tolist(), 'slope_along_s_pct': float(100 * coef[0]), 'slope_across_t_pct': float(100 * coef[1]),
            'plane_local_xy': {'z_equals': 'gx*x + gy*y + c', 'gx': float(grad[0]), 'gy': float(grad[1]), 'c': float(coef[2])},
            'rmse_m': float(np.sqrt(np.mean(res[inl] ** 2))), 'heights_at': heights, 'cells_s_t_z_count': rows,
            'method': f'Fused static LiDAR; {quantile:.0%} height of each {cell} m cell with 5+ points; static vehicles excluded; '
                      'RANSAC plane (cells within 0.075 m) refined by least squares (within 0.085 m).'}


def _plot_profile(report, pts, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xyz, st = pts
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.scatter(st[:, 1], xyz[:, 2], s=2, alpha=0.3, color='#7f8c8d')
    if report['bins']:
        ts = [b['t'] for b in report['bins']]
        for k, color in ((1, '#c0392b'), (0, '#27ae60')):
            ax.plot(ts, [b['quantiles'][k] for b in report['bins']], '.-', color=color, label=f'{int(100 * QUANTILES[k])} %')
    if report['largest_step']:
        ax.axvline(report['largest_step']['t'], color='black', lw=0.8, label='largest step')
    ax.set_xlabel('t (m, across the street)')
    ax.set_ylabel('z (m)')
    ax.set_title(f's {report["s"][0]}..{report["s"][1]} m')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    with open(path, 'xb') as f:
        fig.savefig(f, dpi=100, format='png')
    plt.close(fig)


def _circle_fit(xy):
    """Least-squares circle (Kasa) through 2D points: (cx, cy, r)."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    sol, *_ = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)
    cx, cy = sol[:2]
    return float(cx), float(cy), float(math.sqrt(max(sol[2] + cx * cx + cy * cy, 0)))


def _thin(p, tol):
    """Douglas-Peucker: indices of the fewest points of the polyline p that stay within tol of it."""
    if len(p) < 3:
        return list(range(len(p)))
    a, b = p[0], p[-1]
    d = np.abs(np.cross(b - a, p - a)) / max(float(np.linalg.norm(b - a)), 1e-9)
    i = int(np.argmax(d))
    if d[i] <= tol:
        return [0, len(p) - 1]
    return _thin(p[:i + 1], tol)[:-1] + [i + k for k in _thin(p[i:], tol)]


def _local_quadratic(z, r, w, half):
    """Each bin's radius from a weighted quadratic fit of its neighbours within half (tricube weights; gaps are fine)."""
    out = r.copy()
    for i, z0 in enumerate(z):
        u = np.abs(z - z0) / half
        k = np.where(u < 1, (1 - u ** 3) ** 3, 0) * w
        if (k > 0).sum() >= 4:
            sw = np.sqrt(k)
            a = np.c_[np.ones_like(z), z - z0, (z - z0) ** 2] * sw[:, None]
            out[i] = np.linalg.lstsq(a, r * sw, rcond=None)[0][0]
    return out


def smooth_radial(z, r, pr, pz, bin_m):
    """A lathe profile without the bumps of single bins: start from a 3-bin median, then three times keep the points
    within INLIER_M of the curve, take each bin's median of those and fit _local_quadratic, separately on each side of a
    real step (the median changing by more than STEP_M between adjacent bins); thin to TOL_M."""
    from scipy.signal import medfilt
    rm = medfilt(r, 3)
    rm[0], rm[-1] = np.median(r[:2]), np.median(r[-2:])
    cuts = [0] + [i + 1 for i in range(len(z) - 1) if abs(rm[i + 1] - rm[i]) > STEP_M and z[i + 1] - z[i] < 1.5 * bin_m]
    cuts.append(len(z))
    curve, med, n = rm.copy(), r.copy(), np.ones(len(z))
    for _ in range(3):
        near = np.abs(pr - np.interp(pz, z, curve)) < INLIER_M
        for i, z0 in enumerate(z):
            q = near & (np.abs(pz - z0) < bin_m / 2)
            n[i] = q.sum()
            med[i] = np.median(pr[q]) if n[i] >= 5 else curve[i]
        for a, b in zip(cuts, cuts[1:]):
            curve[a:b] = _local_quadratic(z[a:b], med[a:b], np.sqrt(np.maximum(n[a:b], 1)), HALF_M) if b - a >= 4 else med[a:b]
    keep = sorted({a + k for a, b in zip(cuts, cuts[1:]) for k in _thin(np.c_[z[a:b], curve[a:b]], TOL_M)})
    off = r - curve
    calm = np.abs(off) <= SPIKE_M
    return {'profile_smooth_m': [[round(float(z[i]), 3), round(float(curve[i]), 3)] for i in keep],
            'smooth': {'steps_at_z': [round(float(z[c] + z[c - 1]) / 2, 3) for c in cuts[1:-1]],
                       'max_off_m': round(float(np.abs(off[calm]).max()), 3) if calm.any() else None,
                       'spikes': [{'z': round(float(z[i]), 3), 'r_q50': round(float(r[i]), 3), 'off_m': round(float(off[i]), 3)}
                                  for i in np.flatnonzero(~calm)],
                       'method': f'points within {INLIER_M} m of the curve (3 passes), per bin their median, a local '
                                 f'quadratic over {HALF_M} m either side kept apart at steps over {STEP_M} m between '
                                 f'adjacent bins, thinned to {TOL_M} m; spikes: raw medians more than {SPIKE_M} m off'}}


def radial(run, center, z=(0.0, 30.0), bin_m=0.25, r_max=6.0, fit_center=False, base_z=None, min_points=8, smooth=False):
    """A turned body's radius by height around a vertical axis (composite lathe profiles); with smooth, also the
    smoothed profile (smooth_radial)."""
    xyz = np.load(run / 'derived/geometry/static_fused_v001.npz')['points']
    w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    c = np.array(center, float)
    if base_z is None:
        base_z = Ground.load(run, w).z(c[0], c[1])
    near = (np.hypot(xyz[:, 0] - c[0], xyz[:, 1] - c[1]) < r_max) & (xyz[:, 2] > base_z + z[0]) & (xyz[:, 2] < base_z + z[1])
    pts = xyz[near]
    if len(pts) < min_points:
        raise LidarError(f'{len(pts)} LiDAR points within {r_max} m of {center} between {z[0]} and {z[1]} m above the ground')
    moved = None
    if fit_center:
        sel = pts[:, :2]
        for _ in range(3):  # refit without points far from the circle (awnings, poles, people)
            cx, cy, r = _circle_fit(sel)
            d = np.abs(np.hypot(sel[:, 0] - cx, sel[:, 1] - cy) - r)
            sel = sel[d < max(0.15, np.quantile(d, .7))]
        moved = float(np.hypot(cx - c[0], cy - c[1]))
        c = np.array([cx, cy])
    r = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
    az = np.degrees(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
    bins = []
    for z0 in np.arange(z[0], z[1], bin_m):
        q = (pts[:, 2] >= base_z + z0) & (pts[:, 2] < base_z + z0 + bin_m)
        if q.sum() >= min_points:
            a_ = np.sort(az[q])
            gaps = np.diff(np.r_[a_, a_[0] + 360])
            bins.append({'z': float(z0 + bin_m / 2), 'count': int(q.sum()), 'r_q50': float(np.median(r[q])),
                         'r_q90': float(np.quantile(r[q], .9)), 'az_span_deg': float(360 - gaps.max())})
    if not bins:
        raise LidarError('no height bin has enough points')
    prof = [[round(b['z'], 3), round(b['r_q50'], 3)] for b in bins]
    report = {'producer': PRODUCER, 'mode': 'radial', 'center_xy': c.tolist(), 'center_moved_m': moved, 'base_z': base_z,
              'z_range_above_base': list(z), 'bin_m': bin_m, 'r_max': r_max, 'points': int(len(pts)), 'bins': bins,
              'profile_m': prof,
              'method': 'radius of every fused static LiDAR point from the axis; per height bin its median (profile_m) and '
                        '90 % quantile; az_span_deg is the arc the points cover (one-sided views see less than 360)'}
    if smooth:
        report.update(smooth_radial(np.array([b['z'] for b in bins]), np.array([b['r_q50'] for b in bins]), r,
                                    pts[:, 2] - base_z, bin_m))
    return report, (r, pts[:, 2] - base_z)


def _plot_radial(report, data, f):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r, z = data
    k = max(1, len(r) // 20000)
    fig, ax = plt.subplots(figsize=(4.5, 6))
    ax.scatter(r[::k], z[::k], s=1, c='#999999', label='points')
    p = np.array(report['profile_m'])
    ax.plot(p[:, 1], p[:, 0], c='#c03030', lw=1.5, label='median radius (profile_m)')
    if 'profile_smooth_m' in report:
        q = np.array(report['profile_smooth_m'])
        ax.plot(q[:, 1], q[:, 0], c='#1f5fbf', lw=2, marker='o', ms=3, label='smoothed (profile_smooth_m)')
        for s in report['smooth']['spikes']:
            ax.annotate('spike', (s['r_q50'], s['z']), fontsize=7, color='#c03030')
    ax.set_xlabel('radius from the axis (m)')
    ax.set_ylabel('height above base_z (m)')
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    with open(f, 'xb') as fh:
        fig.savefig(fh, dpi=100, format='png')
    plt.close(fig)


def _next(run, name, mode):
    d = run / 'derived' / 'lidar'
    d.mkdir(parents=True, exist_ok=True)
    n = 1
    while (d / f'{name}_{mode}_v{n:03d}.json').exists():
        n += 1
    return d / f'{name}_{mode}_v{n:03d}.json'


def run_cli(run_dir, mode, name=None, **kw):
    run = pathlib.Path(run_dir).resolve()
    if not feature_enabled(FEATURE, run):
        raise LidarError(f'`astra lidar` is not part of this trial\'s toolkit version ({FEATURE} is off)')
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    if mode == 'radial' and not feature_enabled('composite_objects', run):
        raise LidarError('`astra lidar radial` is not part of this trial\'s toolkit version (composite_objects is off)')
    if mode == 'profile':
        report, pts = profile(run, **kw)
    elif mode == 'radial':
        report, pts = radial(run, smooth=feature_enabled(SMOOTH_FEATURE, run), **kw)
    else:
        report, pts = ground(run, **kw), None
    out = _next(run, name or 'region', mode)
    write_new_json(out, report)
    if pts is not None:
        (_plot_radial if mode == 'radial' else _plot_profile)(report, pts, out.with_suffix('.png'))
    rel = str(out.relative_to(run))
    if mode == 'radial':
        summary = {'json': rel, 'plot': rel[:-5] + '.png', 'points': report['points'], 'bins': len(report['bins']),
                   'center_xy': [round(v, 3) for v in report['center_xy']], 'center_moved_m': report['center_moved_m'],
                   'base_z': round(report['base_z'], 3), 'max_radius_m': round(max(b['r_q50'] for b in report['bins']), 3),
                   'height_m': round(report['bins'][-1]['z'], 2)}
        if 'profile_smooth_m' in report:
            summary.update(smooth_points=len(report['profile_smooth_m']), smooth_max_off_m=report['smooth']['max_off_m'],
                           spikes_at_z=[s['z'] for s in report['smooth']['spikes']], steps_at_z=report['smooth']['steps_at_z'])
    elif mode == 'profile':
        st = report['largest_step']
        summary = {'json': rel, 'plot': rel[:-5] + '.png', 'points': report['points'], 'bins': len(report['bins']),
                   'largest_step': st and {k: round(v, 3) for k, v in st.items()}}
    else:
        summary = {'json': rel, 'cells': report['cells'], 'inlier_cells': report['inlier_cells'], 'rmse_m': round(report['rmse_m'], 4),
                   'slope_along_s_pct': round(report['slope_along_s_pct'], 2), 'slope_across_t_pct': round(report['slope_across_t_pct'], 2),
                   'heights_at': [{k: round(v, 3) for k, v in h.items()} for h in report['heights_at']]}
    log('specs', f'lidar_{mode}', output=rel, **{k: v for k, v in summary.items() if k != 'json'})
    return summary


def main():
    ap = argparse.ArgumentParser(description='Measurements in the fused static LiDAR, in street coordinates')
    ap.add_argument('--run', required=True)
    sub = ap.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('profile', help='heights across a street section, binned along t')
    p.add_argument('--s', nargs=2, type=float, required=True)
    p.add_argument('--t', nargs=2, type=float, required=True)
    p.add_argument('--z', nargs=2, type=float, default=[-0.4, 0.7])
    p.add_argument('--bin', type=float, default=0.2, dest='bin_m')
    p.add_argument('--name')
    g = sub.add_parser('ground', help='a robust ground plane over a region')
    g.add_argument('--s', nargs=2, type=float, required=True)
    g.add_argument('--t', nargs=2, type=float, required=True)
    g.add_argument('--z', nargs=2, type=float, default=[-0.2, 1.45])
    g.add_argument('--cell', type=float, default=1.5)
    g.add_argument('--quantile', type=float, default=0.2)
    g.add_argument('--exclude-vehicles', dest='exclude', help='vehicle spec whose static vehicles are left out')
    g.add_argument('--at', nargs='+', type=float, default=[], help='s t pairs to report the plane height at')
    g.add_argument('--max-slope', nargs=2, type=float, default=[0.05, 0.07], help='largest |a| and |b| (rise per metre along s, t)')
    g.add_argument('--name')
    r = sub.add_parser('radial', help='a turned body\'s radius by height around a vertical axis (composite lathe profiles)')
    r.add_argument('--center', nargs=2, type=float, required=True, help='axis x y (local metres)')
    r.add_argument('--fit-center', action='store_true', help='move the axis to a robust circle fit of the points')
    r.add_argument('--z', nargs=2, type=float, default=[0.0, 30.0], help='height range above base_z')
    r.add_argument('--bin', type=float, default=0.25, dest='bin_m')
    r.add_argument('--r-max', type=float, default=6.0, dest='r_max', help='points within this distance of the axis')
    r.add_argument('--base-z', type=float, dest='base_z', help='height of the body\'s base (default: ground plane under it)')
    r.add_argument('--name')
    a = ap.parse_args()
    require_project(a.run)
    kw = {k: v for k, v in vars(a).items() if k not in ('run', 'mode', 'name')}
    for k in ('s', 't', 'z', 'max_slope', 'center'):
        if k in kw:
            kw[k] = tuple(kw[k])
    if a.mode == 'ground' and len(kw.get('at', [])) % 2:
        sys.exit('astra lidar ground: --at takes s t pairs')
    try:
        print(json.dumps(run_cli(a.run, a.mode, a.name, **kw), indent=1))
    except LidarError as e:
        sys.exit(f'astra lidar: {e}')


if __name__ == '__main__':
    main()
