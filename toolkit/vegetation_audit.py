"""vegetation check: every hedge, shrub and grass area of a built scene against the photos and the street (feature
vegetation_refit; not a fixed shape rule, the agent sees the errors and corrects them).

    python -m toolkit.vegetation_audit --run RUN_DIR --blend outputs/<scene>_vNNN.blend --street <street spec>
                                       --out outputs/validation/vegetation_vNNN.json

The scene is rendered from the source cameras in every EVERY-th keyframe (2) with one flat colour per hedge, shrub and grass
area (the tree check's renderer, tree_ids_v001, with those kinds) and compared, as the tree check compares trees, with
the photos' hedge, bush and grass masks (outdoor3D's and astra segment's): per object its share on those masks and,
against the masks it matches, its width and height ratios (median over the views that see it). Flagged: too big (wider
than WIDE or taller than TALL times its masks), extra (under EXTRA_SHARE of it on the masks in EXTRA_VIEWS views or
more), and on the street: ON_STREET or more of its ground footprint (where its leaves reach the ground) on the modelled
road or a paved sidewalk strip (a sidewalk strip whose surface is grass is not paving). Each flagged object comes with the
fix: `astra vegetation --refit <id>` and the shape the photos show. Writes the report (never overwrites) and a sheet of
the worst views (green: built and seen, red: built where the photos show none, blue: seen and not built). Reported,
never pass or fail.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

from toolkit import tree_audit as ta
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.vegetation_audit'
FEATURE = 'vegetation_refit'
KINDS = ('hedge', 'shrub', 'grass')
PROMPTS = ('hedge', 'bush', 'grass')
WIDE, TALL = 1.5, 1.5
ON_STREET = 0.25
LOW_M = 0.4      # leaves starting this low or lower stand on the ground there
SAMPLE_M = 0.25  # footprint sampling step
EVERY = 2        # every 2nd keyframe (the tree check: 4): hedges and shrubs are low and near
PAVED = ('Metric_ground_and_road', 'Measured_pedestrian_plaza_support')


class VegetationAuditError(RuntimeError):
    pass


def _far_side(line, ego):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'blender_modules'))
    import vegetation_v001
    return vegetation_v001.far_side(line, ego)


def _in_polygon(pts, poly):
    from matplotlib.path import Path as MP
    return MP(np.asarray(poly, float)[:, :2]).contains_points(pts)


def footprint(o, ego=None):
    """[x, y] points where the object's leaves reach the ground (SAMPLE_M apart)."""
    if o['kind'] in ('grass',) or (o['kind'] == 'hedge' and o.get('outline_xy')):
        poly = np.asarray(o['outline_xy'], float)
        lo, hi = poly.min(0), poly.max(0)
        g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], SAMPLE_M), np.arange(lo[1], hi[1], SAMPLE_M)), -1).reshape(-1, 2)
        return g[_in_polygon(g, poly)] if len(g) else g
    if o['kind'] == 'hedge':
        line = np.asarray(o['line_xy'], float)[:, :2]
        half = float(o['depth_m']) / 2
        bottoms = o.get('bottoms') or [0.0] * len(line)
        far = _far_side(line.tolist(), ego) if o.get('bottoms') else None
        pts = []
        for k in range(len(line) - 1):
            a, b = line[k], line[k + 1]
            d = b - a
            L = max(np.hypot(*d), 1e-9)
            nl = np.array([-d[1], d[0]]) / L
            for t in np.arange(0, 1, SAMPLE_M / L):
                c = a + d * t
                raised = (bottoms[k] + (bottoms[k + 1] - bottoms[k]) * t) > LOW_M
                for u in np.arange(-half, half + 1e-9, SAMPLE_M):
                    if raised and (far is None or np.sign(u) != far):  # a raised stretch stands only on its far side
                        continue
                    pts.append(c + nl * u)
        return np.array(pts) if pts else np.zeros((0, 2))
    c = np.asarray(o['location'][:2], float)  # a shrub: the disc of its lowest width
    prof = o.get('crown_profile')
    r = float(prof[0][1]) if prof else float(o['radius'])
    g = np.stack(np.meshgrid(np.arange(-r, r + 1e-9, SAMPLE_M), np.arange(-r, r + 1e-9, SAMPLE_M)), -1).reshape(-1, 2)
    return c + g[np.hypot(*g.T) <= r]


def street_share(o, sup, spec):
    """Share of the object's ground footprint on the modelled road or paved sidewalks."""
    grass_strips = {x['id'] for x in (spec.get('road') or {}).get('sidewalk_strips', []) if x.get('surface') == 'grass'}
    pts = footprint(o, spec['world'].get('ego_path_local'))
    if not len(pts):
        return 0.0, 0
    paved = 0
    for x, y in pts:
        at = sup.at(float(x), float(y))
        s = at.get('surface')
        if s in PAVED or (s and s.startswith('Sidewalk') and at.get('strip') not in grass_strips):
            paved += 1
    return paved / len(pts), len(pts)


def refit_hint(o, flags):
    """The `astra vegetation --refit` options the flags suggest; the agent chooses after looking at the photos."""
    opts = []
    if o['kind'] == 'shrub':
        length = o.get('length_m')
        width = o.get('width_m')
        if length and width and length > 1.6 * width:
            opts.append('--as hedge')
    if 'on the street' in flags:
        opts.append('--keep-off sidewalk')
    if 'too tall' in flags or 'too big' in flags:
        opts.append('--raise')
    return ' '.join(opts) or '--as hedge|shrub (the shape the photos show)'


def check(run_dir, blend, out, street_rel, frames=None, log=None):
    from toolkit.ground_mesh import Support
    run = pathlib.Path(run_dir).resolve()
    log = log or RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    if (run / out).exists():
        raise VegetationAuditError(f'{out} exists; never overwrite: choose a new version')
    spec = json.loads((run / street_rel).read_text())
    objs = {o['id']: o for o in spec.get('objects', []) if o.get('kind') in KINDS}
    if not objs:
        report = {'producer': PRODUCER, 'blend': str(blend), 'street': street_rel, 'summary': {'objects': 0, 'flagged': 0},
                  'objects': [], 'review_sheet': None}
        write_new_json(run / out, report)
        return report
    frames = frames or ta.check_frames(run, EVERY)
    rep = ta.check(run, blend, out, frames=frames, log=log, kinds=KINDS, prompts=PROMPTS, label='vegetation', write=False)
    sup = Support(spec, run)
    seen = {t['tree_id']: t for t in rep['trees']}
    rows = []
    for oid, o in sorted(objs.items()):
        t = seen.get(oid, {})
        flags = []
        if 'extra' in t.get('flags', []):
            flags.append('extra')
        if (t.get('width_ratio') or 0) > WIDE:
            flags.append('too big')
        if (t.get('height_ratio') or 0) > TALL:
            flags.append('too tall')
        share, n = street_share(o, sup, spec)
        if share >= ON_STREET:
            flags.append('on the street')
        rows.append({'id': oid, 'kind': o['kind'], 'views': t.get('views', 0), 'median_iou': t.get('median_iou'),
                     'median_on_masks': t.get('median_on_trees'), 'width_ratio': t.get('width_ratio'),
                     'height_ratio': t.get('height_ratio'), 'worst': t.get('worst'), 'street_share': round(share, 2),
                     'footprint_samples': n, 'flags': flags, 'refit': refit_hint(o, flags) if flags else None})
    flagged = [r for r in rows if r['flags']]
    summary = {'objects': len(rows), 'seen': len(seen), 'flagged': len(flagged),
               **{f: sum(f in r['flags'] for r in rows) for f in ('too big', 'too tall', 'extra', 'on the street')},
               'mean_view_iou': rep['summary']['mean_view_iou'], 'missing_regions': rep['summary']['missing_regions']}
    report = {'producer': PRODUCER, 'blend': str(blend), 'street': street_rel, 'method': __doc__.split('\n\n')[2].strip(),
              'summary': summary, 'objects': rows, 'views': rep['views'], 'review_sheet': rep['review_sheet']}
    write_new_json(run / out, report)
    log('audit', 'vegetation_check', out=out, **summary)
    return report


def main():
    ap = argparse.ArgumentParser(description='Every hedge, shrub and grass area of a built scene against the photos and the street (reported)')
    ap.add_argument('--run', required=True)
    ap.add_argument('--blend', required=True)
    ap.add_argument('--street', required=True)
    ap.add_argument('--out', required=True, help='e.g. outputs/validation/vegetation_v001.json')
    a = ap.parse_args()
    require_project(a.run)
    if not feature_enabled(FEATURE, a.run):
        raise SystemExit(f'the vegetation check is not part of this trial\'s toolkit version ({FEATURE} is off)')
    print(json.dumps(check(a.run, a.blend, a.out, a.street)['summary'], indent=1))


if __name__ == '__main__':
    main()
