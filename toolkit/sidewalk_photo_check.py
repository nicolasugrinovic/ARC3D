"""sidewalk photo check: every sidewalk strip of a street spec against the photos, far ones included (feature
sidewalk_photo_check; a report after the audit, never a gate before the build).

    python -m toolkit.sidewalk_photo_check --run RUN_DIR --street derived/static/street_specs_vNNN.json
                                           --out outputs/validation/sidewalk_photos_vNNN.json

Each concrete strip (road.sidewalk_strips, or the curb_fits sidewalks; toolkit.sidewalk_strips) is walked every
far_curbs.STEP_M along its curb; each station is tested in every keyframe photo that has the masks (far_curbs.score:
points just inside the sidewalk on sidewalk pixels, points just across the curb on road pixels; object and building
masks block a pixel). A station is confirmed where at least one view agrees and no more disagree, contradicted where
CONTRA_VIEWS views or more put road where the sidewalk is and outnumber the agreeing ones, unseen otherwise.
Contradicted stretches of MIN_STRETCH_M or more are listed with the views for and against and the fix. Reported only.
"""
import argparse
import json
import pathlib

import numpy as np

from toolkit import far_curbs as tk_far
from toolkit import photo_stats as ps
from toolkit import sidewalk_strips
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.sidewalk_photo_check'
FEATURE = 'sidewalk_photo_check'
CONTRA_VIEWS, MIN_STRETCH_M = 2, 4.0


def check(run_dir, street_rel, out_rel, log=None):
    run = pathlib.Path(run_dir).resolve()
    log = log or RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    spec = json.loads((run / street_rel).read_text())
    from toolkit import sidewalks as tk_sidewalks
    ground = tk_sidewalks.Ground(run)
    masks = tk_far._views(run, ps.keyframes(run, 1))
    rows, stretches = [], []
    for s in sidewalk_strips.from_spec(spec):
        if s.get('surface', 'concrete') != 'concrete':
            continue
        c = s['curb']
        n_s = 1 if s['side'] == 'left' else -1
        step = max(1, int(round(tk_far.STEP_M / sidewalk_strips.SAMPLE_M)))
        states, views_for, views_against = [], [], []
        for i in range(0, len(c) - step, step):
            p, q = c[i], c[i + step]
            d = (q - p) / max(np.hypot(*(q - p)), 1e-9)
            n = np.array([-d[1], d[0]]) * n_s
            a, b, names = tk_far.score(masks, ground, p, q, n, float(s['width'][i]), s['curb_h'])
            state = 'contradicted' if (b >= CONTRA_VIEWS and b > a) else 'confirmed' if (a >= 1 and a >= b) else 'unseen'
            states.append(state)
            views_for.append(names)
            views_against.append(b)
        L = tk_far.STEP_M
        row = {'strip': s['id'], 'length_m': round(len(states) * L, 1),
               'confirmed_m': round(states.count('confirmed') * L, 1), 'contradicted_m': round(states.count('contradicted') * L, 1),
               'unseen_m': round(states.count('unseen') * L, 1)}
        rows.append(row)
        k = 0
        while k < len(states):
            if states[k] != 'contradicted':
                k += 1
                continue
            j = k
            while j < len(states) and states[j] == 'contradicted':
                j += 1
            if (j - k) * L >= MIN_STRETCH_M:
                stretches.append({'strip': s['id'], 'from_m': round(k * L, 1), 'to_m': round(j * L, 1),
                                  'views_against': int(np.median(views_against[k:j])),
                                  'views_for': sorted({v for x in views_for[k:j] for v in x})[:4],
                                  'text': f'`{s["id"]}` {k * L:g}-{j * L:g} m along its curb: the photos show road where the '
                                          f'sidewalk is (median {int(np.median(views_against[k:j]))} views)',
                                  'fix': 'cut the strip there (astra curbs --from <its curbs file> --cut, or its curb_xy from '
                                         'a new astra curbs run), or check the curb line against the photos'})
            k = j
    summary = {'strips': len(rows), 'checked_m': round(sum(r['length_m'] for r in rows), 1),
               'confirmed_m': round(sum(r['confirmed_m'] for r in rows), 1),
               'contradicted_m': round(sum(r['contradicted_m'] for r in rows), 1),
               'unseen_m': round(sum(r['unseen_m'] for r in rows), 1), 'stretches': len(stretches), 'photos': len(masks)}
    write_new_json(run / out_rel, {'producer': PRODUCER, 'street': street_rel, 'method': __doc__.split('\n\n')[2].strip(),
                                   'summary': summary, 'strips': rows, 'stretches': stretches})
    log('audit', 'sidewalk_photo_check', out=out_rel, **summary)
    return {'summary': summary, 'stretches': stretches}


def main():
    ap = argparse.ArgumentParser(description='Every sidewalk strip against the photos (reported)')
    ap.add_argument('--run', required=True)
    ap.add_argument('--street', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    require_project(a.run)
    if not feature_enabled(FEATURE, a.run):
        raise SystemExit(f'the sidewalk photo check is not part of this trial\'s toolkit version ({FEATURE} is off)')
    print(json.dumps(check(a.run, a.street, a.out)['summary'], indent=1))


if __name__ == '__main__':
    main()
