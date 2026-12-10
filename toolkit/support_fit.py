"""support-fit: lift or lower parked vehicles onto the built street surfaces, from an audit of the built scene.

    python -m toolkit.support_fit --run RUN_DIR --audit <tag> --spec derived/agents/vehicle_specs_v007.json
                                  --out derived/agents/vehicle_specs_v008.json [--tolerance 0.02] [--max-offset 1.0]

The audit's ground-contact check casts rays down from each vehicle's lower vertices onto the built support surfaces
(road, sidewalks, plaza, ground) and records the most negative gap (the deepest point below the surface, or the lowest
point above it), at every evaluated timestamp. For every static vehicle whose gap is beyond `--tolerance`, support-fit
adds the vertical correction that puts that point on the surface: `support_offset_m` (accumulated with any offset
already there) and `support_evidence`. For every moving vehicle with a gap at some timestamp, a headless Blender pass
over the audited scene fits, at each evaluated timestamp, pitch and roll to the surfaces under its lower vertices
(bounded 8 degrees) and the height so its deepest vertex touches, and writes `dynamic_support_poses` (position and
heading as the build animated it; 5-sample median). A correction larger than
`--max-offset`, or a vehicle with no surface under it, is not changed but reported: probably misplaced, not mis-supported.
With the feature `parked_support`, parked vehicles get the same fit when only their lowest points float
(the audit's strict lowest-band check): on one support surface (a slope), pitch and roll are fitted once, written as
`static_orientation_euler` with the matching `support_offset_m`; a vehicle whose lower vertices land on both the road
and a sidewalk stands across a curb, is not tilted (that would lean it onto the curb) and is reported under
`curb_overlap` (the problem list gives the shift that takes it off the curb).
With the feature `wheel_contact` (and an audit that measured the wheels, wheel_contact_<tag>.json) the fit is
made at the wheels instead: every vehicle with a wheel above the surface or more than
WHEEL_BAND below the target gets, at each evaluated timestamp, the height that centres its wheels on TARGET_M; when its
wheels differ by more than TILT_SPREAD_M, also the pitch and roll (bounded 8 degrees; least squares over its 3 or 4
wheels, levered at their centres) that put each TARGET_M into the surface, used only if every wheel then lies inside
the audit's band (else the height alone): a parked one as
`support_offset_m` and `static_orientation_euler` (median over the timestamps), a moving one as `dynamic_support_poses`
(5-sample median). A parked vehicle across a curb is reported under `curb_overlap` and not changed: its lower vertices
on the road and on a sidewalk (as above), a wheel on a sidewalk, or a part of it more than BODY_BELOW_M
lower against the surface than its wheels (resting on a raised road edge). Lowering its wheels to the road would push
its side into the curb; the problem list gives the shift that takes it off.
Writes the out spec (never overwrites); rebuild and re-audit with it.
"""
import argparse
import json
import pathlib

from toolkit import machine
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.support_fit'
FEATURE = 'parked_support'
WHEEL_FEATURE = 'wheel_contact'
TARGET_M, WHEEL_BAND = -0.015, 0.015  # wheels 1.5 cm into the surface; fitted when a wheel is above it or 1.5 cm deeper
MAX_TILT = 0.1405  # tan(8 degrees)
TILT_SPREAD_M = 0.03  # wheels closer than this in height: height only, no tilt
FLOAT_M, SINK_M = 0.02, 0.05  # the audit's wheel band (blender_modules/wheel_contact_v001.py)
BODY_BELOW_M = 0.06  # a part this much lower against the surface than the wheels rests on something raised
ROAD, RAISED = 'Metric_ground_and_road', ('Sidewalk_left', 'Sidewalk_right', 'Measured_pedestrian_plaza_support')


class SupportFitError(RuntimeError):
    pass


def _needs_fit(v, rows, tolerance):
    """Why a moving vehicle needs a support fit, or None."""
    import numpy as np
    gaps = rows['gaps'].get(v['object_name']) if rows else None
    if gaps is None:
        return None
    g = np.array([np.nan if x is None else x for x in gaps], float)
    low = np.array([np.nan if x is None else x for x in (rows.get('lowest', {}).get(v['object_name']) or [None] * len(gaps))], float)
    if np.all(np.isnan(g)):
        return None  # no surface under it at any time: misplaced, reported
    if np.nanmax(np.abs(g)) > tolerance or (not np.all(np.isnan(low)) and np.nanmax(np.abs(low)) > .10):
        return 'gap'
    return None


def straddles_curb(roots, share=.02):
    """Whether a vehicle's lower vertices land on the road and on a raised surface (sidewalk, plaza): across a curb."""
    total = sum(roots.values()) or 1
    return roots.get(ROAD, 0) / total >= share and sum(roots.get(r, 0) for r in RAISED) / total >= share


def _lowest_max(name, rows):
    import numpy as np
    low = [x for x in ((rows or {}).get('lowest', {}).get(name) or []) if x is not None]
    return float(np.max(np.abs(low))) if low else None


def _fit_static(run, blend, names, tag):
    """The Blender support pass for parked vehicles: {name: (roll, pitch, yaw, lift_m, hits)} from the median pose."""
    import numpy as np
    raw = _support_pass(run, blend, names, tag)
    out = {}
    for name, rows in raw.items():
        rows = [x for x in rows if x['hits']]
        if rows:
            med = lambda k, i=None: float(np.median([x[k] if i is None else x[k][i] for x in rows]))  # noqa: E731
            out[name] = (med('rotation_euler', 0), med('rotation_euler', 1), med('rotation_euler', 2), med('lift_m'),
                         int(np.median([x['hits'] for x in rows])))
    return out


def _fit_moving(run, blend, names, tag):
    """Run the Blender support pass for the moving vehicles: {name: dynamic_support_poses}."""
    import numpy as np
    raw = _support_pass(run, blend, names, tag)
    result = {}
    for name, rows in raw.items():
        if not rows or not any(x['hits'] for x in rows):
            continue
        yaw = np.unwrap([x['rotation_euler'][2] for x in rows])
        med = lambda a: np.array([np.median(a[max(0, i - 2):i + 3]) for i in range(len(a))])  # noqa: E731
        z = med(np.array([x['location'][2] for x in rows]))
        roll = med(np.array([x['rotation_euler'][0] for x in rows]))
        pitch = med(np.array([x['rotation_euler'][1] for x in rows]))
        result[name] = [{'timestamp_us': x['timestamp_us'], 'location': [x['location'][0], x['location'][1], float(z[i])],
                         'rotation_euler': [float(roll[i]), float(pitch[i]), float(yaw[i])]} for i, x in enumerate(rows)]
    return result


def _support_pass(run, blend, names, tag):
    """Run the Blender support pass (blender_support_entry.py) on the named vehicles: its raw rows per vehicle."""
    import subprocess
    import tempfile
    blender = machine.get('blender')
    entry = pathlib.Path(__file__).resolve().parent / 'blender_support_entry.py'
    (run / 'runtime').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run / 'runtime') as tmp:
        out = pathlib.Path(tmp) / 'support.json'
        log_path = run / 'logs' / f'support_fit_{tag}.stdout'
        with open(log_path, 'a') as fh:
            r = subprocess.run([blender, '--background', '--factory-startup', '--python-exit-code', '1', str(run / blend),
                                '--python', str(entry.parent / 'blender_run.py'), '--', str(entry), str(run), str(out), *names],
                               stdout=fh, stderr=subprocess.STDOUT,
                               timeout=3600)
        if r.returncode != 0:
            raise SupportFitError(f'Blender support pass failed; see {log_path}')
        return json.loads(out.read_text())


def wheel_pose(row):
    """(location, rotation_euler, tilt clamped) that puts this timestamp's wheels TARGET_M into the surface, or None."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    wheels = row['wheels']
    if not wheels:
        return None
    gaps = np.array([w['gap_m'] for w in wheels])
    xy = np.array([w.get('centre') or w['point'][:2] for w in wheels], float)
    c = np.r_[xy.mean(0), np.mean([w['point'][2] for w in wheels])]
    dz, a, b, clamped = TARGET_M - (gaps.max() + gaps.min()) / 2, 0.0, 0.0, False
    if len(wheels) >= 3 and gaps.max() - gaps.min() > TILT_SPREAD_M:
        A = np.c_[np.ones(len(xy)), xy[:, 0] - c[0], xy[:, 1] - c[1]]
        (tz, ta, tb), *_ = np.linalg.lstsq(A, TARGET_M - gaps, rcond=None)  # how far each wheel must move up (+)
        ta, tb = float(np.clip(ta, -MAX_TILT, MAX_TILT)), float(np.clip(tb, -MAX_TILT, MAX_TILT))
        after = gaps + tz + ta * (xy[:, 0] - c[0]) + tb * (xy[:, 1] - c[1])
        if after.max() <= FLOAT_M and after.min() >= -SINK_M:
            dz, a, b, clamped = float(tz), ta, tb, abs(ta) == MAX_TILT or abs(tb) == MAX_TILT
    delta = Rotation.from_euler('xy', [b, -a])  # z' = z + a x + b y for small angles
    cur = Rotation.from_euler('xyz', row['rotation_euler'])
    loc = delta.apply(np.array(row['location']) - c) + c + [0, 0, dz]
    return loc.tolist(), (delta * cur).as_euler('xyz').tolist(), clamped


def _wheels_off(rows):
    return any(w['gap_m'] > 0 or w['gap_m'] < TARGET_M - WHEEL_BAND for r in rows for w in r['wheels'])


def fit_wheels(data, wc, audit_tag, max_offset, parked, contact):
    """The wheel fit over every vehicle of the spec (modified in place): (fitted, skipped_large, curb, unsupported).
    `contact`: the audit's per-vehicle contact rows (scene_audit ground_contact), for the curb test."""
    import numpy as np
    fitted, skipped, curb, unsupported = [], [], [], []
    for v in data['vehicles']:
        rows = wc['vehicles'].get(v['object_name'])
        if not rows or not any(r['wheels'] for r in rows):
            unsupported.append(v['object_name'])
            continue
        if not _wheels_off(rows):
            continue
        c = contact.get(v['object_name']) or {}
        roots = c.get('support_roots') or {}
        wheel_min = min(w['gap_m'] for r in rows for w in r['wheels'])
        why = ('lower vertices on the road and on a sidewalk' if straddles_curb(roots) else
               'a wheel on a sidewalk' if any(set(w.get('supports', [w['support']])) & set(RAISED) for r in rows
                                              for w in r['wheels']) else
               f'a part {wheel_min - c["min_gap_m"]:.2f} m lower against the surface than its wheels (a raised edge)'
               if c.get('min_gap_m') is not None and wheel_min - c['min_gap_m'] > BODY_BELOW_M else None)
        if v['static'] and parked and why:
            worst = max(w['gap_m'] for r in rows for w in r['wheels'])
            curb.append({'object_name': v['object_name'], 'max_wheel_gap_m': round(worst, 3), 'support_roots': roots,
                         'why': why, 'not_fitted': 'stands across a curb: lowering its wheels would push its side into '
                                                   'the curb; move it off (problem list)'})
            continue
        poses = [(r, wheel_pose(r)) for r in rows]
        poses = [(r, p) for r, p in poses if p]
        gaps = [w['gap_m'] for r in rows for w in r['wheels']]
        if v['static']:
            r0, p0 = poses[len(poses) // 2]
            lift = float(np.median([p[0][2] - r['location'][2] for r, p in poses]))
            if abs(v.get('support_offset_m', 0.0) + lift) > max_offset:
                skipped.append({'object_name': v['object_name'], 'support_offset_m': v.get('support_offset_m', 0.0) + lift})
                continue
            old = v.get('support_offset_m', 0.0)
            v['support_offset_m'] = old + lift
            v['static_orientation_euler'] = p0[1]
            v['support_evidence'] = (f'astra support-fit from audit {audit_tag} (wheel contact): wheels {min(gaps):+.3f} to '
                                     f'{max(gaps):+.3f} m from the built surface; height {lift:+.3f} m and pitch/roll fitted so '
                                     f'its wheels are {abs(TARGET_M) * 100:.1f} cm into it' + ('; tilt clamped at 8 degrees' if p0[2] else '')
                                     + (f'; previous offset {old:+.3f} m' if old else ''))
            fitted.append({'object_name': v['object_name'], 'wheels': True, 'lift_m': round(lift, 4),
                           'max_wheel_gap_m': round(max(gaps), 4)})
        else:
            loc = np.array([p[0] for _, p in poses])
            eul = np.array([p[1] for _, p in poses])
            eul[:, 2] = np.unwrap(eul[:, 2])
            med = lambda a: np.array([np.median(a[max(0, i - 2):i + 3]) for i in range(len(a))])  # noqa: E731
            z, roll, pitch = med(loc[:, 2]), med(eul[:, 0]), med(eul[:, 1])
            v['dynamic_support_poses'] = [{'timestamp_us': r['timestamp_us'], 'location': [loc[i, 0], loc[i, 1], float(z[i])],
                                           'rotation_euler': [float(roll[i]), float(pitch[i]), float(eul[i, 2])]}
                                          for i, (r, _) in enumerate(poses)]
            v['dynamic_support_evidence'] = (f'astra support-fit from audit {audit_tag} (wheel contact): at each evaluated '
                                             f'timestamp, height, pitch and roll fitted so its wheels are {abs(TARGET_M) * 100:.1f} cm '
                                             'into the built surface (bounded 8 degrees); 5-sample median; position and heading unchanged')
            fitted.append({'object_name': v['object_name'], 'wheels': True, 'moving': True, 'max_wheel_gap_m': round(max(gaps), 4)})
    return fitted, skipped, curb, unsupported


def support_fit(run_dir, audit_tag, spec, out, tolerance=0.02, max_offset=1.0):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('fix', 'support_fit_start', audit=audit_tag, spec=spec, out=out)
    try:
        if (run / out).exists():
            raise SupportFitError(f'{out} exists; never overwrite: choose a new --out version')
        rows = [json.loads(l) for l in (run / 'logs' / 'main_logs.txt').read_text().splitlines() if l.startswith('{')]
        start = [r for r in rows if r.get('producer') == 'toolkit.audit' and r.get('action') == 'start'
                 and r.get('version') == audit_tag]
        if not start:
            raise SupportFitError(f'no audit {audit_tag} in the log')
        if start[-1].get('vehicle_spec') != spec:
            raise SupportFitError(f'audit {audit_tag} checked {start[-1].get("vehicle_spec")}, not {spec}: fit the spec that '
                                  'was built and audited')
        scene = run / 'outputs' / 'validation' / f'scene_audit_{audit_tag}.json'
        if not scene.is_file():
            raise SupportFitError(f'{scene.relative_to(run)} missing (audit stopped before the contact check?)')
        contact = {o['object']: o for o in json.loads(scene.read_text())['ground_contact']}
        rows_path = run / 'outputs' / 'validation' / f'contact_rows_{audit_tag}.json'
        rows = json.loads(rows_path.read_text()) if rows_path.is_file() else None
        data = json.loads((run / spec).read_text())
        fitted, skipped_large, dynamic_off, unsupported, moving = [], [], [], [], []
        parked = feature_enabled(FEATURE, run)
        tilt, curb = [], []
        wheel_path = run / 'outputs' / 'validation' / f'wheel_contact_{audit_tag}.json'
        if feature_enabled(WHEEL_FEATURE, run):
            if not wheel_path.is_file():
                raise SupportFitError(f'{wheel_path.relative_to(run)} missing: audit {audit_tag} did not measure the wheels '
                                      '(re-audit with this toolkit version)')
            fitted, skipped_large, curb, unsupported = fit_wheels(data, json.loads(wheel_path.read_text()), audit_tag,
                                                                  max_offset, parked, contact)
        for v in (data['vehicles'] if not feature_enabled(WHEEL_FEATURE, run) else []):
            c = contact.get(v['object_name'])
            if c is None or c.get('min_gap_m') is None:
                unsupported.append(v['object_name'])
                continue
            gap = c['min_gap_m']
            if not v['static']:  # judged per timestamp (a car may float at some and touch at others); fitted below
                if _needs_fit(v, rows, tolerance):
                    moving.append(v)
                elif c.get('off_surface_count') or c.get('missing_support_pose_count'):
                    dynamic_off.append({'object_name': v['object_name'], 'min_gap_m': gap, 'max_gap_m': c.get('max_gap_m'),
                                        'off_surface_timestamps': c['off_surface_count'],
                                        'not_fitted': 'no contact rows in the audit' if not rows else 'no surface under it'})
                continue
            low = _lowest_max(v['object_name'], rows)
            if parked and low is not None and low > .10:  # only the lowest points float: tilt, or a curb under it
                roots = c.get('support_roots') or {}
                if straddles_curb(roots):
                    curb.append({'object_name': v['object_name'], 'lowest_gap_m': round(low, 3),
                                 'support_roots': roots, 'not_tilted': 'stands across a curb: move it off (problem list)'})
                elif abs(gap) <= max_offset:
                    tilt.append(v)
                    continue
            if abs(gap) <= tolerance:
                continue
            if abs(gap) > max_offset:
                skipped_large.append({'object_name': v['object_name'], 'min_gap_m': gap})
                continue
            old = v.get('support_offset_m', 0.0)
            v['support_offset_m'] = old - gap
            roots = ', '.join(sorted(c.get('support_roots', {}))) or 'built support'
            v['support_evidence'] = (f'astra support-fit from audit {audit_tag}: lowest rendered lower vertex {gap:+.3f} m from '
                                     f'the built support surface ({roots}); vertical correction only'
                                     + (f'; previous offset {old:+.3f} m ({v.get("support_evidence", "")})' if old else ''))
            fitted.append({'object_name': v['object_name'], 'gap_m': gap, 'support_offset_m': v['support_offset_m']})
        if tilt and not feature_enabled(WHEEL_FEATURE, run):
            fits = _fit_static(run, start[-1]['blend'], [v['object_name'] for v in tilt], audit_tag)
            for v in tilt:
                f = fits.get(v['object_name'])
                if f is None:
                    dynamic_off.append({'object_name': v['object_name'], 'not_fitted': 'no support hits in the Blender pass'})
                    continue
                roll, pitch, yaw, lift, hits = f
                old = v.get('support_offset_m', 0.0)
                if abs(old + lift) > max_offset:
                    skipped_large.append({'object_name': v['object_name'], 'support_offset_m': old + lift})
                    continue
                v['support_offset_m'] = old + lift
                v['static_orientation_euler'] = [roll, pitch, yaw]
                v['support_evidence'] = (f'astra support-fit from audit {audit_tag}: parked, lowest points off the surface; '
                                         f'pitch {pitch * 57.2958:+.1f} and roll {roll * 57.2958:+.1f} degrees fitted to the '
                                         f'built support surface under its lower vertices ({hits} hits; bounded 8 degrees), '
                                         f'height {lift:+.3f} m so the deepest vertex touches'
                                         + (f'; previous offset {old:+.3f} m' if old else ''))
                fitted.append({'object_name': v['object_name'], 'parked_tilt_deg': [round(roll * 57.2958, 2),
                               round(pitch * 57.2958, 2)], 'support_offset_m': v['support_offset_m']})
        if moving and not feature_enabled(WHEEL_FEATURE, run):
            poses = _fit_moving(run, start[-1]['blend'], [v['object_name'] for v in moving], audit_tag)
            for v in moving:
                if v['object_name'] not in poses:
                    dynamic_off.append({'object_name': v['object_name'], 'not_fitted': 'no support hits in the Blender pass'})
                    continue
                v['dynamic_support_poses'] = poses[v['object_name']]
                tilt = max(max(abs(p['rotation_euler'][0]), abs(p['rotation_euler'][1])) for p in poses[v['object_name']])
                v['dynamic_support_evidence'] = (f'astra support-fit from audit {audit_tag}: at each evaluated timestamp, pitch and '
                                                 f'roll fitted to the built support surfaces under the lower vertices (bounded '
                                                 f'8 degrees; max {tilt * 57.2958:.1f}) and the height set so the deepest vertex '
                                                 'touches; 5-sample median; position and heading unchanged')
                fitted.append({'object_name': v['object_name'], 'moving': True, 'max_tilt_deg': round(tilt * 57.2958, 2)})
        data['support_fit'] = {'producer': PRODUCER, 'audit': audit_tag, 'source_spec': spec, 'tolerance_m': tolerance,
                               **({'wheel_target_m': TARGET_M} if feature_enabled(WHEEL_FEATURE, run) else {}),
                               'max_offset_m': max_offset, 'fitted': fitted, 'not_applied_larger_than_max': skipped_large,
                               'dynamic_off_surface': dynamic_off, 'no_support_measured': unsupported,
                               **({'curb_overlap': curb} if parked else {})}
        write_new_json(run / out, data)
        summary = {'out': out, 'fitted': len(fitted), 'not_applied_larger_than_max': skipped_large,
                   'dynamic_off_surface': [d['object_name'] for d in dynamic_off], 'no_support_measured': unsupported,
                   **({'curb_overlap': [x['object_name'] for x in curb]} if parked else {})}
        log('fix', 'support_fit_complete', **{k: v for k, v in summary.items()})
        return summary
    except Exception as e:
        log('fix', 'support_fit_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def _built_specs(run, audit_tag):
    """The agent recipe the audited .blend was built from (its street and composites files)."""
    a = json.loads((run / 'outputs' / 'validation' / f'audit_{audit_tag}.json').read_text())
    version = pathlib.Path(a['blend']).stem.rsplit('_', 1)[-1]
    built = json.loads((run / 'outputs' / 'validation' / f'build_{version}.json').read_text()).get('recipe')
    expanded = json.loads((run / built).read_text())
    source = expanded.get('source_recipe', built)
    return json.loads((run / source).read_text()) if source != built else expanded


def fit_objects(run_dir, audit_tag, street=None, street_out=None, composites=None, composites_out=None, max_offset=1.0):
    """Feature object_contact: every street object the audit found off (floating or sunk
    more than 0.10 m, object_contact_<tag>.json) moved by -gap, so its deepest point rests on the surface under it: a
    street object of the street spec gets support_offset_m (added to any it has), a composite its base_z. A correction
    larger than max_offset (probably misplaced) and an object of another kind (a bridge line, other) are reported, not
    changed. Writes the new street spec and composites file (never overwrites)."""
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('fix', 'object_support_fit_start', audit=audit_tag, street=street, composites=composites)
    try:
        if not feature_enabled('object_contact', run):
            raise SupportFitError('street objects are not measured in this toolkit version (feature object_contact)')
        report = run / 'outputs' / 'validation' / f'object_contact_{audit_tag}.json'
        if not report.is_file():
            raise SupportFitError(f'no {report.name}: audit {audit_tag} did not measure street objects')
        for path, out in ((street, street_out), (composites, composites_out)):
            if bool(path) != bool(out):
                raise SupportFitError('give each spec with its new version: --street with --street-out, --composites with '
                                      '--composites-out')
            if out and (run / out).exists():
                raise SupportFitError(f'{out} exists; never overwrite: choose a new version')
        recipe = _built_specs(run, audit_tag)
        for key, path in (('street', street), ('composites', composites)):
            if path and recipe.get(key) != path:
                raise SupportFitError(f'audit {audit_tag} checked a scene built from {key} {recipe.get(key)}, not {path}: '
                                      'fit the spec that was built and audited')
        rows = json.loads(report.read_text())['objects']
        off = [r for r in rows if r['state'] in ('floating', 'sunk')]
        data = {k: json.loads((run / p).read_text()) for k, p in (('street', street), ('composites', composites)) if p}
        by_id = {k: {o.get('id'): o for o in d.get('objects', []) if isinstance(o, dict)} for k, d in data.items()}
        fitted, large, not_ours = [], [], []
        for r in off:
            move = round(-r['gap_m'], 4)
            evidence = (f'astra support-fit from audit {audit_tag}: deepest point {r["gap_m"]:+.3f} m from {r.get("surface")}; '
                        f'moved {move:+.3f} m')
            kind = {'street': 'street', 'composite': 'composites'}.get(r['source'])
            item = by_id.get(kind, {}).get(r['object'] if kind == 'street' else r['spec_id']) if kind else None
            if item is None:
                not_ours.append({'object': r['object'], 'source': r['source'], 'gap_m': r['gap_m'],
                                 'why': 'not in the street spec or composites given' if kind else 'move it in its own spec'})
                continue
            if abs(move) > max_offset:
                large.append({'object': r['object'], 'gap_m': r['gap_m']})
                continue
            if kind == 'street':
                total = round(float(item.get('support_offset_m') or 0) + move, 4)
                if abs(total) > max_offset:
                    large.append({'object': r['object'], 'gap_m': r['gap_m'], 'total_offset_m': total})
                    continue
                item['support_offset_m'], item['support_evidence'] = total, evidence
            else:
                item['base_z'] = round(float(item['base_z']) + move, 4)
                item['support_evidence'] = evidence
            fitted.append({'object': r['object'], 'spec': kind, 'moved_m': move})
        for k, out in (('street', street_out), ('composites', composites_out)):
            if out:
                write_new_json(run / out, data[k])
        summary = {'audit': audit_tag, 'objects_off': len(off), 'fitted': fitted,
                   'not_applied_larger_than_max': large, 'not_in_these_specs': not_ours,
                   'unsupported': [r['object'] for r in rows if r['state'] == 'unsupported'],
                   'next': 'name the new files in a new recipe, rebuild and re-audit'}
        log('fix', 'object_support_fit_complete', fitted=len(fitted), larger_than_max=len(large), not_in_these_specs=len(not_ours))
        return summary
    except Exception as e:
        log('fix', 'object_support_fit_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Lift or lower parked vehicles (and street objects) onto '
                                             'the built street surfaces, from an audit')
    ap.add_argument('--run', required=True)
    ap.add_argument('--audit', required=True, help='audit tag of the built scene')
    ap.add_argument('--spec', help='the vehicle spec that scene was built from')
    ap.add_argument('--out', help='the new vehicle spec version to write')
    ap.add_argument('--street', help='street objects: the street spec that scene was built from')
    ap.add_argument('--street-out', help='street objects: the new street spec version to write')
    ap.add_argument('--composites', help='street objects: the composites file that scene was built from')
    ap.add_argument('--composites-out', help='street objects: the new composites version to write')
    ap.add_argument('--tolerance', type=float, default=0.02)
    ap.add_argument('--max-offset', type=float, default=1.0)
    a = ap.parse_args()
    require_project(a.run)
    if bool(a.spec) != bool(a.out):
        ap.error('--spec and --out go together')
    if not a.spec and not a.street and not a.composites:
        ap.error('give the vehicle spec (--spec, --out) and/or the street objects\' files (--street, --street-out, '
                 '--composites, --composites-out)')
    out = {}
    if a.spec:
        out['vehicles'] = support_fit(a.run, a.audit, a.spec, a.out, a.tolerance, a.max_offset)
    if a.street or a.composites:
        out['street_objects'] = fit_objects(a.run, a.audit, a.street, a.street_out, a.composites, a.composites_out,
                                            a.max_offset)
    print(json.dumps(out if len(out) > 1 else next(iter(out.values())), indent=2))


if __name__ == '__main__':
    main()
