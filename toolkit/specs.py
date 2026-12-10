"""specs check: are the agent's spec files well-formed enough to build and audit? (formats: docs/spec_formats.md)

    python -m toolkit.specs check --run RUN_DIR --vehicles derived/agents/vehicle_specs_v002.json [--jobs JOBS ...]

Errors (exit 1): missing or ill-typed fields, values out of physical range, a body that cannot be built, files that do
not exist, an observed view that is not a real camera frame. Warnings: things to look at, e.g. annotated vehicles that are
neither placed nor excluded, a front direction left ambiguous. Writes nothing.
Sections: vehicles (step 2b), street + ground + rear road (step 2c), buildings + textures (step 2a), traced outlines.
"""
import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np

from toolkit.runtime import RunLog, feature_enabled, require_project, scene_id

PRODUCER = 'toolkit.specs'
CONFIDENCE = {'lidar', 'triangulated', 'ground-contact', 'image-review', 'assumed'}
STYLES = {'sedan', 'suv', 'bicycle', 'motorcycle'}
TOKEN = re.compile(r'[0-9a-f]{32}|unannotated_[\w.-]+')
NAME = re.compile(r'[A-Za-z][\w.-]*')
DIMS = {'l': (0.3, 25.0), 'w': (0.2, 4.0), 'h': (0.3, 5.0)}
MARGIN_M = 200.0    # poses may lie this far outside the fused LiDAR bounds (vehicles beyond the LiDAR range, motion
                    # extrapolated past the last annotation); global coordinates by mistake are hundreds of metres off
TIME_MARGIN_S = 2.0
MAX_SUPPORT_OFFSET_M = 1.0


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def err(self, where, msg):
        self.errors.append(f'{where}: {msg}')

    def warn(self, where, msg):
        self.warnings.append(f'{where}: {msg}')


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _vec(x, n):
    return isinstance(x, list) and len(x) == n and all(_num(v) for v in x)


def _path(run, p):
    p = pathlib.Path(p)
    return p if p.is_absolute() else run / p


_SEEN = {}


def _seen(run):
    """The annotation boxes a photo shows (toolkit/seen.py), once per data folder and its tables' state."""
    t = pathlib.Path(run) / 'data' / 'v1.0-trainval' / 'sample_annotation.json'
    key = (str(t.resolve()), t.stat().st_mtime_ns)
    if key not in _SEEN:
        from toolkit.seen import seen_boxes
        _SEEN[key] = seen_boxes(pathlib.Path(run) / 'data')
    return _SEEN[key]


def _boxes_by_instance(run):
    """{instance token: {sample timestamp (us): seen by a photo}} of every annotation box."""
    t = run / 'data' / 'v1.0-trainval'
    ts = {s['token']: s['timestamp'] for s in json.loads((t / 'sample.json').read_text())}
    seen, out = _seen(run), {}
    for a in json.loads((t / 'sample_annotation.json').read_text()):
        out.setdefault(a['instance_token'], {})[ts[a['sample_token']]] = a['token'] in seen
    return out


def _annotated_vehicles(run):
    """Annotated vehicle/bicycle instance tokens of the scene a photo shows: {token: (category, attributes)}."""
    t = run / 'data' / 'v1.0-trainval'
    cats = {c['token']: c['name'] for c in json.loads((t / 'category.json').read_text())}
    attrs = {a['token']: a['name'] for a in json.loads((t / 'attribute.json').read_text())}
    inst = {i['token']: cats[i['category_token']] for i in json.loads((t / 'instance.json').read_text())}
    out, seen = {}, _seen(run)
    for a in json.loads((t / 'sample_annotation.json').read_text()):
        c = inst.get(a['instance_token'], '')
        if c.startswith('vehicle.') and a['token'] in seen:
            row = out.setdefault(a['instance_token'], (c, set()))
            row[1].update(attrs.get(x, '') for x in a['attribute_tokens'])
    return out


STATIC_ANNOTATED = ('movable_object.trafficcone', 'movable_object.barrier')
PLACED_M = 1.0  # an annotated cone or barrier is placed when a street object stands this close


def _annotated_static(run):
    """Annotated cones and barriers of the scene a photo shows: {token: (category, local [x, y] (median over the boxes the
    photos show), height)}."""
    t = run / 'data' / 'v1.0-trainval'
    cats = {c['token']: c['name'] for c in json.loads((t / 'category.json').read_text())}
    inst = {i['token']: cats[i['category_token']] for i in json.loads((t / 'instance.json').read_text())}
    origin = json.loads((run / 'derived/geometry/world_v001.json').read_text())['origin_global']
    rows, seen = {}, _seen(run)
    for a in json.loads((t / 'sample_annotation.json').read_text()):
        if inst.get(a['instance_token']) in STATIC_ANNOTATED and a['token'] in seen:
            rows.setdefault(a['instance_token'], []).append((*a['translation'][:2], a['size'][2]))
    return {k: (inst[k], [float(np.median([r[0] for r in v])) - origin[0], float(np.median([r[1] for r in v])) - origin[1]],
                float(np.median([r[2] for r in v]))) for k, v in rows.items()}


def _instances(o):
    a = o.get('annotation_instance') if isinstance(o, dict) else None
    return set(a) if isinstance(a, list) else {a}


def annotated_unseen_named(run, street_rel, composites_rel=None):
    """The annotation instances that street objects or composites name (`annotation_instance`) although no photo shows
    any of their boxes: [(object id, token)]."""
    run = pathlib.Path(run)
    boxes = _boxes_by_instance(run)
    objs = [o for o in json.loads(_path(run, street_rel).read_text()).get('objects', []) if isinstance(o, dict)]
    if composites_rel:
        objs += [o for o in json.loads(_path(run, composites_rel).read_text()).get('objects', []) if isinstance(o, dict)]
    return [(o.get('id', '?'), tok) for o in objs for tok in _instances(o) if boxes.get(tok) and not any(boxes[tok].values())]


def annotated_static_missing(run, street_rel, composites_rel=None):
    """The annotated cones and barriers with no street object within PLACED_M, not named by an object's
    `annotation_instance` (a street object or a composite: one token or a list) and not listed under the street spec's
    `excluded` [{instance_token, reason}]: [(token, category, [x, y], height)]."""
    run = pathlib.Path(run)
    spec = json.loads(_path(run, street_rel).read_text())
    objs = [o for o in spec.get('objects', []) if isinstance(o, dict)]
    named = set().union(*(_instances(o) for o in objs)) if objs else set()
    named |= {e.get('instance_token') for e in spec.get('excluded', []) if isinstance(e, dict)}
    if composites_rel:
        for o in json.loads(_path(run, composites_rel).read_text()).get('objects', []):
            named |= _instances(o)
    pts = np.array([o['location'][:2] for o in objs if _vec(o.get('location'), 3)], float).reshape(-1, 2)
    out = []
    for tok, (cat, xy, height) in sorted(_annotated_static(run).items(), key=lambda kv: kv[1][1]):
        if tok in named or (len(pts) and np.hypot(*(pts - xy).T).min() <= PLACED_M):
            continue
        out.append((tok, cat, [round(xy[0], 2), round(xy[1], 2)], round(height, 2)))
    return out


_FRAMES = {}


def _check_fallback(run, v, w, rep):
    """SAM3D first: a procedural body needs `fallback` = {reason: low_visibility | bad_sam3d_mesh, ...} with evidence.
    low_visibility: `sam3d_frames` (an astra sam3d-frames file) in which this vehicle has no usable view and no matched
    asset. bad_sam3d_mesh: `rejected` = [{asset, problem}], each asset an existing asset or generated folder."""
    fb = v.get('fallback')
    if not isinstance(fb, dict) or fb.get('reason') not in ('low_visibility', 'bad_sam3d_mesh'):
        rep.err(w, "procedural body without fallback {reason: low_visibility | bad_sam3d_mesh, ...}: SAM3D first "
                   "(reuse an existing asset, or generate one with astra sam3d-generate)")
        return
    if fb['reason'] == 'low_visibility':
        rel = fb.get('sam3d_frames')
        if not rel or not _path(run, rel).is_file():
            rep.err(w, 'low_visibility needs sam3d_frames: the astra sam3d-frames file that shows it')
            return
        key = (str(_path(run, rel)), _path(run, rel).stat().st_mtime_ns)
        if key not in _FRAMES:
            _FRAMES[key] = json.loads(_path(run, rel).read_text()).get('vehicles', {})
        f = _FRAMES[key].get(v.get('object_name'))
        if f is None:
            rep.err(w, f'low_visibility: {v.get("object_name")} is not in {rel}')
        elif f.get('existing_assets'):
            rep.err(w, f'low_visibility, but {rel} matches existing asset(s) '
                       f'{[a["asset_dir"].rsplit("/", 1)[-1] for a in f["existing_assets"]][:3]}: reuse one, or reject them '
                       'with reason bad_sam3d_mesh')
        elif f.get('usable_views'):
            rep.err(w, f'low_visibility, but {rel} lists {f["usable_views"]} usable view(s): generate from one '
                       '(astra sam3d-generate), or reject the result with reason bad_sam3d_mesh')
    else:
        rej = fb.get('rejected')
        if not isinstance(rej, list) or not rej or not all(isinstance(r, dict) and r.get('asset') and r.get('problem')
                                                           for r in rej):
            rep.err(w, 'bad_sam3d_mesh needs rejected: [{asset, problem}] for every asset or generation you looked at')
            return
        for r in rej:
            if not _path(run, r['asset']).exists():
                rep.err(w, f'rejected asset not found: {r["asset"]}')


def check_vehicles(run, rel, rep):
    where = rel
    try:
        spec = json.loads(_path(run, rel).read_text())
    except (OSError, ValueError) as e:
        rep.err(where, f'not readable JSON ({e})')
        return
    world = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())
    frames = {f['sample_data_token']: (ch, f) for ch, c in cams['cameras'].items() for f in c['frames']}
    t0 = cams['t0_us']
    t1 = t0 + cams['duration_s'] * 1e6
    lo, hi = np.array(world['bounds'][0][:2]) - MARGIN_M, np.array(world['bounds'][1][:2]) + MARGIN_M

    if not str(spec.get('schema', '')).startswith('vehicle-specs'):
        rep.err(where, "schema must be 'vehicle-specs-v001'")
    if not _vec(spec.get('world_origin_global'), 3) or any(abs(a - b) > 1e-6 for a, b in
                                                            zip(spec.get('world_origin_global') or [], world['origin_global'])):
        rep.err(where, 'world_origin_global must equal world_v001.json origin_global')
    if not isinstance(spec.get('support_model'), str):
        rep.err(where, 'support_model (string) missing')
    if not isinstance(spec.get('limitations'), list):
        rep.warn(where, 'no limitations list: state what is assumed or uncertain')
    vehicles = spec.get('vehicles')
    if not isinstance(vehicles, list) or not vehicles:
        rep.err(where, 'vehicles must be a non-empty list')
        return
    names, tokens = set(), set()
    for i, v in enumerate(vehicles):
        w = f'{where} vehicles[{i}] {v.get("object_name", "?")}'
        name = v.get('object_name')
        if not isinstance(name, str) or not NAME.fullmatch(name):
            rep.err(w, 'object_name missing or not a plain name')
        elif name in names:
            rep.err(w, 'object_name repeated')
        names.add(name)
        tok = v.get('instance_token')
        if not isinstance(tok, str) or not TOKEN.fullmatch(tok):
            rep.err(w, 'instance_token must be a 32-hex nuScenes token or unannotated_<label>')
        elif tok in tokens:
            rep.err(w, 'instance_token repeated (one physical vehicle placed twice?)')
        tokens.add(tok)
        if not isinstance(v.get('category'), str) or not v['category'].startswith('vehicle.'):
            rep.err(w, 'category must be a nuScenes vehicle.* category')
        d = v.get('dimensions_lwh_m')
        if not _vec(d, 3):
            rep.err(w, 'dimensions_lwh_m must be [l, w, h] in metres')
        else:
            for (k, (a, b)), x in zip(DIMS.items(), d):
                if not a <= x <= b:
                    rep.err(w, f'dimension {k} = {x} m outside {a}-{b} m')
        if not isinstance(v.get('dimensions_evidence'), dict):
            rep.err(w, 'dimensions_evidence {type, source} missing')
        if not isinstance(v.get('static'), bool):
            rep.err(w, 'static must be true or false')
        poses = v.get('poses')
        if not isinstance(poses, list) or not poses:
            rep.err(w, 'poses must be a non-empty list')
        else:
            ts = []
            for j, p in enumerate(poses):
                if not (isinstance(p, dict) and isinstance(p.get('timestamp_us'), int) and _vec(p.get('location'), 3)
                        and _num(p.get('yaw'))):
                    rep.err(w, f'poses[{j}] needs timestamp_us (int), location [x, y, z], yaw')
                    break
                ts.append(p['timestamp_us'])
                if not (lo <= np.array(p['location'][:2])).all() or not (np.array(p['location'][:2]) <= hi).all():
                    rep.err(w, f'poses[{j}] location {p["location"][:2]} far outside the scene (local metres?)')
                    break
            else:
                if any(b <= a for a, b in zip(ts, ts[1:])):
                    rep.err(w, 'poses must be in strictly increasing time order')
                if ts and (ts[0] < t0 - TIME_MARGIN_S * 1e6 or ts[-1] > t1 + TIME_MARGIN_S * 1e6):
                    rep.err(w, 'pose times outside the scene timeline (nuScenes microseconds?)')
                if v.get('static') is False and len(ts) < 2:
                    rep.err(w, 'a dynamic vehicle needs at least 2 poses')
        src = v.get('asset_source', '')
        if not isinstance(src, str) or not re.match(r'(existing|generated):.+|procedural_fallback$', src):
            rep.err(w, 'asset_source must be existing:<dir>, generated:<dir> or procedural_fallback')
        if str(v.get('confidence', '')).lower() not in CONFIDENCE:
            rep.err(w, f'confidence must be one of {sorted(CONFIDENCE)}')
        if not isinstance(v.get('review_reason'), str) or not v['review_reason'].strip():
            rep.err(w, 'review_reason missing: say what you looked at')

        # body
        if v.get('metric_mesh_path'):
            mp = _path(run, v['metric_mesh_path'])
            if not mp.is_file():
                rep.err(w, f'metric_mesh_path not found: {v["metric_mesh_path"]}')
            else:
                with np.load(mp) as m:
                    if not {'vertices', 'faces', 'colors'} <= set(m.files):
                        rep.err(w, 'metric mesh lacks vertices/faces/colors')
            fc = (v.get('fit') or {}).get('front_choice', '')
            if fc.startswith('ambiguous') and v.get('front_sign') is None:
                rep.warn(w, 'front direction was ambiguous: look at the fit overlay, set front_sign, re-run vehicle-mesh')
        elif v.get('asset_glb'):
            rep.err(w, 'asset_glb given but no metric_mesh_path: run astra vehicle-mesh on this spec')
        else:
            _check_fallback(run, v, w, rep)
            if v.get('procedural_style') not in STYLES:
                rep.err(w, f'no mesh: procedural_style must be one of {sorted(STYLES)}')
            if not (isinstance(v.get('body_color'), list) and len(v['body_color']) in (3, 4)
                    and all(_num(c) and 0 <= c <= 1 for c in v['body_color'])):
                rep.err(w, 'no mesh: body_color [r, g, b, a] in 0-1 needed')
            if src != 'procedural_fallback':
                rep.err(w, 'no mesh but asset_source is not procedural_fallback')
        if v.get('asset_glb'):
            try:
                found = _path(run, v['asset_glb']).is_file()
            except OSError as e:  # e.g. a folder you may not read
                rep.err(w, f'asset_glb not readable: {v["asset_glb"]} ({type(e).__name__})')
            else:
                if not found:
                    rep.err(w, f'asset_glb not found: {v["asset_glb"]}')
        if v.get('front_sign') not in (None, 1, -1):
            rep.err(w, 'front_sign must be 1 or -1')
        if v.get('max_faces') is not None and not (isinstance(v['max_faces'], int) and 500 <= v['max_faces'] <= 200000):
            rep.err(w, 'max_faces must be an integer 500-200000')

        # observed view
        view = [k for k in ('camera', 'source_mask_path', 'source_sample_data_token', 'source_timestamp') if v.get(k)]
        if view and len(view) < 4:
            rep.err(w, f'observed view incomplete: has {view}; give camera, source_mask_path, source_sample_data_token, '
                       'source_timestamp, or none')
        elif view:
            ch, fr = frames.get(v['source_sample_data_token'], (None, None))
            if ch != v['camera'] or fr['timestamp_us'] != v['source_timestamp']:
                rep.err(w, 'source_sample_data_token is not a frame of that camera at source_timestamp')
            if not _path(run, v['source_mask_path']).is_file():
                rep.err(w, f'source_mask_path not found: {v["source_mask_path"]}')

        # corrections
        if 'support_offset_m' in v:
            if v.get('static') is not True:
                rep.err(w, 'support_offset_m is for static vehicles')
            if not _num(v['support_offset_m']) or abs(v['support_offset_m']) > MAX_SUPPORT_OFFSET_M:
                rep.err(w, f'support_offset_m must be a number within ±{MAX_SUPPORT_OFFSET_M} m')
            if not v.get('support_evidence') or not isinstance(v['support_evidence'], (str, dict)):
                rep.err(w, 'support_offset_m needs support_evidence (text or {type, source})')
        if 'static_orientation_euler' in v and (v.get('static') is not True or not _vec(v['static_orientation_euler'], 3)):
            rep.err(w, 'static_orientation_euler must be [rx, ry, rz] on a static vehicle')
        if 'dynamic_support_poses' in v:
            dp = v['dynamic_support_poses']
            if v.get('static') is not False or not isinstance(dp, list) or not dp or not all(
                    isinstance(p, dict) and isinstance(p.get('timestamp_us'), int) and _vec(p.get('location'), 3)
                    and _vec(p.get('rotation_euler'), 3) for p in dp):
                rep.err(w, 'dynamic_support_poses: dynamic vehicles only, {timestamp_us, location, rotation_euler} each')
            if not v.get('dynamic_support_evidence') or not isinstance(v['dynamic_support_evidence'], (str, dict)):
                rep.err(w, 'dynamic_support_poses needs dynamic_support_evidence (text or {type, source})')

    # only from what the photos show: an annotated vehicle no photo shows is not placed from its
    # annotations, and a pose taken at a keyframe where no photo shows its box is refused
    try:
        boxes = _boxes_by_instance(run)
    except (OSError, ValueError, KeyError):
        boxes = {}
    for i, v in enumerate(vehicles):
        b = boxes.get(v.get('instance_token'))
        if not b:
            continue
        w = f'{where} vehicles[{i}] {v.get("object_name", "?")}'
        if not any(b.values()):
            rep.err(w, 'no photo shows this annotated vehicle (its boxes are in none of the photos): it is not placed from '
                       'the annotations; leave it out')
            continue
        unseen = sorted({p['timestamp_us'] for p in v.get('poses', []) if isinstance(p, dict) and b.get(p.get('timestamp_us')) is False})
        if unseen:
            rep.err(w, f'{len(unseen)} pose(s) at keyframes where no photo shows its box (e.g. {unseen[:2]}): place it only '
                       'where the photos show it; outside, the motion policies')

    # completeness against the annotations
    try:
        annotated = _annotated_vehicles(run)
    except (OSError, ValueError, KeyError):
        annotated = {}
    excluded = {e.get('instance_token') for e in spec.get('excluded', []) if isinstance(e, dict)}
    missing = sorted(t for t in annotated if t not in tokens and t not in excluded)
    if missing:
        rep.warn(where, f'{len(missing)} annotated vehicle instance(s) neither placed nor excluded, e.g. {missing[:3]}')
    riders = sorted(t for t, (c, a) in annotated.items() if 'cycle.with_rider' in a and t in tokens)
    if riders:
        rep.warn(where, f'{len(riders)} placed instance(s) carry cycle.with_rider annotations (cyclists are excluded): {riders[:3]}')


STREET_KINDS = {'lamp': ('lamp_profile',), 'stone_light': ('stone_profile',), 'tree': ('radius', 'foliage'),
                'bike_dock': ('dimensions',), 'signal': (), 'parking_sign': (), 'hydrant': (), 'mailbox': (), 'cone': (),
                'bin': (), 'kiosk': (), 'alarm': ()}
PROFILE_FIELDS = {'lamp_profile': ('foot_radius_m', 'shaft_radius_m', 'lantern_radius_m', 'head_length_m'),
                  'stone_profile': ('height_m', 'base_width_m', 'lantern_width_m', 'glass_bottom_fraction', 'glass_top_fraction'),
                  'foliage': ('mode', 'branch_count', 'leaf_count', 'leaf_length_m', 'leaf_width_m', 'crown_bottom_fraction',
                              'crown_center_fraction')}


CROWN_SHAPES = ('round', 'conical', 'columnar', 'spreading')


# hedges, shrubs and grass (feature vegetation_kinds)
VEGETATION_KINDS = {'hedge': (), 'shrub': ('radius',), 'grass': ('outline_xy',)}
VEGETATION_NAME = re.compile(r'hedge|shrub|bush|planting|plant|grass|lawn|verge|foliage|greenery', re.I)
LEAFY_PARTS = ('foliage', 'grass')
FOLIAGE_HULLS = ('ellipsoid', 'box', 'extrude', 'profile')


def _polygon(pts, n=3):
    """A list of n or more [x, y] points with some area (m2), or None."""
    if not (isinstance(pts, list) and len(pts) >= n and all(_vec(q[:2] if isinstance(q, list) else q, 2) for q in pts)):
        return None
    a = abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))) / 2
    return a


def _check_tones(o, w, rep, key='color'):
    if o.get(key) is not None and not (_vec(o[key], 3) and all(0 <= v <= 1 for v in o[key])):
        rep.err(w, f'{key} must be [r, g, b] in 0-1 (linear)')
    sh = o.get('shades')
    if sh is not None and not (isinstance(sh, dict) and all(k in ('light', 'dark') and _vec(v, 3) and all(0 <= x <= 1 for x in v)
                                                           for k, v in sh.items())):
        rep.err(w, 'shades must be {"light": [r, g, b], "dark": [r, g, b]} in 0-1')
    lf = o.get('leaf_m')
    if lf is not None and not (_vec(lf, 2) and 0.02 <= lf[0] <= 0.5 and 0.01 <= lf[1] <= 0.4):
        rep.err(w, 'leaf_m must be [length 0.02-0.5, width 0.01-0.4] m')


def _check_vegetation(o, w, rep):
    """A hedge, shrub or grass object (docs/spec_formats.md, street objects)."""
    kind = o['kind']
    _check_tones(o, w, rep)
    if kind == 'hedge':
        if o.get('outline_xy') is not None:
            a = _polygon(o['outline_xy'])
            if a is None or a < 0.05:
                rep.err(w, 'hedge outline_xy: 3 or more [x, y] points around an area (m2 > 0.05)')
        elif o.get('line_xy') is not None:
            line = o['line_xy']
            if not (isinstance(line, list) and len(line) >= 2 and all(_vec(q[:2] if isinstance(q, list) else q, 2) for q in line)):
                rep.err(w, 'hedge line_xy: 2 or more [x, y] points along its middle')
            if not (_num(o.get('depth_m')) and 0.15 <= o['depth_m'] <= 6):
                rep.err(w, 'hedge depth_m (its width across the line) of 0.15-6 m')
            hs = o.get('heights')
            if hs is not None and not (isinstance(hs, list) and isinstance(line, list) and len(hs) == len(line)
                                       and all(_num(h) and 0.1 <= h <= 8 for h in hs)):
                rep.err(w, 'hedge heights: one per line_xy point, 0.1-8 m')
            bs = o.get('bottoms')
            tops = hs if isinstance(hs, list) else [o.get('height')] * (len(line) if isinstance(line, list) else 0)
            if bs is not None and not (isinstance(bs, list) and isinstance(line, list) and len(bs) == len(line)
                                       and all(_num(b) and _num(t) and 0 <= b <= t - 0.2 for b, t in zip(bs, tops))):
                rep.err(w, 'hedge bottoms: one per line_xy point, 0 m up to 0.2 m under its height there')
        else:
            rep.err(w, 'hedge needs outline_xy, or line_xy with depth_m')
        if o.get('top', 'clipped') not in ('clipped', 'loose'):
            rep.err(w, "hedge top: 'clipped' (flat) or 'loose'")
    elif kind == 'shrub':
        if not (_num(o.get('radius')) and 0.1 <= o['radius'] <= 6):
            rep.err(w, 'shrub radius of 0.1-6 m')
        pr = o.get('crown_profile')
        if pr is not None and not (isinstance(pr, list) and len(pr) >= 2 and all(_vec(q, 2) and q[1] >= 0 for q in pr)
                                   and all(a[0] < b[0] for a, b in zip(pr, pr[1:])) and pr[0][0] >= 0):
            rep.err(w, 'shrub crown_profile: [[height above the ground, radius], ...] from the bottom up')
    else:
        a = _polygon(o.get('outline_xy'))
        if a is None or not 0.2 <= a <= 5000:
            rep.err(w, 'grass outline_xy: 3 or more [x, y] points around 0.2-5000 m2')
        if o.get('density') is not None and not (_num(o['density']) and 2 <= o['density'] <= 200):
            rep.err(w, 'grass density: 2-200 tufts per m2')


def _check_crown(o, w, rep):
    """A tree's optional crown_xy, crown_profile and crown_shape (astra trees)."""
    if o.get('crown_xy') is not None and not _vec(o['crown_xy'], 2):
        rep.err(w, 'crown_xy must be [x, y] (the crown\'s centre)')
    elif o.get('crown_xy') is not None and math.hypot(o['crown_xy'][0] - o['location'][0], o['crown_xy'][1] - o['location'][1]) > max(o.get('radius', 3), 1.0) * 1.5:
        rep.warn(w, f'crown_xy lies {math.hypot(o["crown_xy"][0] - o["location"][0], o["crown_xy"][1] - o["location"][1]):.1f} m from '
                    'the trunk (more than 1.5 crown radii): the build leans the trunk only part of the way')
    prof = o.get('crown_profile')
    if prof is not None:
        if not (isinstance(prof, list) and len(prof) >= 2 and all(_vec(p, 2) for p in prof)):
            rep.err(w, 'crown_profile must be [[height above the ground, radius], ...] (two or more)')
        elif any(b[0] < a[0] for a, b in zip(prof, prof[1:])) or any(p[1] < 0 or p[1] > 15 for p in prof):
            rep.err(w, 'crown_profile: heights ascending, radii 0-15 m')
        elif _num(o.get('height')) and abs(prof[-1][0] - o['height']) > 0.5:
            rep.warn(w, f'crown_profile ends at {prof[-1][0]:g} m but height is {o["height"]:g} m (the build follows the profile)')
    if o.get('crown_shape') is not None and o['crown_shape'] not in CROWN_SHAPES:
        rep.err(w, f'crown_shape must be one of {CROWN_SHAPES}')
    if (o.get('foliage') or {}).get('mode') not in (None, 'broadleaf', 'drooping', 'conifer'):
        rep.err(w, 'foliage.mode must be broadleaf, drooping or conifer')


def _conf_ok(c):
    return (_num(c) and 0 <= c <= 1) or str(c).lower() in CONFIDENCE


def _warn_staircase(spec, w0, rep):
    """A road cut into many slabs whose edges step is drawn as a staircase (feature sidewalk_edge_report)."""
    from toolkit import sidewalk_strips
    r = sidewalk_strips.edge_report(spec)
    if r.get('road_edge_steps', 0) >= 10:
        rep.warn(w0, f'road.slabs: {r["road_slabs"]} slabs whose edges step more than {sidewalk_strips.SLAB_STEP_M} m '
                     f'{r["road_edge_steps"]} times (a staircase in the renders where the ground beside it differs): the curbs as '
                     'sidewalk_strips and the ground from ground_labels (astra curbs) hide it')


def _check_strips(run, spec, w0, rep):
    """road.sidewalk_strips (feature sidewalk_strips) and ground_labels (feature ground_labels)."""
    from toolkit import sidewalk_strips
    road = spec['road']
    strips = road.get('sidewalk_strips')
    if strips is not None:
        if not feature_enabled('sidewalk_strips', run):
            rep.err(w0, 'road.sidewalk_strips is not part of this trial\'s toolkit version (sidewalk_strips is off)')
            return
        if not (isinstance(strips, list) and strips):
            rep.err(w0, 'road.sidewalk_strips must be a non-empty list of {id, curb_xy, side, width_m, evidence}')
            return
        ids = [x.get('id') for x in strips if isinstance(x, dict)]
        if len(ids) != len(strips) or None in ids or len(set(ids)) != len(ids):
            rep.err(w0, 'road.sidewalk_strips: every strip needs a unique id')
        for x in strips:
            if not isinstance(x, dict):
                continue
            name = f'road.sidewalk_strips[{x.get("id")}]'
            pts = x.get('curb_xy')
            if not (isinstance(pts, list) and len(pts) >= 2 and all(_vec(q[:2] if isinstance(q, list) else q, 2) for q in pts)):
                rep.err(w0, f'{name}.curb_xy: two or more [x, y] points (the curb\'s road-side edge)')
            if x.get('side') not in ('left', 'right'):
                rep.err(w0, f'{name}.side: left or right (where the sidewalk lies, walking along curb_xy)')
            ws = x.get('widths_m') if x.get('widths_m') is not None else [x.get('width_m')]
            if not (isinstance(ws, list) and ws and all(_num(v) and 0.3 <= v <= 15 for v in ws)):
                rep.err(w0, f'{name}: width_m (or widths_m per point) of 0.3-15 m')
            if x.get('curb_height_m') is not None and not (_num(x['curb_height_m']) and 0 <= x['curb_height_m'] <= 0.4):
                rep.err(w0, f'{name}.curb_height_m: 0-0.4 m')
            if x.get('corner_radius_m') is not None and not (_num(x['corner_radius_m']) and x['corner_radius_m'] >= 0):
                rep.err(w0, f'{name}.corner_radius_m: >= 0 m')
            if x.get('surface') not in (None, *sidewalk_strips.SURFACES):
                rep.err(w0, f'{name}.surface: one of {sidewalk_strips.SURFACES} (default concrete)')
            if not x.get('evidence'):
                rep.err(w0, f'{name}.evidence missing')
        if any(e.startswith(f'{w0}: road.sidewalk_strips') for e in rep.errors):
            return
        try:
            built = sidewalk_strips.from_spec(spec)
        except (sidewalk_strips.StripError, KeyError, TypeError, ValueError) as e:
            rep.err(w0, f'road.sidewalk_strips: {e}')
            return
        ego = np.asarray(spec['world'].get('ego_path_local') or [], float)
        if len(ego):
            on = sidewalk_strips.Index(built).query(ego[:, :2])
            for k in sorted(set(on[on >= 0].tolist())):
                n = int((on == k).sum())
                rep.err(w0, f'road.sidewalk_strips[{built[k]["id"]}] covers {n} ego position(s): the sidewalk lies on the '
                            'road (wrong `side`, or the curb line on the wrong edge)')
        shrunk = [f'{w["id"]} ({w["shrunk_points"]})' for w in built if w['shrunk_points']]
        if shrunk:
            rep.warn(w0, 'road.sidewalk_strips narrower than given inside bends tighter than their width: ' + ', '.join(shrunk))
    labels = spec.get('ground_labels')
    if labels is not None:
        if not feature_enabled('ground_labels', run):
            rep.err(w0, 'ground_labels is not part of this trial\'s toolkit version (ground_labels is off)')
        elif not (isinstance(labels, str) and labels.endswith('.npz') and (run / labels).is_file()):
            rep.err(w0, f'ground_labels {labels!r}: the label grid astra curbs wrote (derived/static/curbs_vNNN.npz)')


def check_street(run, rel, rep):
    w0 = rel
    vegetation = feature_enabled('vegetation_kinds', run)  # hedge, shrub, grass
    try:
        spec = json.loads(_path(run, rel).read_text())
    except (OSError, ValueError) as e:
        rep.err(w0, f'not readable JSON ({e})')
        return
    world = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    sw = spec.get('world', {})
    for k in ('street_axis_xy', 'street_lateral_xy', 'ground_plane_z_from_local_xy'):
        if not _vec(sw.get(k), len(world[k])) or any(abs(a - b) > 1e-9 for a, b in zip(sw[k], world[k])):
            rep.err(w0, f'world.{k} must equal world_v001.json (copy the whole file into world)')
    if world.get('ground_surface') and sw.get('ground_surface') != world['ground_surface']:
        rep.err(w0, 'world.ground_surface must equal world_v001.json (copy the whole file into world)')
    road = spec.get('road')
    if not isinstance(road, dict):
        rep.err(w0, 'road block missing')
        return
    for side in ('left', 'right'):
        f = (road.get('curb_fits') or {}).get(side)
        if not (isinstance(f, dict) and all(_num(f.get(k)) for k in ('intercept', 'slope', 'sidewalk_width_m'))):
            rep.err(w0, f'road.curb_fits.{side} needs intercept, slope, sidewalk_width_m (t = intercept + slope * s)')
        elif not 0.5 <= f['sidewalk_width_m'] <= 15:
            rep.err(w0, f'road.curb_fits.{side}.sidewalk_width_m {f["sidewalk_width_m"]} outside 0.5-15 m')
        elif not f.get('evidence'):
            rep.err(w0, f'road.curb_fits.{side}.evidence missing')
    for k, n in (('extent_s', 2), ('sidewalk_s_range', 2)):
        if not _vec(road.get(k), n):
            rep.err(w0, f'road.{k} must be [s0, s1]')
    gaps = road.get('sidewalk_gaps')
    if not (isinstance(gaps, dict) and all(isinstance(gaps.get(sd, []), list) and all(_vec(g, 2) for g in gaps.get(sd, []))
                                            for sd in ('left', 'right'))):
        rep.err(w0, 'road.sidewalk_gaps must be {left: [[s0, s1], ...], right: [...]} (empty lists if none)')
    pd = road.get('parking_dashes')
    if not (isinstance(pd, dict) and _vec(pd.get('s_range'), 2) and _num(pd.get('step_m')) and pd['step_m'] > 0
            and _num(pd.get('offset_m'))):
        rep.err(w0, 'road.parking_dashes must be {s_range: [s0, s1], step_m, offset_m}')
    slabs = road.get('slabs')
    if not (isinstance(slabs, list) and slabs and all(isinstance(x, dict) and _num(x.get('s_start')) and _num(x.get('s_end'))
                                                     and (x.get('corridor_from_curbs') or (_num(x.get('t_min')) and _num(x.get('t_max'))))
                                                     for x in slabs)):
        rep.err(w0, 'road.slabs: [{s_start, s_end, corridor_from_curbs: true} or with t_min, t_max]')
    if not _num((road.get('slab') or {}).get('thickness_m')):
        rep.err(w0, 'road.slab.thickness_m missing')
    if road.get('sidewalk_strips') is not None or spec.get('ground_labels') is not None:
        _check_strips(run, spec, w0, rep)
    elif feature_enabled('sidewalk_edge_report', run) and isinstance(slabs, list):
        _warn_staircase(spec, w0, rep)
    if not (isinstance(road.get('centerline_points'), list) and len(road['centerline_points']) >= 2
            and all(isinstance(q, list) and len(q) >= 2 and all(_num(c) for c in q) for q in road['centerline_points'])):
        rep.err(w0, 'road.centerline_points: >= 2 points [x, y]')
    if not isinstance((road.get('crosswalk') or {}).get('street_st'), list):
        rep.err(w0, 'road.crosswalk.street_st missing (empty list if none)')
    paint = road.get('paint') or {}
    for k in ('white_border_m', 'white_dash_width_m', 'width_double_yellow_m'):
        if not _num(paint.get(k)):
            rep.err(w0, f'road.paint.{k} missing')
    if not isinstance(paint.get('centerline_exclusion_intervals', []), list):
        rep.err(w0, 'road.paint.centerline_exclusion_intervals must be a list')
    for i, c in enumerate(road.get('reviewed_crosswalks', [])):
        if not (isinstance(c, dict) and isinstance(c.get('world_corners'), list) and len(c['world_corners']) == 4
                and all(isinstance(q, list) and len(q) in (2, 3) and all(_num(x) for x in q) for q in c['world_corners'])):
            rep.err(f'{w0} road.reviewed_crosswalks[{i}]', 'world_corners: 4 corners [x, y] (or [x, y, z])')
    for i, ln in enumerate(road.get('lane_lines', [])):
        pts = ln.get('points_st') if isinstance(ln, dict) else None
        if not (isinstance(pts, list) and len(pts) >= 2 and all(_vec(q, 2) for q in pts)
                and ln.get('color', 'white') in ('white', 'yellow') and ln.get('style', 'solid') in ('solid', 'dashed', 'double')
                and all(_num(ln[k]) and ln[k] > 0 for k in ('width_m', 'dash_m', 'gap_m') if k in ln) and ln.get('evidence')):
            rep.err(f'{w0} road.lane_lines[{i}]', '{points_st: [[s, t], ...] (2 or more), color white | yellow, style solid | '
                                                 'dashed | double, optional width_m, dash_m, gap_m, evidence}')
    for i, sy in enumerate(road.get('road_symbols', [])):
        if not (isinstance(sy, dict) and sy.get('kind') == 'bicycle' and _num(sy.get('s')) and _num(sy.get('t'))
                and sy.get('direction', 1) in (1, -1) and (_num(sy.get('length_m', 1.8)) and sy.get('length_m', 1.8) > 0)
                and sy.get('evidence')):
            rep.err(f'{w0} road.road_symbols[{i}]', '{kind: bicycle, s, t, direction: 1 or -1 (facing +s or -s), optional '
                                                    'length_m, arrow, evidence}')
    for k in ('road_color', 'concrete_color', 'metal_color', 'leaf_color'):
        c = (spec.get('style') or {}).get(k)
        if not (isinstance(c, list) and len(c) in (3, 4) and all(_num(x) and 0 <= x <= 1 for x in c)):
            rep.err(w0, f'style.{k} must be [r, g, b, a] in 0-1')
    b = spec.get('bridge')  # optional: only a street that crosses water has one
    if b is not None and not (isinstance(b, dict) and _vec(b.get('span_s'), 2)):
        rep.err(w0, 'bridge must be {span_s: [s0, s1], parapet_t: [right t, left t], confidence} (leave it out if there is none)')
    elif b is not None and feature_enabled(BRIDGE_TOOL, run) and b.get('parapets', True) is not False:
        rep.err(w0, 'bridge.parapets must be false: the bridge\'s railings and barriers come from astra bridge (name its file '
                    'in the recipe as "bridge"), not from fixed parapets')
    elif b is not None and b.get('parapets', True) and 'parapet_t' not in b and scene_id(run) != 'scene_0103':
        rep.err(w0, 'bridge.parapet_t [right t, left t] missing: the t of the bridge parapets')
    gr = spec.get('ground')
    if not (isinstance(gr, dict) and _vec(gr.get('domain_s'), 2) and _vec(gr.get('domain_t'), 2)):
        rep.err(w0, 'ground block {domain_s, domain_t, ...} missing (parameters for astra ground-mesh)')
    mg = spec.get('mainland_ground')
    if not mg or not _path(run, mg).is_file():
        rep.err(w0, 'mainland_ground: run astra ground-mesh and name its output here')
    else:
        try:
            if json.loads(_path(run, mg).read_text()).get('producer') != 'toolkit.ground_mesh':
                rep.err(w0, f'{mg} was not written by astra ground-mesh')
        except ValueError:
            rep.err(w0, f'{mg} is not readable JSON')
    lo, hi = np.array(world['bounds'][0][:2]) - MARGIN_M, np.array(world['bounds'][1][:2]) + MARGIN_M
    ids = set()
    objs = spec.get('objects')
    if not isinstance(objs, list):
        rep.err(w0, 'objects must be a list')
        objs = []
    sizes = None
    if feature_enabled('cone_types', run) and (run / 'derived/geometry/annotations_v001.json').is_file():
        from toolkit import cone_types
        sizes = cone_types.annotated_sizes(run)
    for i, o in enumerate(objs):
        w = f'{w0} objects[{i}] {o.get("id", "?") if isinstance(o, dict) else "?"}'
        if not isinstance(o, dict):
            rep.err(w, 'not an object')
            continue
        if not isinstance(o.get('id'), str) or not NAME.fullmatch(o['id']):
            rep.err(w, 'id missing or not a plain name')
        elif o['id'] in ids:
            rep.err(w, 'id repeated')
        ids.add(o.get('id'))
        kind = o.get('kind')
        kinds = dict(STREET_KINDS, **(VEGETATION_KINDS if vegetation else {}))
        if kind not in kinds:
            rep.err(w, f'kind must be one of {sorted(kinds)}')
            continue
        if not _vec(o.get('location'), 3):
            rep.err(w, 'location [x, y, z] missing')
        elif not ((lo <= np.array(o['location'][:2])).all() and (np.array(o['location'][:2]) <= hi).all()):
            rep.err(w, f'location {o["location"][:2]} far outside the scene (local metres?)')
        if kind == 'grass':  # the blades' height
            if not _num(o.get('height')) or not 0.02 <= o['height'] <= 1.5:
                rep.err(w, 'grass height (the blades\', m) missing or outside 0.02-1.5 m')
        elif not _num(o.get('height')) or not 0.2 <= o['height'] <= 40:
            rep.err(w, 'height (m) missing or outside 0.2-40 m')
        if not o.get('evidence'):
            rep.err(w, 'evidence missing')
        if not _conf_ok(o.get('confidence')):
            rep.err(w, 'confidence must be 0-1 or one of the labels')
        if 'support_offset_m' in o:  # astra support-fit's correction from an audit
            if not _num(o['support_offset_m']) or abs(o['support_offset_m']) > MAX_SUPPORT_OFFSET_M:
                rep.err(w, f'support_offset_m must be a number within ±{MAX_SUPPORT_OFFSET_M} m')
            if not o.get('support_evidence') or not isinstance(o['support_evidence'], (str, dict)):
                rep.err(w, 'support_offset_m needs support_evidence (text or {type, source})')
        for f in kinds[kind]:
            if f not in o:
                rep.err(w, f'{kind} needs {f}')
            elif f in PROFILE_FIELDS:
                miss = [k for k in PROFILE_FIELDS[f] if k not in o[f]]
                if miss:
                    rep.err(w, f'{f} lacks {miss}')
        if kind == 'bike_dock' and not _vec(o.get('dimensions'), 3):
            rep.err(w, 'bike_dock dimensions must be [l, w, h]')
        if kind == 'tree' and not (_num(o.get('radius')) and 0.2 <= o['radius'] <= 15):
            rep.err(w, 'tree radius (crown, m) missing or outside 0.2-15 m')
        if kind == 'tree':  # the crown as astra trees measured it (feature measured_crowns)
            _check_crown(o, w, rep)
        if kind == 'cone' and 'type' in o:  # cone, post or drum (feature cone_types)
            from toolkit import cone_types
            if not feature_enabled(cone_types.FEATURE, run):
                rep.err(w, 'type is not part of this trial\'s toolkit version (cone_types is off)')
            elif o['type'] not in cone_types.TYPES:
                rep.err(w, f'type must be one of {cone_types.TYPES}')
            elif isinstance(o.get('annotation_instance'), str):
                size = sizes.get(o['annotation_instance']) if sizes is not None else None
                if size and cone_types.box_type(size) != o['type']:
                    rep.warn(w, f'type {o["type"]} but its annotated box ({"x".join(f"{x:.2f}" for x in size)} m) gives '
                                f'{cone_types.box_type(size)}: keep it only if the photos show a {o["type"]}')
        if kind in VEGETATION_KINDS:
            _check_vegetation(o, w, rep)
    for i, pch in enumerate(spec.get('ground_patches', [])):
        if not (isinstance(pch, dict) and _vec(pch.get('center_xy'), 2) and _num(pch.get('radius_m'))
                and _num(pch.get('offset_from_nominal_sidewalk_m'))):
            rep.err(f'{w0} ground_patches[{i}]', 'needs center_xy, radius_m, offset_from_nominal_sidewalk_m')
    for i, c in enumerate(spec.get('access_crossings', [])):
        if not (isinstance(c, dict) and c.get('side') in ('left', 'right') and all(_vec(c.get(k), 2) for k in ('flat_s', 'ramp_s'))
                and _num(c.get('lowering_m')) and c.get('evidence')):
            rep.err(f'{w0} access_crossings[{i}]', 'needs side, flat_s, ramp_s, lowering_m, evidence')
    if not objs:
        rep.warn(w0, 'no street objects')


def _coverage(run, street_rel, rear_rel, rep):
    """Every street object stands on a modelled surface, and every annotated vehicle position and the ego path lie on
    the modelled street: road, sidewalk or plaza (the street spec), the ground mesh domain and extensions, the bridge,
    or the rear road's slab (s < 0). Uncovered positions get no support in the build (vehicles float or fall through)."""
    from toolkit.ground_mesh import Support
    spec = json.loads(_path(run, street_rel).read_text())
    rear = json.loads(_path(run, rear_rel).read_text()) if rear_rel else {}
    sup = Support(spec, run)
    g = spec.get('ground') or {}
    blocks = [(g.get('domain_s'), g.get('domain_t'))] + [(e.get('s'), e.get('t')) for e in g.get('extensions', [])]
    samples = sorted((x['s_m'], x['slab_t_min_m'], x['slab_t_max_m']) for x in rear.get('samples', []) if 's_m' in x)

    def covered(x, y, margin=0.0):
        if sup.at(x, y)['z'] is not None:
            return True
        st_, tt = sup.st(x, y)
        if any(b[0] and b[1] and b[0][0] - margin <= st_ <= b[0][1] + margin and b[1][0] - margin <= tt <= b[1][1] + margin
               for b in blocks):
            return True
        if samples and st_ < 0 and samples[0][0] - 5 <= st_:
            lo = float(np.interp(st_, [q[0] for q in samples], [q[1] for q in samples]))
            hi = float(np.interp(st_, [q[0] for q in samples], [q[2] for q in samples]))
            if lo - margin <= tt <= hi + margin:
                return True
        return False
    # objects stand on a point: exactly on a surface; a vehicle centre may lie up to half a car (2 m) past an edge
    bad = [o['id'] for o in spec.get('objects', []) if isinstance(o, dict) and _vec(o.get('location'), 3)
           and not covered(*o['location'][:2])]
    if bad:
        rep.err(street_rel, f'{len(bad)} street object(s) stand on no modelled surface (road, sidewalk, plaza, ground domain, '
                            f'rear road): {bad[:6]}')
    world = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    origin = np.array(world['origin_global'][:2])
    t = run / 'data' / 'v1.0-trainval'
    cats = {c['token']: c['name'] for c in json.loads((t / 'category.json').read_text())}
    inst = {i['token']: cats[i['category_token']] for i in json.loads((t / 'instance.json').read_text())}
    pts = [np.array(a['translation'][:2]) - origin for a in json.loads((t / 'sample_annotation.json').read_text())
           if inst.get(a['instance_token'], '').startswith('vehicle.')]
    out = [p for p in pts if not covered(*p, margin=2.0)]
    ego = [p[:2] for p in world.get('ego_path_local', []) if not covered(*p[:2], margin=2.0)]
    if out or ego:
        sts = np.array([sup.st(*p) for p in out + ego])
        rep.err(street_rel, f'{len(out)} of {len(pts)} annotated vehicle positions and {len(ego)} ego positions lie outside the '
                            f'modelled street (s {sts[:, 0].min():.0f}..{sts[:, 0].max():.0f} m, t {sts[:, 1].min():.0f}..'
                            f'{sts[:, 1].max():.0f} m): extend the road, sidewalks or ground domain (vehicles there get no support)')


def check_rear_road(run, rel, rep):
    try:
        r = json.loads(_path(run, rel).read_text())
    except (OSError, ValueError) as e:
        rep.err(rel, f'not readable JSON ({e})')
        return
    need = {'fit': ('line_t_intercept_m', 'line_t_slope'), 'implementation': ('current_bridge_centerline_t_m', 'rear_extent_s_min_m'),
            'truss': ('id', 'station_s_m', 'left_t_m', 'right_t_m', 'top_z_m', 'top_band_height_m', 'assumed_longitudinal_depth_m',
                      'post_width_m', 'cross_beam_width_m', 'diagonal_width_m', 'lattice_bays', 'steel_color', 'evidence'),
            'final_collision_audit': ('scope', 'tested_buildings', 'overlapping_buildings', 'road_s_extent', 'inventory')}
    for block, keys in need.items():
        b = r.get(block)
        if not isinstance(b, dict):
            rep.err(rel, f'{block} block missing')
            continue
        miss = [k for k in keys if k not in b]
        if miss:
            rep.err(rel, f'{block} lacks {miss}')
    sm = r.get('samples')
    if not (isinstance(sm, list) and sm and all(isinstance(x, dict) and _num(x.get('slab_t_min_m')) and _num(x.get('slab_t_max_m'))
                                               for x in sm)):
        rep.err(rel, 'samples: [{s_m, slab_t_min_m, slab_t_max_m, ...}, ...]')
    if _num((r.get('implementation') or {}).get('rear_extent_s_min_m')) and r['implementation']['rear_extent_s_min_m'] >= 0:
        rep.err(rel, 'implementation.rear_extent_s_min_m must be negative (behind s = 0)')


BUILDING_STYLES = {'historic': (), 'ornate': (), 'plain': (), 'museum': (), 'arch_entry': ('entry_arch',), 'gabled': ('roof_pitch_height_m',),
                   'glass_dark': (), 'glass_silver': ('side_sign',), 'glass_silver_tower': ('crown_height_m',),
                   'glass_silver_tower_base': (), 'parking_banded': (), 'terminal_white': ('roof_towers', 'terminal_band_height_m'),
                   'tower_banded': ('banded_details',), 'tower_grid': ()}
LATHED_REFUSED = ("kind 'lathed_landmark' (a generator written for one scene's bottle) is not part of this toolkit version: "
                  "build the object as a composite (docs/spec_formats.md, 'Composite objects')")
ARCH_NUMBERS = ('x_fraction', 'outer_radius', 'inner_radius', 'spring_z', 'door_height_m', 'door_radius_m', 'depth',
                'glass_recess_m')
BASE_OFF_M = 0.3  # a building's base this far from the measured ground at its front corner is warned
LANDMARK_FIELDS = ('center_xy', 'base_z', 'height_m', 'body_radius_m', 'profile_normalized', 'body_color', 'sign_text',
                   'sign_color', 'sign_normal_xy', 'awning_count')


def _has_key(o, key):
    if isinstance(o, dict):
        return key in o or any(_has_key(v, key) for v in o.values())
    if isinstance(o, list):
        return any(_has_key(v, key) for v in o)
    return False


def _arch_problems(e):
    """What the arch generator (buildings_apply_v004.layered_arch, used for every entry_arch) would fail on."""
    if not isinstance(e, dict):
        return ['must be an object']
    out = [f'{k} must be a number' for k in ARCH_NUMBERS if not _num(e.get(k))]
    if not out and not 0 < e['x_fraction'] < 1:
        out.append('x_fraction must be between 0 and 1')
    if not out and not 0 < e['inner_radius'] < e['outer_radius']:
        out.append('needs 0 < inner_radius < outer_radius')
    rings = e.get('ring_bands')
    if not (isinstance(rings, list) and rings):
        out.append(f'ring_bands must be a non-empty list of rings {{inner, outer, front_y, material}}, not {rings!r}')
        return out
    for j, r in enumerate(rings):
        if not (isinstance(r, dict) and all(_num(r.get(k)) for k in ('inner', 'outer', 'front_y')) and isinstance(r.get('material'), str)):
            out.append(f'ring_bands[{j}] must be {{inner, outer, front_y: numbers (m), material: "stone" or another name}}')
        elif not 0 < r['inner'] < r['outer']:
            out.append(f'ring_bands[{j}] needs 0 < inner < outer')
    return out


def _footprint(b):
    """The building's footprint corners (world xy): its footprint_xy polygon when it has one, else its box."""
    if isinstance(b.get('footprint_xy'), list) and len(b['footprint_xy']) >= 4:
        return np.array(b['footprint_xy'], np.float32)
    st, t, n = np.array(b['front_start_xy'], float), np.array(b['front_tangent_xy'], float), np.array(b['inward_xy'], float)
    return np.array([st, st + t * b['width_m'], st + t * b['width_m'] + n * b['depth_m'], st + n * b['depth_m']], np.float32)


POLYGON_FRONT_M = 0.5    # footprint_xy's first edge is the spec's front: its ends this close to front_start_xy and the end
POLYGON_MIN_ANGLE = 30.0  # interior angles at least this (sharper: walls of two buildings, not one)


def _crosses(a, b, c, d):
    ccw = lambda p, q, r: (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])  # noqa: E731
    return ccw(a, c, d) * ccw(b, c, d) < 0 and ccw(a, b, c) * ccw(a, b, d) < 0


def _polygon_problems(b):
    """What is wrong with a building's footprint_xy (astra footprint), or []."""
    fp = b['footprint_xy']
    if not (isinstance(fp, list) and len(fp) >= 4 and all(_vec(p, 2) for p in fp)):
        return ['footprint_xy must be a list of 4 or more [x, y] (world), the front first']
    p = np.array(fp, float)
    n = len(p)
    edges = [(p[i], p[(i + 1) % n]) for i in range(n)]
    if any(_crosses(*edges[i], *edges[j]) for i in range(n) for j in range(i + 2, n) if not (i == 0 and j == n - 1)):
        return ['footprint_xy crosses itself']
    out = []
    st, t = np.array(b['front_start_xy'], float), np.array(b['front_tangent_xy'], float)
    if np.linalg.norm(p[0] - st) > POLYGON_FRONT_M or np.linalg.norm(p[1] - (st + t * b['width_m'])) > POLYGON_FRONT_M:
        out.append('footprint_xy must start with the front: front_start_xy, then width_m along front_tangent_xy')
    area = 0.5 * abs(sum(p[i, 0] * p[(i + 1) % n, 1] - p[(i + 1) % n, 0] * p[i, 1] for i in range(n)))
    if area < 4:
        out.append(f'footprint_xy encloses {area:.1f} m²')
    for i in range(n):
        a, c = p[i - 1] - p[i], p[(i + 1) % n] - p[i]
        ang = np.degrees(np.arccos(np.clip(a @ c / max(np.linalg.norm(a) * np.linalg.norm(c), 1e-9), -1, 1)))
        if ang < POLYGON_MIN_ANGLE:
            out.append(f'footprint_xy corner {i} is {ang:.0f} degrees (under {POLYGON_MIN_ANGLE:g})')
    if not isinstance((b.get('evidence') or {}).get('footprint'), dict):
        out.append('a footprint_xy needs evidence.footprint {source, confidence} (astra footprint\'s walls)')
    return out


def _convex(p):
    d = np.roll(p, -1, axis=0) - p
    cross = d[:, 0] * np.roll(d, -1, axis=0)[:, 1] - d[:, 1] * np.roll(d, -1, axis=0)[:, 0]
    return bool((cross >= -1e-6).all() or (cross <= 1e-6).all())


def _overlap(a, b):
    """Overlap area (m²) of two footprints: exact for convex ones, on a 0.25 m raster otherwise."""
    import cv2
    if _convex(a) and _convex(b):
        return cv2.intersectConvexConvex(a, b)[0]
    from matplotlib.path import Path
    lo, hi = np.minimum(a.min(0), b.min(0)), np.maximum(a.max(0), b.max(0))
    g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], .25) + .125, np.arange(lo[1], hi[1], .25) + .125), -1).reshape(-1, 2)
    return float((Path(a).contains_points(g) & Path(b).contains_points(g)).sum() * .0625)


def _samples(fp, k=12):
    """About k x k points spread over a footprint (its parallelogram's grid for a box; inside the polygon otherwise)."""
    if len(fp) == 4:
        u, v = fp[1] - fp[0], fp[3] - fp[0]
        box = [fp[0] + u * a + v * b for a in np.linspace(.02, .98, k) for b in np.linspace(.02, .98, k)]
        if np.allclose(fp[2], fp[0] + u + v, atol=.05):
            return box
    from matplotlib.path import Path
    lo, hi = fp.min(0), fp.max(0)
    g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 2 * k), np.linspace(lo[1], hi[1], 2 * k)), -1).reshape(-1, 2)
    return list(g[Path(fp).contains_points(g)])


def _colors(o, path=''):
    """Every *color value in a building spec (outside evidence), with its path."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k == 'evidence' or k.endswith('_evidence'):
                continue
            p = f'{path}.{k}' if path else k
            if k.endswith('color'):
                yield p, v
            else:
                yield from _colors(v, p)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _colors(v, f'{path}[{i}]')


def check_buildings(run, rel, rep, tiles=None, street=None, rear_road=None):
    try:
        inv = json.loads(_path(run, rel).read_text())
    except (OSError, ValueError) as e:
        rep.err(rel, f'not readable JSON ({e})')
        return
    objs = inv.get('objects')
    if not isinstance(objs, list) or not objs:
        rep.err(rel, 'objects must be a non-empty list of {id, path}')
        return
    world = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    from toolkit.ground import Ground
    ground = Ground.load(run, world)
    # distant skyline buildings are legitimate hundreds of metres out; global coordinates by mistake are ~1.7 km off
    lo, hi = np.array(world['bounds'][0][:2]) - 1200, np.array(world['bounds'][1][:2]) + 1200
    ids, prints, specs = set(), {}, {}
    for i, row in enumerate(objs):
        w = f'{rel} objects[{i}] {row.get("id", "?") if isinstance(row, dict) else "?"}'
        if not (isinstance(row, dict) and isinstance(row.get('id'), str) and isinstance(row.get('path'), str)):
            rep.err(w, 'needs id and path')
            continue
        if row['id'] in ids:
            rep.err(w, 'id repeated')
        ids.add(row['id'])
        try:
            b = json.loads(_path(run, row['path']).read_text())
        except (OSError, ValueError) as e:
            rep.err(w, f'spec not readable: {e}')
            continue
        specs[row['id']] = (row['path'], b)
        if b.get('id') != row['id']:
            rep.err(w, f'spec id {b.get("id")!r} differs from the inventory id')
        if _has_key(b, 'previous_spec'):
            rep.err(w, 'refers to a previous spec version: write every spec complete')
        if not isinstance(b.get('evidence'), dict) or not b['evidence']:
            rep.err(w, 'evidence {position, height, ...: {source, confidence}} missing')
        for path, c in _colors(b):  # the generators append the alpha themselves
            if not (_vec(c, 3) and all(0 <= x <= 1 for x in c)):
                rep.err(w, f'{path} must be [r, g, b] in 0-1 (no alpha), not {c}')
        if b.get('kind') == 'lathed_landmark':
            if feature_enabled('no_scene_generators', run):
                rep.err(w, LATHED_REFUSED)
                continue
            miss = [k for k in LANDMARK_FIELDS if k not in b]
            if miss:
                rep.err(w, f'landmark lacks {miss}')
            continue
        if b.get('kind') != 'building':
            rep.err(w, "kind must be 'building' or 'lathed_landmark'")
            continue
        for k in ('front_start_xy', 'front_tangent_xy', 'inward_xy'):
            if not _vec(b.get(k), 2):
                rep.err(w, f'{k} must be [x, y]')
        num = {'width_m': (2, 250), 'depth_m': (2, 250), 'height_m': (2, 350), 'floors': (1, 120), 'bay_count': (1, 150)}
        for k, (x0, x1) in num.items():
            if not _num(b.get(k)) or not x0 <= b[k] <= x1:
                rep.err(w, f'{k} missing or outside {x0}-{x1}')
        if not _num(b.get('base_z')):
            rep.err(w, 'base_z missing')
        if b.get('style') not in BUILDING_STYLES:
            rep.err(w, f'style must be one of {sorted(BUILDING_STYLES)}')
        else:
            miss = [k for k in BUILDING_STYLES[b['style']] if k not in b]
            if miss:
                rep.err(w, f'style {b["style"]} needs {miss}')
        if 'entry_arch' in b:
            for msg in _arch_problems(b['entry_arch']):
                rep.err(w, f'entry_arch: {msg}')
        if not isinstance(b.get('arched_windows'), bool):
            rep.err(w, 'arched_windows must be true or false')
        if not (_vec(b.get('brick_color'), 3) and all(0 <= x <= 1 for x in b['brick_color'])):
            rep.err(w, 'brick_color must be [r, g, b] in 0-1')
        sc = b.get('side_colors')
        if sc is not None and not (isinstance(sc, dict) and set(sc) <= {'front', 'back', 'start', 'end'}
                                   and all(_vec(c, 3) and all(0 <= x <= 1 for x in c) for c in sc.values())):
            rep.err(w, 'side_colors must be {front, back, start, end: [r, g, b] in 0-1} (any of them; the rest use brick_color)')
        for k in ('signs', 'roof_observations'):
            if not isinstance(b.get(k), list):
                rep.err(w, f'{k} must be a list (empty if none)')
        if all(_vec(b.get(k), 2) for k in ('front_start_xy', 'front_tangent_xy', 'inward_xy')) and all(_num(b.get(k)) for k in ('width_m', 'depth_m')):
            t, n = np.array(b['front_tangent_xy']), np.array(b['inward_xy'])
            if abs(np.linalg.norm(t) - 1) > .02 or abs(np.linalg.norm(n) - 1) > .02 or abs(t @ n) > .05:
                rep.err(w, 'front_tangent_xy and inward_xy must be perpendicular unit vectors')
            if b.get('footprint_xy') is not None:
                if not feature_enabled('footprint_polygons', run):
                    rep.err(w, 'footprint_xy: not part of this trial\'s toolkit version (footprint_polygons is off)')
                    continue
                bad = _polygon_problems(b)
                for msg in bad:
                    rep.err(w, msg)
                if bad:
                    continue
            fp = _footprint(b)
            if not ((lo <= fp.min(0)).all() and (fp.max(0) <= hi).all()):
                rep.err(w, f'footprint {fp.mean(0).round(1).tolist()} far outside the scene (local metres?)')
            prints[row['id']] = fp
            if _num(b.get('base_z')):
                g = ground.z(fp[0][0], fp[0][1])
                if abs(b['base_z'] - g) > 5:
                    rep.err(w, f'base_z {b["base_z"]:.2f} is {b["base_z"] - g:+.1f} m from the ground at the front corner')
                elif ground.measured and abs(b['base_z'] - g) > BASE_OFF_M:  # feature measured_ground
                    rep.warn(w, f'base_z {b["base_z"]:.2f} is {b["base_z"] - g:+.2f} m from the measured ground at the front '
                                f'corner ({g:.2f}; astra ground)')
    import cv2
    names = sorted(prints)
    group = {n: specs[n][1].get('part_of') or n for n in names}  # parts of one composition may overlap
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            if group[x] == group[y] or group[x] == y or group[y] == x:
                continue
            area = _overlap(prints[x], prints[y])
            small = min(cv2.contourArea(prints[x]), cv2.contourArea(prints[y]))
            if small > 0 and area / small > .10:
                rep.err(rel, f'footprints of {x} and {y} overlap {area / small:.0%} of the smaller (parts of one building: '
                             'give them the same part_of)')
    if street:
        from toolkit.ground_mesh import Support
        sup = Support(json.loads(_path(run, street).read_text()), run)
        rear = json.loads(_path(run, rear_road).read_text()) if rear_road else {}
        smp = sorted((x['s_m'], x['slab_t_min_m'], x['slab_t_max_m']) for x in rear.get('samples', []) if 's_m' in x)

        def kind(q):  # behind s = 0 the rear road bends the road slab: use its sampled edges there
            st_, tt = sup.st(*q)
            if smp and st_ < 0:
                lo_t = float(np.interp(st_, [x[0] for x in smp], [x[1] for x in smp]))
                hi_t = float(np.interp(st_, [x[0] for x in smp], [x[2] for x in smp]))
                return 'Metric_ground_and_road' if lo_t <= tt <= hi_t else None
            return sup.at(*q)['surface']
        ego = np.array(world['ego_path_local'])[:, :2]
        for name, fp in prints.items():
            if np.min(np.linalg.norm(ego - fp.mean(0), axis=1)) > 100:
                continue  # distant skyline: the road model is not meant to reach there
            pts = _samples(fp)
            kinds = [kind(q) for q in pts]
            road = sum(k == 'Metric_ground_and_road' for k in kinds) / len(kinds)
            walk = sum(k in ('Sidewalk_left', 'Sidewalk_right') for k in kinds) / len(kinds)
            if road > .02:
                rep.err(rel, f'{name} covers the road ({road:.0%} of its footprint between the curbs)')
            elif walk > .2:
                rep.warn(rel, f'{name} stands {walk:.0%} on the sidewalk')
    if tiles:
        try:
            man = json.loads(_path(run, tiles).read_text())
        except (OSError, ValueError) as e:
            rep.err(tiles, f'not readable JSON ({e})')
            return
        if not all(isinstance(v, dict) and v.get('producer') == 'toolkit.textures' for v in man.values()):
            rep.err(tiles, 'tile manifest not written by astra textures')
        for bid, (path, b) in specs.items():
            if 'brick_color' in b and b.get('kind') == 'building':
                tile = man.get(bid)
                if tile is None:
                    rep.err(tiles, f'{bid} has no brick tile: run astra textures on the current inventory')
                elif list(tile.get('base_color_linear', [])) != list(b['brick_color'][:3]):
                    rep.warn(tiles, f'{bid}: tile colour differs from its brick_color (re-run astra textures)')


COMPOSITE_SHAPES = ('lathe', 'extrude', 'box', 'cylinder', 'cone', 'sphere', 'decal')
WRAP_HOSTS = ('lathe', 'cylinder', 'cone')


def _host_z_range(h):
    """The vertical extent of a part in the object's frame (for decal placement), or None."""
    z = (h.get('at_m') or [0, 0, 0])[2]
    if h['shape'] == 'lathe' and isinstance(h.get('profile_m'), list) and h['profile_m']:
        return z + h['profile_m'][0][0], z + h['profile_m'][-1][0]
    if h['shape'] in ('cylinder', 'cone', 'extrude') and _num(h.get('height_m')):
        return z, z + h['height_m']
    if h['shape'] == 'box' and _vec(h.get('size_m'), 3):
        return z, z + h['size_m'][2]
    return None


ORGANIC_KEYS = ('texture', 'noise', 'scatter')


def _check_organic(p, pw, rep, organic):
    """A composite part's texture, noise and scatter (feature organic_composites)."""
    if not organic:
        if any(k in p for k in ORGANIC_KEYS):
            rep.err(pw, 'texture, noise and scatter are not part of this trial\'s toolkit version (organic_composites is off)')
        return
    tx = p.get('texture')
    if tx is not None and not (isinstance(tx, dict) and set(tx) <= {'variation', 'bump', 'scale_m'}
                               and all(_num(v) for v in tx.values()) and 0 <= tx.get('variation', 0.2) <= 1
                               and 0 <= tx.get('bump', 0.3) <= 1 and 0.02 <= tx.get('scale_m', 0.5) <= 20):
        rep.err(pw, 'texture must be {variation 0-1, bump 0-1, scale_m 0.02-20}')
    nz = p.get('noise')
    if nz is not None and not (isinstance(nz, dict) and set(nz) <= {'amplitude_m', 'scale_m'} and _num(nz.get('amplitude_m'))
                               and 0 < nz['amplitude_m'] <= 1 and _num(nz.get('scale_m', 0.5)) and 0.02 <= nz.get('scale_m', 0.5) <= 20):
        rep.err(pw, 'noise must be {amplitude_m (0-1 m), scale_m 0.02-20}')
    sc = p.get('scatter')
    if sc is None:
        return
    if not isinstance(sc, dict) or set(sc) - {'count', 'on', 'area_m', 'z_m', 'scale', 'rotate_deg', 'seed'}:
        rep.err(pw, 'scatter must be {count, on or area_m (with z_m), scale, rotate_deg, seed}')
        return
    if not (isinstance(sc.get('count'), int) and 1 <= sc['count'] <= 2000):
        rep.err(pw, 'scatter count: 1-2000 copies')
    if (sc.get('on') is None) == (sc.get('area_m') is None):
        rep.err(pw, 'scatter needs on (a part\'s id) or area_m [[x, y], ...], not both')
    elif sc.get('area_m') is not None and (_polygon(sc['area_m']) is None or not _num(sc.get('z_m', 0.0))):
        rep.err(pw, 'scatter area_m: 3 or more [x, y] points (and z_m, the height they stand on)')
    lo_hi = sc.get('scale', [0.8, 1.2])
    if not (_vec(lo_hi, 2) and 0.05 <= lo_hi[0] <= lo_hi[1] <= 5):
        rep.err(pw, 'scatter scale: [min, max] of 0.05-5')
    if not (_num(sc.get('rotate_deg', 180)) and 0 <= sc.get('rotate_deg', 180) <= 180):
        rep.err(pw, 'scatter rotate_deg: 0-180')
    if p.get('repeat') is not None:
        rep.err(pw, 'scatter or repeat, not both')
    if p.get('shape') == 'decal':
        rep.err(pw, 'a decal cannot be scattered')


def check_composites(run, rel, rep):
    """Composite objects (docs/spec_formats.md, "Composite objects"; feature composite_objects)."""
    if not feature_enabled('composite_objects', run):
        rep.err(rel, 'composite objects are not part of this trial\'s toolkit version (composite_objects is off)')
        return
    vegetation = feature_enabled('vegetation_kinds', run)  # foliage and grass parts
    organic = feature_enabled('organic_composites', run)  # texture, noise, scatter
    try:
        data = json.loads(_path(run, rel).read_text())
    except (OSError, ValueError) as e:
        rep.err(rel, f'not readable: {e}')
        return
    objs = data.get('objects') if isinstance(data, dict) else None
    if not isinstance(objs, list) or not objs:
        rep.err(rel, 'needs {"objects": [composite, ...]}')
        return
    ids = set()
    for i, o in enumerate(objs):
        w = f'{rel} objects[{i}] {o.get("id", "?") if isinstance(o, dict) else "?"}'
        if not isinstance(o, dict) or not isinstance(o.get('id'), str) or not o['id']:
            rep.err(w, 'needs an id')
            continue
        if o['id'] in ids:
            rep.err(w, 'id repeated')
        ids.add(o['id'])
        if o.get('kind') != 'composite':
            rep.err(w, "kind must be 'composite'")
        if o.get('category') not in ('buildings', 'static'):
            rep.err(w, "category must be 'buildings' (landmarks, building parts) or 'static' (street objects)")
        if not _vec(o.get('origin_xy'), 2) or not _num(o.get('base_z')):
            rep.err(w, 'origin_xy [x, y] and base_z (local metres) needed')
        if 'heading_deg' in o and not _num(o['heading_deg']):
            rep.err(w, 'heading_deg must be a number')
        if not isinstance(o.get('evidence'), dict) or not o['evidence']:
            rep.err(w, 'evidence {shape, position, ...: {source, confidence}} missing')
        for path, c in _colors(o):
            if not (_vec(c, 3) and all(0 <= x <= 1 for x in c)):
                rep.err(w, f'{path} must be [r, g, b] in 0-1 (no alpha), not {c}')
        parts = o.get('parts')
        if not isinstance(parts, list) or not parts or len(parts) > 200:
            rep.err(w, 'parts must be a list of 1-200 parts')
            continue
        by_id = {}
        for j, p in enumerate(parts):
            pw = f'{w} parts[{j}] {p.get("id", "?") if isinstance(p, dict) else "?"}'
            if not isinstance(p, dict) or not isinstance(p.get('id'), str):
                rep.err(pw, 'needs an id')
                continue
            if p['id'] in by_id:
                rep.err(pw, 'part id repeated')
            by_id[p['id']] = p
            s = p.get('shape')
            shapes = COMPOSITE_SHAPES + (LEAFY_PARTS if vegetation else ())
            _check_organic(p, pw, rep, organic)
            if s not in shapes:
                rep.err(pw, f'shape {s!r} unknown: one of {list(shapes)}')
                continue
            if not _vec(p.get('color'), 3):
                rep.err(pw, 'color [r, g, b] needed')
            if 'at_m' in p and not _vec(p['at_m'], 3):
                rep.err(pw, 'at_m must be [x, y, z]')
            if 'rotation_deg' in p and (s == 'decal' or not _vec(p['rotation_deg'], 3)):
                rep.err(pw, 'rotation_deg must be [rx, ry, rz] (not on decals)')
            rep_ = p.get('repeat')
            if rep_ is not None and not (isinstance(rep_, dict) and (
                    (isinstance(rep_.get('around'), int) and 1 <= rep_['around'] <= 64 and _num(rep_.get('start_deg', 0)))
                    or (isinstance(rep_.get('along'), int) and 1 <= rep_['along'] <= 64 and _vec(rep_.get('step_m'), 3)))):
                rep.err(pw, 'repeat must be {"around": n, "start_deg": a} or {"along": n, "step_m": [dx, dy, dz]} (n 1-64)')
            pos = lambda k: _num(p.get(k)) and p[k] > 0  # noqa: E731
            if s == 'lathe':
                pr = p.get('profile_m')
                if not (isinstance(pr, list) and len(pr) >= 2 and all(_vec(q, 2) and q[1] >= 0 for q in pr)
                        and all(a[0] <= b[0] for a, b in zip(pr, pr[1:])) and max(q[1] for q in pr) > 0):
                    rep.err(pw, 'profile_m must be [[z, r], ...] from the bottom up (2 or more points, radii >= 0)')
                for b in p.get('bands', []):
                    if not (isinstance(b, dict) and _vec(b.get('z'), 2) and b['z'][0] <= b['z'][1] and _vec(b.get('color'), 3)):
                        rep.err(pw, 'bands must be [{"z": [z0, z1], "color": [r, g, b]}, ...]')
            elif s == 'extrude':
                fp = p.get('footprint_m')
                if not (isinstance(fp, list) and len(fp) >= 3 and all(_vec(q, 2) for q in fp)) or not pos('height_m'):
                    rep.err(pw, 'extrude needs footprint_m [[x, y], ...] (3 or more points) and height_m > 0')
            elif s == 'box':
                if not (_vec(p.get('size_m'), 3) and all(v > 0 for v in p['size_m'])):
                    rep.err(pw, 'box needs size_m [x, y, z] > 0')
            elif s == 'cylinder':
                if not (pos('radius_m') and pos('height_m')):
                    rep.err(pw, 'cylinder needs radius_m and height_m > 0')
            elif s == 'cone':
                if not (_vec(p.get('radius_m'), 2) and min(p['radius_m']) >= 0 and max(p['radius_m']) > 0 and pos('height_m')):
                    rep.err(pw, 'cone needs radius_m [bottom, top] and height_m > 0')
            elif s == 'sphere':
                if not pos('radius_m') or ('scale' in p and not (_vec(p['scale'], 3) and min(p['scale']) > 0)):
                    rep.err(pw, 'sphere needs radius_m > 0 (and scale [sx, sy, sz] > 0 if given)')
            elif s == 'foliage':
                hull = p.get('hull', 'ellipsoid')
                _check_tones(p, pw, rep)
                if p.get('top', 'loose') not in ('clipped', 'loose'):
                    rep.err(pw, "foliage top: 'clipped' or 'loose'")
                if hull not in FOLIAGE_HULLS:
                    rep.err(pw, f'foliage hull must be one of {list(FOLIAGE_HULLS)}')
                elif hull == 'ellipsoid' and (not pos('radius_m') or ('scale' in p and not (_vec(p['scale'], 3) and min(p['scale']) > 0))):
                    rep.err(pw, 'foliage ellipsoid needs radius_m > 0 (and scale [sx, sy, sz] > 0 if given)')
                elif hull == 'box' and not (_vec(p.get('size_m'), 3) and all(v > 0 for v in p['size_m'])):
                    rep.err(pw, 'foliage box needs size_m [x, y, z] > 0')
                elif hull == 'extrude' and (_polygon(p.get('footprint_m')) is None or not pos('height_m')):
                    rep.err(pw, 'foliage extrude needs footprint_m [[x, y], ...] (3 or more points) and height_m > 0')
                elif hull == 'profile':
                    pr = p.get('profile_m')
                    if not (isinstance(pr, list) and len(pr) >= 2 and all(_vec(q, 2) and q[1] >= 0 for q in pr)
                            and all(a[0] < b[0] for a, b in zip(pr, pr[1:]))):
                        rep.err(pw, 'foliage profile needs profile_m [[z, r], ...] from the bottom up')
            elif s == 'grass':
                _check_tones(p, pw, rep)
                a = _polygon(p.get('footprint_m'))
                if a is None or a < 0.01 or not (_num(p.get('height_m')) and 0.02 <= p['height_m'] <= 1.5):
                    rep.err(pw, 'grass needs footprint_m [[x, y], ...] (3 or more points) and height_m of 0.02-1.5 m')
                if p.get('density') is not None and not (_num(p['density']) and 2 <= p['density'] <= 200):
                    rep.err(pw, 'grass density: 2-200 tufts per m2')
            else:
                if not (_num(p.get('azimuth_deg')) and _num(p.get('z_m')) and _vec(p.get('size_m'), 2) and min(p['size_m']) > 0):
                    rep.err(pw, 'decal needs on, azimuth_deg, z_m and size_m [width, height]')
                if p.get('outline', 'oval') not in ('oval', 'rect'):
                    rep.err(pw, "outline must be 'oval' or 'rect'")
                if 'text' in p and not (isinstance(p['text'], str) and 0 < len(p['text']) <= 40):
                    rep.err(pw, 'text must be 1-40 characters')
        for p in parts:  # a scattered part's host
            sc = p.get('scatter') if isinstance(p, dict) and organic else None
            if isinstance(sc, dict) and sc.get('on') is not None:
                host = by_id.get(sc['on'])
                if host is None or host is p or host.get('shape') == 'decal' or host.get('scatter'):
                    rep.err(f'{w} parts {p.get("id")}', f'scatter on {sc["on"]!r}: another part of this object (no decal, not '
                                                       'scattered itself)')
        shapes_used = {p.get('shape') for p in parts if isinstance(p, dict)}
        if vegetation and VEGETATION_NAME.search(o['id']) and not shapes_used & set(LEAFY_PARTS) \
                and shapes_used & {'sphere', 'cone', 'box', 'cylinder', 'lathe', 'extrude'}:
            rep.warn(w, 'looks like vegetation built from plain shapes ('
                        f'{", ".join(sorted(x for x in shapes_used if x))}): build hedges, shrubs and grass as street objects '
                        '(kinds hedge, shrub, grass; astra vegetation), or give the composite foliage or grass parts')
        for p in parts:
            if not isinstance(p, dict) or p.get('shape') != 'decal':
                continue
            pw = f'{w} decal {p.get("id")}'
            host = by_id.get(p.get('on'))
            if host is None or host.get('shape') == 'decal':
                rep.err(pw, f'on {p.get("on")!r}: not a part of this object (decals go on lathe, cylinder, cone or box parts)')
                continue
            if host.get('shape') not in WRAP_HOSTS + ('box',):
                rep.err(pw, f'on {host["id"]}: decals go on lathe, cylinder, cone or box parts')
                continue
            if host.get('shape') in WRAP_HOSTS and host.get('rotation_deg'):
                rep.err(pw, f'on {host["id"]}: a wrapped decal needs an upright host (no rotation_deg)')
            zr = _host_z_range(host)
            if zr and _num(p.get('z_m')) and _vec(p.get('size_m'), 2) and not (
                    zr[0] <= p['z_m'] - p['size_m'][1] / 2 and p['z_m'] + p['size_m'][1] / 2 <= zr[1]):
                rep.err(pw, f'z_m {p["z_m"]} +/- {p["size_m"][1] / 2:g} m is outside its host {host["id"]} '
                            f'({zr[0]:.2f}-{zr[1]:.2f} m in the object\'s frame)')


def check_composites_file(run, rel):
    rep = Report()
    check_composites(pathlib.Path(run), rel, rep)
    return rep


def check_traced(run, rel, rep):
    try:
        data = json.loads(_path(run, rel).read_text())
    except (OSError, ValueError) as e:
        rep.err(rel, f'not readable JSON ({e})')
        return
    items = data.get('items') if isinstance(data, dict) else data
    if not isinstance(items, list):
        rep.err(rel, 'expected a list of items or {"items": [...]}')
        return
    cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())['cameras']
    for i, it in enumerate(items):
        w = f'{rel} items[{i}] {it.get("object_name", "?") if isinstance(it, dict) else "?"}'
        if not isinstance(it, dict):
            rep.err(w, 'not an object')
            continue
        if 'source_mask_path' in it:
            continue  # vehicle jobs from astra outline-jobs
        c = cams.get(it.get('camera'))
        if not c:
            rep.err(w, 'camera must be a camera name, e.g. CAM_FRONT')
        elif not isinstance(it.get('index'), int) or not 0 <= it['index'] < len(c['frames']):
            rep.err(w, 'index must be a frame index of that camera')
        poly = it.get('observed_polygon')
        width, height = (c['width'], c['height']) if c else (1600, 900)
        if not (isinstance(poly, list) and len(poly) >= 3 and all(_vec(p, 2) and 0 <= p[0] <= width and 0 <= p[1] <= height
                                                                   for p in poly)):
            rep.err(w, f'observed_polygon must be >= 3 [u, v] points inside the {width}x{height} image')
        if not it.get('evidence'):
            rep.err(w, 'evidence missing')


def _scene_names(run, vehicles, street, buildings, composites=None):
    """The scene object names the given specs build (what a traced outline's object_name must be), and building ids."""
    names, bare = set(), set()
    try:
        if composites:
            names |= {o.get('id') for o in json.loads(_path(run, composites).read_text()).get('objects', [])}
        if vehicles:
            names |= {v.get('object_name') for v in json.loads(_path(run, vehicles).read_text()).get('vehicles', [])}
        if street:
            names |= {o.get('id') for o in json.loads(_path(run, street).read_text()).get('objects', [])}
        if buildings:
            for row in json.loads(_path(run, buildings).read_text()).get('objects', []):
                b = json.loads(_path(run, row['path']).read_text())
                names.add(b['id'] if b.get('kind') == 'lathed_landmark' else f'{b["id"]}_architecture')
                if b.get('kind') != 'lathed_landmark':
                    bare.add(b['id'])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None, None  # reported by the spec checks
    return names, bare


def _traced_names(run, seen, vehicles, street, buildings, rep, composites=None):
    """Each traced outline must name an object the specs checked with it build (the audit masks that object)."""
    traced = {}
    for n, rel in seen.items():
        try:
            data = json.loads(_path(run, rel).read_text())
        except (OSError, ValueError):
            continue
        items = data.get('items', []) if isinstance(data, dict) else data
        if any(isinstance(it, dict) and it.get('object_name') == n and 'source_mask_path' not in it for it in items):
            traced[n] = rel
    if not traced:
        return
    if not (vehicles or street or buildings):
        rep.warn('jobs', 'traced outline object names not checked: pass the specs they outline too')
        return
    names, bare = _scene_names(run, vehicles, street, buildings, composites)
    if names is None:
        return
    for n, rel in traced.items():
        if n in bare:
            rep.err(rel, f'{n}: a building\'s scene object is {n}_architecture (its main body)')
        elif n not in names:
            rep.err(rel, f'{n} is not an object the specs checked with it build (vehicle object_name, street object id, '
                         'building <id>_architecture, landmark or composite id)')


OBJECT_LIST = 'object_list'  # the scene object list
BRIDGE_TOOL = 'bridge_tool'  # railings and barriers from astra bridge
BRIDGE_KINDS = ('bridge_railing', 'bridge_barrier', 'railing_or_fence')


def _built_ids(run, vehicles, street, buildings, composites, far_context=None, bridge=None):
    """What a recipe builds, by the names a scene object list may give in `built_as`: vehicle object names, street
    object, lane line and composite ids, building ids, and `street:<field>` for a road field the street spec fills
    (curb_fits, reviewed_crosswalks, lane_lines, ...), far context block ids and `far_context`, bridge line objects
    (Bridge_<id>) and `bridge`."""
    ids = set()
    load = lambda rel: json.loads(_path(run, rel).read_text()) if rel and _path(run, rel).is_file() else {}  # noqa: E731
    ids |= {v.get('object_name') for v in load(vehicles).get('vehicles', []) if isinstance(v, dict)}
    s = load(street)
    ids |= {o.get('id') for o in s.get('objects', []) if isinstance(o, dict)}
    road = s.get('road', {}) if isinstance(s.get('road'), dict) else {}
    ids |= {ln.get('id') for ln in road.get('lane_lines', []) if isinstance(ln, dict)}
    ids |= {f'street:{k}' for k, v in road.items() if v}
    ids |= {o.get('id') for o in load(composites).get('objects', []) if isinstance(o, dict)}
    ids |= {o.get('id') for o in load(buildings).get('objects', []) if isinstance(o, dict)}
    blocks = load(far_context).get('blocks', [])
    ids |= {b.get('id') for b in blocks if isinstance(b, dict)} | ({'far_context'} if blocks else set())
    built = [ln for ln in load(bridge).get('lines', []) if isinstance(ln, dict) and ln.get('build')]
    ids |= {f'Bridge_{ln.get("id")}' for ln in built} | ({'bridge'} if built else set())
    return {i for i in ids if i}


def check_bridge(run, rel, rep):
    """astra bridge's lines: each with a kind, a polyline of 2+ [x, y], a base height per vertex and
    build heights (top, and a barrier's beam band)."""
    try:
        lines = json.loads(_path(run, rel).read_text())['lines']
    except (OSError, ValueError, KeyError, TypeError) as e:
        rep.err(rel, f'not a bridge file ({e})')
        return
    for ln in lines:
        w = f'{rel}: {ln.get("id", "?")}'
        poly = ln.get('polyline_xy')
        if ln.get('kind') not in BRIDGE_KINDS:
            rep.err(w, f'kind must be one of {list(BRIDGE_KINDS)}')
        if not (isinstance(poly, list) and len(poly) >= 2 and all(_vec(q, 2) for q in poly)):
            rep.err(w, 'polyline_xy must be 2+ [x, y] points')
        elif not (isinstance(ln.get('base_z'), list) and len(ln['base_z']) == len(poly) and all(_num(z) for z in ln['base_z'])):
            rep.err(w, 'base_z must give a height for every polyline vertex')
        h = ln.get('build_heights') or {}
        if ln.get('build') and not (_num(h.get('top_m')) and 0.3 <= h['top_m'] <= 2.5):
            rep.err(w, 'build_heights.top_m must be 0.3-2.5 m for a line that is built')
        if ln.get('build') and h.get('beam_m') is not None and not (_vec(h['beam_m'], 2) and h['beam_m'][0] < h['beam_m'][1]):
            rep.err(w, 'build_heights.beam_m must be [bottom, top]')


def check_far_context(run, rel, rep):
    """astra skyline's far context: blocks with an outline of 3+ world points, a horizontal normal,
    a positive depth and colours."""
    try:
        blocks = json.loads(_path(run, rel).read_text())['blocks']
    except (OSError, ValueError, KeyError, TypeError) as e:
        rep.err(rel, f'not a far context file ({e})')
        return
    for b in blocks:
        w = f'{rel}: {b.get("id", "?")}'
        if not (isinstance(b.get('outline_world'), list) and len(b['outline_world']) >= 3 and all(_vec(p, 3) for p in b['outline_world'])):
            rep.err(w, 'outline_world must be 3+ [x, y, z] points')
        if not (_vec(b.get('normal_xy'), 2) and abs(math.hypot(*b['normal_xy']) - 1) < 0.01):
            rep.err(w, 'normal_xy must be a unit [x, y] vector')
        if not (_num(b.get('depth_m')) and b['depth_m'] > 0):
            rep.err(w, 'depth_m must be positive')
        for k in ('color', 'side_color'):
            c = b.get(k)
            if not (isinstance(c, list) and len(c) == 3 and all(_num(x) and 0 <= x <= 1 for x in c)):
                rep.err(w, f'{k} must be [r, g, b] in 0-1 (linear)')


def check_objects(run, rel, ids, rep):
    """The scene object list (docs/spec_formats.md, "Scene object list"): every entry is built (`built_as` names what the
    recipe builds) or omitted with a reason."""
    try:
        data = json.loads(_path(run, rel).read_text())
    except (OSError, ValueError) as e:
        rep.err(rel, f'not readable: {e}')
        return
    objs = data.get('objects') if isinstance(data, dict) else None
    if not isinstance(objs, list) or not objs:
        rep.err(rel, 'needs {"objects": [entry, ...]}')
        return
    seen = set()
    for i, o in enumerate(objs):
        w = f'{rel} objects[{i}] {o.get("id", "?") if isinstance(o, dict) else "?"}'
        if not (isinstance(o, dict) and isinstance(o.get('id'), str) and o['id'] and isinstance(o.get('kind'), str) and o['kind']):
            rep.err(w, 'needs an id and a kind (railing, fence, sign, bench, ...)')
            continue
        if o['id'] in seen:
            rep.err(w, 'id repeated')
        seen.add(o['id'])
        if not (isinstance(o.get('seen_in'), list) and o['seen_in'] and all(isinstance(v, str) and re.fullmatch(r'CAM_[A-Z_]+/\d+', v) for v in o['seen_in'])):
            rep.err(w, 'seen_in: the photos that show it, e.g. ["CAM_BACK_RIGHT/008"]')
        built = o.get('built_as')
        built = [built] if isinstance(built, str) else built
        omitted = o.get('omitted')
        if (built is None) == (not (isinstance(omitted, str) and omitted.strip())):
            rep.err(w, f'{o["kind"]}: needs exactly one of built_as (what builds it) or omitted (why it is left out)')
        elif built is not None:
            unknown = [b for b in built if b not in ids] if isinstance(built, list) and built else ['(empty)']
            if unknown:
                rep.err(w, f'{o["kind"]}: built_as names nothing the recipe builds: {unknown[:4]} (an object, composite or '
                           f'building id, a vehicle object name, or street:<road field>)')


def check(run_dir, vehicles=None, jobs=(), street=None, rear_road=None, buildings=None, tiles=None, recipe=None,
          composites=None, objects=None):
    run = pathlib.Path(run_dir).resolve()
    rep = Report()
    far = brg = None
    unreviewed = []
    if recipe:
        from toolkit import recipe as tk_recipe
        try:
            r = json.loads(_path(run, recipe).read_text())
            bad = tk_recipe.problems(r)
        except (OSError, ValueError) as e:
            r, bad = {}, [f'not readable JSON ({e})']
        for b in bad:
            rep.err(recipe, b)
        if vehicles or jobs or street or rear_road or buildings or tiles or composites or objects:
            rep.err(recipe, 'pass either --recipe or the individual files, not both')
        elif not bad:
            vehicles, jobs, street, rear_road, buildings, tiles = (r['vehicles'], r['outline_jobs'], r['street'],
                                                                     r.get('rear_road'), r['buildings'], r['tiles'])
            composites, objects = r.get('composites'), r.get('objects')
            far, brg = r.get('far_context'), r.get('bridge')
            if brg and not feature_enabled(BRIDGE_TOOL, run):
                rep.err(recipe, 'bridge: not part of this trial\'s toolkit version (bridge_tool is off)')
            elif brg and _path(run, brg).is_file():
                check_bridge(run, brg, rep)
            if feature_enabled(BRIDGE_TOOL, run) and not brg:
                try:
                    sb = json.loads(_path(run, r['street']).read_text()).get('bridge')
                except (OSError, ValueError, AttributeError):
                    sb = None
                if isinstance(sb, dict) and sb.get('parapets', True) is False:
                    rep.err(recipe, 'bridge missing: the street\'s bridge has parapets false, so name astra bridge\'s file '
                                    '(derived/static/bridge_vNNN.json) in the recipe as "bridge"')
            if far and not feature_enabled('far_context', run):
                rep.err(recipe, 'far_context: not part of this trial\'s toolkit version (far_context is off)')
            elif far and _path(run, far).is_file():
                check_far_context(run, far, rep)
            if feature_enabled('stage_review', run):  # reported after the files' own checks: a missing review hides none
                from toolkit import review
                for key in review.STAGES:
                    if r.get(key) and _path(run, r[key]).is_file():
                        ok, why = review.accepted(run, r[key])
                        if not ok:
                            unreviewed.append(f'{key}: {why}')
            if not objects and feature_enabled(OBJECT_LIST, run):
                rep.err(recipe, 'objects missing: name the scene object list (derived/objects_vNNN.json) in the recipe')
            if r.get('sky_hdri') and not feature_enabled('sky_hdri', run):
                rep.err(recipe, 'sky_hdri: not part of this trial\'s toolkit version (sky_hdri is off)')
            elif r.get('sky_hdri') and not r.get('sky'):
                rep.err(recipe, 'sky_hdri needs the recipe\'s sky (astra sky): it replaces the sky that paints for the cameras')
            from toolkit import walls as tk_walls  # openings stay open; checked on the photos
            unreviewed += tk_walls.gate(run, r)
            for k, v in (('vehicles', vehicles), ('street', street), ('rear_road', rear_road), ('buildings', buildings),
                         ('tiles', tiles), ('composites', composites), ('sun', r.get('sun')), ('sky', r.get('sky')),
                         ('objects', objects), ('far_context', r.get('far_context')), ('bridge', r.get('bridge')),
                         ('sky_hdri', r.get('sky_hdri')), ('walls', r.get('walls')),
                         *(('outline_jobs', j) for j in jobs)):
                if v and not _path(run, v).is_file():
                    rep.err(recipe, f'{k}: {v} not found')
            if not rep.errors and r.get('overrides'):
                from toolkit import overrides as tk_overrides
                for b in tk_overrides.problems(run, r):
                    rep.err(recipe, b)
            if rep.errors:
                vehicles, jobs, street, rear_road, buildings, tiles, composites, objects = None, (), None, None, None, None, None, None
            for e in unreviewed:
                rep.err(recipe, e)
    if objects:
        check_objects(run, objects, _built_ids(run, vehicles, street, buildings, composites, far, brg), rep)
    if composites:
        check_composites(run, composites, rep)
    if buildings:
        check_buildings(run, buildings, rep, tiles, street, rear_road)
    for rel in [vehicles] if vehicles else []:
        check_vehicles(run, rel, rep)
    if street:
        check_street(run, street, rep)
        try:
            _coverage(run, street, rear_road, rep)
        except (OSError, ValueError, KeyError, TypeError) as e:
            rep.err(street, f'coverage not checkable: {type(e).__name__}: {e}')
        try:
            unseen = annotated_unseen_named(run, street, composites)
        except (OSError, ValueError, KeyError, TypeError):
            unseen = []
        for oid, tok in unseen:
            rep.err(street, f'{oid}: annotation_instance {tok[:8]}: no photo shows this annotated object, so it is not placed '
                            'from the annotations; leave it out')
        try:
            missing = annotated_static_missing(run, street, composites)
        except (OSError, ValueError, KeyError, TypeError):
            missing = []
        if missing:
            rep.warn(street, f'{len(missing)} annotated cone(s)/barrier(s) neither placed (a street object within '
                             f'{PLACED_M:g} m, or `annotation_instance` on the object) nor excluded (street spec `excluded`): '
                             + '; '.join(f'{c.split(".")[-1]} {t[:8]} at [{xy[0]}, {xy[1]}] h {h} m' for t, c, xy, h in missing[:6])
                             + (' ...' if len(missing) > 6 else ''))
    if rear_road:
        check_rear_road(run, rear_road, rep)
    seen = {}
    for rel in jobs:
        check_traced(run, rel, rep)
        try:
            data = json.loads(_path(run, rel).read_text())
            items = data.get('items', []) if isinstance(data, dict) else data
            for it in items if isinstance(items, list) else []:
                n = it.get('object_name') if isinstance(it, dict) else None
                if n in seen:
                    rep.err(rel, f'{n} is also in {seen[n]}: pass only your current outline files (one entry per object)')
                elif n:
                    seen[n] = rel
        except (OSError, ValueError):
            pass
    _traced_names(run, seen, vehicles, street, buildings, rep, composites)
    result = {'passed': not rep.errors, 'errors': rep.errors, 'warnings': rep.warnings,
              'checked': {'vehicles': vehicles, 'jobs': list(jobs), 'street': street, 'rear_road': rear_road,
                          'buildings': buildings, 'tiles': tiles, 'recipe': recipe, 'composites': composites, 'objects': objects}}
    RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)('specs', 'check', passed=result['passed'], errors=len(rep.errors),
                                                      warnings=len(rep.warnings), checked=result['checked'])
    return result


def main():
    ap = argparse.ArgumentParser(description='Check spec files against docs/spec_formats.md')
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('--run', required=True)
    c.add_argument('--vehicles', help='vehicle spec, relative to the run folder')
    c.add_argument('--jobs', nargs='*', default=[], help='outline job files (vehicle jobs or traced outlines)')
    c.add_argument('--street', help='street spec, relative to the run folder')
    c.add_argument('--rear-road', help='rear-road spec, relative to the run folder')
    c.add_argument('--buildings', help='building inventory, relative to the run folder')
    c.add_argument('--tiles', help='textures manifest (astra textures), relative to the run folder')
    c.add_argument('--recipe', help='recipe: checks every file it names, together')
    c.add_argument('--composites', help='composite objects, relative to the run folder')
    c.add_argument('--objects', help='the scene object list, checked against the files given with it')
    a = ap.parse_args()
    require_project(a.run)
    r = check(a.run, a.vehicles, a.jobs, a.street, a.rear_road, a.buildings, a.tiles, a.recipe, a.composites, a.objects)
    print(f'{"PASSED" if r["passed"] else "FAILED"}: {len(r["errors"])} error(s), {len(r["warnings"])} warning(s)')
    for e in r['errors'][:60]:
        print('  ERROR  ' + e)
    if len(r['errors']) > 60:
        print(f'  ... {len(r["errors"]) - 60} more errors')
    for w in r['warnings'][:30]:
        print('  WARN   ' + w)
    sys.exit(0 if r['passed'] else 1)


if __name__ == '__main__':
    main()
