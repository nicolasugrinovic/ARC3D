"""problems: an audit's results as a short list of what to fix, worst first, plus one review sheet of the worst outlines.

    python -m toolkit.problems --run RUN_DIR --audit TAG [--max-outlines 12]

Reads the reports of audit TAG in RUN_DIR/outputs/validation (also the part reports of an audit that stopped early)
and writes, never overwriting:
    audit_<TAG>_problems.md    one line per problem, worst first, with its pattern and the usual fix
    audit_<TAG>_problems.json  the same with every number
    audit_<TAG>_review.jpg     the worst outline problems in one captioned sheet: a crop of the source image with the
                               observed outline (green) and the rendered one (magenta)
Contact, per vehicle (gaps over 0.10 m, as in the audit; a positive gap is above the surface), listed in this order
(what needs spec work first, then by the number of failing timestamps):
    no_support   no surface under it at some timestamps: a hole in the ground or road, or outside the modelled street
    constant     the same gap at every timestamp it fails: the whole vehicle sits too high or too low -> support-fit
    varying      the gap changes along its path: a slope or curb under the path -> check the ground there; support-fit
    curb_overlap a parked vehicle whose lower vertices land on the road and on a sidewalk: it stands across a curb ->
                 the across-street shift that puts its annotated box on the road (`parked_support`)
    lowest_band  only the strict lowest-2 mm check fails: usually tilt on a slope or a curb
Wheels (`wheel_contact`), per vehicle with a wheel more than 2 cm above or 5 cm into the surface: the wheels and
timestamps, and support-fit, which fits height, pitch and roll to the four wheels.
Sidewalks (`sidewalk_outlines`), reported: the stretches where the scene's raised ground differs from the photos'
(sidewalk_check_<TAG>.json), largest first, with the photos to look at.
Outlines, measured objects below IoU 0.30, with the reason read from the two masks:
    not_rendered (nothing rendered in that view: hidden or outside), no_overlap (with the pixel offset), shifted (overlapping,
    but its centre is off by more than a quarter of the observed outline's size), too_large, too_small (area ratio beyond 2),
    partial (the rest). Objects without an observed outline are counted.
Failed materials, camera and GLB checks are passed through. `astra audit` runs this at its end. Inside a trial the
harness's feature list switches it (toolkit.runtime.feature_enabled): without `audit_problems` nothing is written.
"""
import argparse
import collections
import json
import math
import pathlib
import re
import sys

from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.problems'
FEATURE = 'audit_problems'
GAP_M = 0.10            # the audit's contact tolerance
CONSTANT_SPREAD_M = 0.02
IOU_BELOW = 0.30
AREA_RATIO = 2.0
LIST_OUTLINES = 15
TILE = (320, 240)


class ProblemsError(RuntimeError):
    pass


def enabled(run):
    return feature_enabled(FEATURE, run)


def _read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def _secs(ts, t0):
    return round((ts - t0) / 1e6, 1)


def _street_support(run, tag):
    """Support of the street spec the audited scene was built from (from the audit's expanded recipe), or None."""
    from toolkit.ground_mesh import Support
    rows = [json.loads(l) for l in (run / 'logs' / 'main_logs.txt').read_text().splitlines() if l.startswith('{')]
    st = [r for r in rows if r.get('producer') == 'toolkit.audit' and r.get('action') == 'start' and r.get('version') == tag]
    if not st or not st[-1].get('recipe') or not (run / st[-1]['recipe']).is_file():
        return None
    found = re.findall(r'(?:outputs/validation/overridden_v\d+/)?derived/static/street_specs_v\d+\.json', (run / st[-1]['recipe']).read_text())
    path = next((f for f in found if f.startswith('outputs/')), found[0] if found else None)
    return Support(json.loads((run / path).read_text()), run) if path and (run / path).is_file() else None


def curb_shift(sup, v):
    """The smallest across-street shift that puts a parked vehicle's annotated box on the road (Support's surfaces)."""
    import numpy as np
    pose = v['poses'][len(v['poses']) // 2]
    L, W = v['dimensions_lwh_m'][:2]
    f, l = np.array([math.cos(pose['yaw']), math.sin(pose['yaw'])]), np.array([-math.sin(pose['yaw']), math.cos(pose['yaw'])])
    pts = [np.array(pose['location'][:2]) + f * a * L / 2 + l * b * W / 2
           for a in np.linspace(-.95, .95, 9) for b in np.linspace(-.95, .95, 5)]
    lat = np.array(sup.lateral, float)
    road = lambda d: [sup.at(*(q + lat * d))['surface'] == 'Metric_ground_and_road' for q in pts]  # noqa: E731
    best = next((float(d) for d in sorted(np.arange(-1.5, 1.501, .02), key=abs) if all(road(d))), None)
    return {'box_on_road_share': round(sum(road(0)) / len(pts), 2), 'shift_t_m': None if best is None else round(best, 2),
            'shift_xy_m': None if best is None else [round(float(lat[0] * best), 3), round(float(lat[1] * best), 3)]}


def contact_problems(sa, rows, static_of, curb=None):
    """Per vehicle that fails a contact check: its pattern, numbers and the usual fix. `rows` is contact_rows_<tag>.json.
    `curb(name)` (parked_support) gives a parked vehicle's curb shift; then straddling vehicles get their own
    pattern."""
    from toolkit.support_fit import straddles_curb
    overall = sa['ground_contact_overall']
    times = rows['times'] if rows else []
    t0 = times[0] if times else 0
    lowest_fail = collections.Counter(f['object'] for f in overall.get('lowest_mesh_band_failures', []))
    out = []
    for r in sa['ground_contact']:
        name, n = r['object'], r['evaluated_timestamps']
        off, missing, low = r['off_surface_count'], r['missing_support_pose_count'], lowest_fail[name]
        if not (off or missing or low):
            continue
        surface = max(r['support_roots'], key=r['support_roots'].get) if r['support_roots'] else None
        gaps = rows['gaps'].get(name) if rows else None
        p = {'object': name, 'static': static_of.get(name), 'surface': surface, 'timestamps': n, 'off_surface': off,
             'missing_support': missing, 'lowest_band_failures': low, 'max_abs_gap_m': r['max_abs_gap_m'],
             'min_gap_m': r['min_gap_m'], 'max_gap_m': r['max_gap_m'], 'lowest_band_max_abs_gap_m': r['lowest_band_max_abs_gap_m']}
        if gaps and times:
            bad = [i for i, g in enumerate(gaps) if g is None or abs(g) > GAP_M]
            if bad:
                p['first_s'], p['last_s'] = _secs(times[bad[0]], t0), _secs(times[bad[-1]], t0)
        where = f'on {surface}' if surface else 'with no support surface'
        if missing:
            p['pattern'] = 'no_support'
            p['text'] = f'no surface under it at {missing} of {n} timestamps'
            p['fix'] = 'a hole in the ground or road under it, or it stands outside the modelled street: check the street and ground specs there'
        elif off:
            spread = (r['max_gap_m'] - r['min_gap_m']) if r['min_gap_m'] is not None else 0
            if spread < CONSTANT_SPREAD_M:
                g = r['min_gap_m']
                p['pattern'] = 'constant'
                p['text'] = (f'sits {abs(g):.3f} m {"above" if g > 0 else "below"} the surface {where} at '
                             f'{"all " if off == n else ""}{off} of {n} timestamps')
                p['fix'] = '`astra support-fit` (height from the built surface)'
            else:
                p['pattern'] = 'varying'
                span = f', {p["first_s"]}-{p["last_s"]} s' if 'first_s' in p else ''
                p['text'] = (f'gap changes along its path from {r["min_gap_m"]:+.2f} to {r["max_gap_m"]:+.2f} m {where}; '
                             f'{off} of {n} timestamps over {GAP_M:.2f} m{span}')
                p['fix'] = 'a slope or curb under its path: check the ground there; `astra support-fit` sets height and tilt per timestamp'
        else:
            p['pattern'] = 'lowest_band'
            p['text'] = (f'only the strict lowest-2 mm check fails: up to {r["lowest_band_max_abs_gap_m"]:.2f} m at {low} of {n} '
                         f'timestamps; the main contact is within {GAP_M:.2f} m {where}')
            p['fix'] = ('`astra support-fit` tilts a parked vehicle on one surface (pitch and roll); for a moving one it fits '
                        'tilt per timestamp' if curb else
                        'usually tilt on a slope or a curb (support-fit does not tilt static vehicles): check where its wheels stand')
        if curb and p['static'] and p['pattern'] in ('constant', 'lowest_band') and straddles_curb(r['support_roots'] or {}):
            c = curb(name)
            roots = ', '.join(f'{k} {v / sum(r["support_roots"].values()):.0%}' for k, v in r['support_roots'].items())
            p['pattern'], p['curb'] = 'curb_overlap', c
            p['text'] = (f'stands across a curb: its lower vertices land on {roots}; {p["text"]}'
                         + (f'; its annotated box is {c["box_on_road_share"]:.0%} on the road' if c else ''))
            p['fix'] = ('if its wheels stand on the road in the images, move it off the curb: '
                        + (f'shift {c["shift_t_m"]:+.2f} m across the street (an override of its position by '
                           f'{c["shift_xy_m"]} m)' if c and c['shift_t_m'] is not None else 'no shift within 1.5 m clears the curb')
                        + (' or, if the box is already on the road, its mesh is wider than the box: check the asset; '
                           if c and c['box_on_road_share'] == 1 else '; ')
                        + 'tilting it would lean it onto the curb, so support-fit does not')
        out.append(p)
    order = {'no_support': 0, 'varying': 1, 'constant': 2, 'curb_overlap': 3, 'lowest_band': 4}
    return sorted(out, key=lambda p: (order[p['pattern']], -(p['missing_support'] + p['off_surface'] + p['lowest_band_failures'])))


def footprint_problems(fp, t0):
    out = []
    for q in fp.get('pairs', []):
        out.append({'a': q['a'], 'b': q['b'], 'timestamps': q['timestamps'], 'max_overlap_m2': q['maximum_overlap_m2'],
                    'max_fraction': q['maximum_fraction'], 'first_s': _secs(q['first_timestamp_us'], t0),
                    'last_s': _secs(q['last_timestamp_us'], t0),
                    'text': (f'overlap up to {q["maximum_overlap_m2"]:.2f} m² ({q["maximum_fraction"]:.0%} of the smaller) at '
                             f'{q["timestamps"]} timestamps, {_secs(q["first_timestamp_us"], t0)}-{_secs(q["last_timestamp_us"], t0)} s'),
                    'fix': 'one of them is placed wrong or too large: check both against their annotations (for a moving one, its path)'})
    return sorted(out, key=lambda p: (-p['timestamps'], -p['max_overlap_m2']))


def _masks(run, item):
    import numpy as np
    from PIL import Image
    pred = np.asarray(Image.open(run / item['rendered_mask']).convert('L')) > 127
    ref = Image.open(run / item['source_mask_path'])
    ref = ref.getchannel('A') if ref.mode == 'RGBA' and ref.getchannel('A').getextrema()[0] < 255 else ref.convert('L')
    return pred, np.asarray(ref) > 127


def _centroid(m):
    import numpy as np
    ys, xs = np.nonzero(m)
    return (float(xs.mean()), float(ys.mean())) if len(xs) else None


def _offset(run, o):
    """(dx, dy) from the observed outline's centre to the rendered one's, and the observed outline's size, in pixels."""
    import numpy as np
    pred, obs = _masks(run, o)
    cp, co = _centroid(pred), _centroid(obs)
    ys, xs = np.nonzero(obs)
    return cp[0] - co[0], cp[1] - co[1], max(xs.max() - xs.min(), ys.max() - ys.min())


def _side(dx, dy):
    return ('right' if dx > 0 else 'left') if abs(dx) >= abs(dy) else ('below' if dy > 0 else 'above')


def outline_problems(run, om):
    out = []
    occl = feature_enabled('astra_occlusion', run)
    ask = (lambda name: f'; `astra occlusion --blend <scene> --audit <tag> --objects {name}` lists what hides it') if occl else (lambda name: '')
    for o in om['objects']:
        if o.get('status') != 'measured' or (o.get('iou') is not None and o['iou'] >= IOU_BELOW):
            continue
        pred, obs, inter = o.get('predicted_area_px', 0), o.get('observed_area_px', 0), o.get('intersection_px', 0)
        p = {'object': o['object_name'], 'category': o.get('category'), 'camera': o.get('camera'), 'frame': o.get('index'),
             'iou': o.get('iou'), 'rendered_px': pred, 'observed_px': obs, 'overlay': o.get('overlay')}
        if not pred:
            p['reason'], p['text'] = 'not_rendered', 'nothing rendered in that view: hidden behind another object, or outside the frame'
            p['fix'] = 'check what covers it in that view; if the observed mask is another object, check its identity' + ask(o['object_name'])
        elif not obs:
            p['reason'], p['text'], p['fix'] = 'no_observed', 'the observed mask is empty', 'check its outline job'
        else:
            try:
                dx, dy, size = _offset(run, o)
                p['offset_px'], dist = [round(dx), round(dy)], (dx * dx + dy * dy) ** .5
            except (OSError, TypeError, KeyError, ValueError):
                dist, size = None, None
            moved = f'{dist:.0f} px {_side(dx, dy)} of the observed one' if dist is not None else ''
            if not inter:
                p['reason'] = 'no_overlap'
                p['text'] = f'no overlap: its centre is {moved}' if moved else 'no overlap with the observed outline'
                p['fix'] = 'position or identity: compare its annotation with the source crop'
            elif pred > AREA_RATIO * obs or obs > AREA_RATIO * pred:
                big = pred > obs
                p['reason'] = 'too_large' if big else 'too_small'
                p['text'] = f'rendered at {pred / obs:.1f}x the observed area' if big else (f'rendered at {pred / obs:.0%} of the observed area'
                                                                                         if pred >= 0.01 * obs else 'rendered at under 1 % of the observed area')
                p['fix'] = ('size or distance: check its dimensions and mesh scale' + ('; or the observed mask shows only the visible part'
                                                                                        if big else '; or something covers it in the render' + ask(o['object_name'])))
            elif dist is not None and dist > 0.25 * size:
                p['reason'], p['text'] = 'shifted', f'overlaps, but its centre is {moved}'
                p['fix'] = 'position or identity (often the neighbouring vehicle): compare its annotation with the source crop'
            else:
                p['reason'], p['text'], p['fix'] = 'partial', 'partial overlap, centred', 'shape: see the review sheet'
        out.append(p)
    return sorted(out, key=lambda p: (p['iou'] if p['iou'] is not None else -1, -p['observed_px']))


def review_sheet(run, om, outlines, path, n):
    """The worst `n` outline problems as one captioned grid (4 columns of 320 x 240 tiles). Returns the tile count."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps
    by_name = {o['object_name']: o for o in om['objects']}
    tiles = []
    for p in outlines[:n]:
        item = by_name[p['object']]
        try:
            pred, obs = _masks(run, item)
            img = np.asarray(Image.open(run / 'data' / item['source_image']).convert('RGB')).copy()
        except (OSError, KeyError):
            continue
        both = pred | obs
        ys, xs = np.nonzero(both)
        if not len(xs):
            continue
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        w, h = max(x1 - x0, 64), max(y1 - y0, 48)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = max(w * 1.5, h * 1.5 * TILE[0] / TILE[1]), max(h * 1.5, w * 1.5 * TILE[1] / TILE[0])
        for m, color in ((obs, (40, 200, 90)), (pred, (230, 60, 200))):
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, color, 3)
        box = [int(max(0, cx - w / 2)), int(max(0, cy - h / 2)), int(min(img.shape[1], cx + w / 2)), int(min(img.shape[0], cy + h / 2))]
        crop = ImageOps.contain(Image.fromarray(img).crop(box), TILE)
        tile = Image.new('RGB', (TILE[0], TILE[1] + 34), (24, 26, 28))
        tile.paste(crop, ((TILE[0] - crop.width) // 2, (TILE[1] - crop.height) // 2))
        d = ImageDraw.Draw(tile)
        iou = 'n/a' if p['iou'] is None else f'{p["iou"]:.2f}'
        d.text((6, TILE[1] + 3), p['object'][:40], fill=(235, 235, 235))
        d.text((6, TILE[1] + 18), f'IoU {iou} · {p["reason"].replace("_", " ")} · {p["camera"]} {p["frame"]}', fill=(170, 175, 180))
        tiles.append(tile)
    if not tiles:
        return 0
    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * TILE[0], rows * (TILE[1] + 34)), (24, 26, 28))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * TILE[0], (i // cols) * (TILE[1] + 34)))
    with open(path, 'xb') as f:
        sheet.save(f, 'JPEG', quality=85)
    return len(tiles)


def _other_checks(val, tag, audit):
    """Failed material, camera and GLB checks, from the audit report or, if it is missing, from the part reports."""
    out = []
    res = (audit or {}).get('results', {})
    mat = res.get('material_roles') or _read(val / f'material_roles_{tag}.json')
    if mat and mat.get('passed') is False:
        n = lambda k: mat[k] if isinstance(mat[k], int) else len(mat[k])  # noqa: E731
        out.append({'check': 'materials', 'text': f'wrong tiles {n("wrong_tiled")}, missing tiles {n("missing_tiles")}, '
                    f'unlinked noise {n("unlinked_noise")}', 'fix': f'see material_roles_{tag}.json; the GPU checks did not run'})
    cam = res.get('cameras') or ((_read(val / f'camera_reprojection_{tag}.json') or {}).get('overall'))
    if cam and (cam.get('passed') is False or cam.get('passed_subpixel') is False):
        out.append({'check': 'cameras', 'text': f'camera error RMS {cam["rms_px"]:.4f} px, max {cam["max_px"]:.4f} px (target < 0.1)',
                    'fix': 'rebuild from an unchanged camera spec; never edit cameras'})
    vf = res.get('vehicle_fronts')  # a gate; the names in vehicle_fronts_<tag>.json
    if vf and vf.get('passed') is False:
        rep = _read(val / f'vehicle_fronts_{tag}.json') or {}
        out.append({'check': 'vehicle_fronts', 'text': f'{vf.get("unchecked")} of {vf.get("sam3d_vehicles")} SAM3D vehicles without front_sign: '
                    f'{", ".join(rep.get("unchecked", [])[:12])}' + (' ...' if len(rep.get('unchecked', [])) > 12 else ''),
                    'fix': f'look at their rows of the fronts sheet `{rep.get("sheet")}`; set front_sign on each (+1 as built, -1 turned '
                           'round) in the vehicle spec, run astra vehicle-mesh into a new version, rebuild (this check cannot be accepted)'})
    glb = res.get('glb_review')
    if glb and glb.get('passed') is False:
        out.append({'check': 'glb_review', 'text': f'GLB re-import failed (cameras {glb.get("camera_max_px")} px, images '
                    f'{glb.get("images")} of {glb.get("expected_images")})', 'fix': f'see glb_import_{tag}/review.json'})
    return out


def wheel_problems(wc):
    """Per vehicle with a floating or sunk wheel (wheel_contact_<tag>.json): which wheels, how far, how often."""
    s, out = wc['summary'], []
    for name, rows in wc['vehicles'].items():
        up = [r for r in rows if any(w['gap_m'] > s['float_limit_m'] for w in r['wheels'])]
        down = [r for r in rows if any(w['gap_m'] < -s['sink_limit_m'] for w in r['wheels'])]
        if not up and not down:
            continue
        worst = max((w for r in up or down for w in r['wheels']), key=lambda w: abs(w['gap_m']))
        corners = sorted({w['corner'] for r in up for w in r['wheels'] if w['gap_m'] > s['float_limit_m']} |
                         {w['corner'] for r in down for w in r['wheels'] if w['gap_m'] < -s['sink_limit_m']})
        out.append({'object': name, 'pattern': 'floating_wheels' if up else 'sunk_wheels', 'timestamps': len(rows),
                    'failing_timestamps': len(up) + len(down), 'worst_gap_m': worst['gap_m'], 'corners': corners,
                    'text': f'{", ".join(c.replace("_", " ") for c in corners)} {"above" if up else "into"} the surface by up '
                            f'to {abs(worst["gap_m"]):.3f} m at {len(up) + len(down)} of {len(rows)} timestamps',
                    'fix': '`astra support-fit` (fits height, pitch and roll to the four wheels, '
                           f'{abs(s["target_m"]) * 100:.1f} cm into the surface)'})
    return sorted(out, key=lambda p: -abs(p['worst_gap_m']))


def object_problems(oc):
    """Per street object off its surface (object_contact_<tag>.json; feature object_contact)."""
    fix = {'street': '`astra support-fit --street <its street spec> --street-out <new version>` (sets support_offset_m)',
           'composite': '`astra support-fit --composites <its composites file> --composites-out <new version>` (moves base_z)'}
    out = []
    for r in oc['objects']:
        if r['state'] not in ('floating', 'sunk'):
            continue
        out.append({'object': r['object'], 'source': r['source'], 'pattern': r['state'], 'worst_gap_m': r['gap_m'],
                    'text': f'its deepest point {abs(r["gap_m"]):.3f} m {"above" if r["gap_m"] > 0 else "below"} '
                            f'{r.get("surface")}',
                    'fix': fix.get(r['source'], 'raise or lower it in the spec that makes it, so it rests on the surface')})
    return sorted(out, key=lambda p: -abs(p['worst_gap_m']))


def sidewalk_problems(sc):
    """Per stretch of sidewalk_check_<tag>.json: where, which way, and the photos that see it."""
    out = []
    for x in sc['stretches']:
        missing = x['kind'] == 'missing_raised'
        out.append(dict(x, text=f's {x["s"][0]:g} to {x["s"][1]:g} m, t {x["t"][0]:g} to {x["t"][1]:g} m ({x["area_m2"]:g} m²): '
                                + ('the photos show raised ground (a sidewalk or median), the scene has road' if missing else
                                   'the photos show road, the scene has raised ground')
                                + (f'; look at {", ".join(x["look_at"])}' if x['look_at'] else ''),
                        fix='add or extend the sidewalk or median there, from the sidewalk outlines' if missing else
                            'end, narrow or move that raised strip, from the sidewalk outlines'))
    return out


def building_problems(bu):
    """Photo building regions not built (flagged ones), and blocks standing where the photos show none."""
    out = []
    for m in [m for m in bu['missing'] if m.get('flagged')][:12]:
        x, y, w, h = m['bbox']
        depth = f', LiDAR at {m["lidar_depth_m"]:.0f} m' if m['lidar_depth_m'] is not None else ''
        out.append({'kind': 'missing', 'camera': m['camera'], 'index': m['index'],
                    'text': f'{m["camera"]} frame {m["index"]}: the photo shows a building with nothing built at x {x}-{x + w}, '
                            f'y {y}-{y + h} ({m["share_of_view"]:.0%} of the view{depth})',
                    'fix': 'add the building (its spec, or far context for the skyline) where the photo shows it'})
    for b in bu['buildings']:
        if not b.get('flagged'):
            continue
        why = []
        if b['sky_or_road_views']:
            why.append('on sky or road in ' + ', '.join(f'{c} {i}' for c, i, _ in b['sky_or_road_views'][:4]))
        if b['below_views']:
            why.append('reaches below the photos\' buildings (into the street) in ' + ', '.join(f'{c} {i}' for c, i, _ in b['below_views'][:4]))
        out.append({'kind': 'misplaced', 'building_id': b['building_id'],
                    'text': f'`{b["building_id"]}` stands where the photos show no building: {"; ".join(why)} (median IoU {b["median_iou"]:.2f})',
                    'fix': 'move it back or lower its base, cut it, or build what stands in front of it'})
    return out


def lidar_object_problems(lo):
    """Static LiDAR clusters the built scene does not explain, biggest first (lidar_objects)."""
    out = []
    for c in [c for c in lo['clusters'] if c.get('reported')][:20]:
        out.append({'kind': 'lidar_object', 'id': c['id'],
                    'text': f'`{c["id"]}` {c["kind"]} at ({c["xy"][0]}, {c["xy"][1]}), {c["length_m"]} x {c["width_m"]} m, {c["height_m"]} m '
                            f'high ({c["points"]} LiDAR points): nothing built there',
                    'fix': 'look at it on the review sheet; build what the photos show (a meter, a sign, a hydrant, a bin, a railing, a car), '
                           'or leave it if it is clutter'})
    return out


def tree_problems(tr):
    """Trees the photos show and the scene lacks (near ones), and built trees off their photo trees."""
    out = []
    for m in [m for m in tr['missing'] if m.get('flagged')][:10]:
        x, y, w, h = m['bbox']
        out.append({'kind': 'missing', 'text': f'{m["camera"]} frame {m["index"]}: the photo shows a tree with none built at x '
                                               f'{x}-{x + w}, y {y}-{y + h} ({m["share_of_view"]:.1%} of the view, LiDAR at '
                                               f'{m["lidar_depth_m"]:.0f} m)',
                    'fix': 'add it: `astra trees` lists its crown if the LiDAR has one, else place it from the photos'})
    fixes = {'shifted': 'move its crown (crown_xy, from astra trees) by the shift', 'too wide': 'narrow its crown (radius, '
             'crown_profile)', 'too narrow': 'widen its crown', 'too tall': 'lower its height (the LiDAR crown top)',
             'too short': 'raise its height', 'extra': 'remove it, or check it against astra trees\' crowns'}
    for t in sorted([t for t in tr['trees'] if t['flags']], key=lambda t: (t['median_iou'] is None, t['median_iou'] or 0))[:12]:
        bits = []
        if t['shift_m'] is not None and 'shifted' in t['flags']:
            bits.append(f'shifted {t["shift_m"]:+.1f} m across the view')
        if t['width_ratio'] is not None and ({'too wide', 'too narrow'} & set(t['flags'])):
            bits.append(f'{t["width_ratio"]:.2f} times as wide')
        if t['height_ratio'] is not None and ({'too tall', 'too short'} & set(t['flags'])):
            bits.append(f'{t["height_ratio"]:.2f} times as tall')
        if 'extra' in t['flags']:
            bits.append(f'only {t["median_on_trees"]:.0%} of it on the photos\' trees')
        out.append({'kind': 'tree', 'tree_id': t['tree_id'],
                    'text': f'`{t["tree_id"]}` ({", ".join(t["flags"])}): {"; ".join(bits)} against its photo trees in '
                            f'{t["views"]} views (median IoU {t["median_iou"] if t["median_iou"] is not None else "-"}, worst '
                            f'{t["worst"]})', 'fix': '; '.join(fixes[f] for f in t['flags'])})
    return out


def alignment_problems(al):
    """Vehicles whose own masks they miss in most of their photos (toolkit.vehicle_alignment), worst first."""
    import numpy as np
    from toolkit.vehicle_alignment import OFF_IOU, OFF_PX
    out = []
    for name, fr in al['vehicles'].items():
        if not fr:
            continue
        iou = float(np.median([f['iou'] for f in fr]))
        bottom = float(np.median([f['bottom_px'] for f in fr]))
        across = float(np.median([f['dx_px'] for f in fr]))
        if iou < OFF_IOU or abs(bottom) > OFF_PX:
            worst = min(fr, key=lambda f: f['iou'])
            out.append({'object': name, 'iou': round(iou, 3), 'photos': len(fr),
                        'text': f'median IoU {iou:.2f} over {len(fr)} photos, bottom edge {bottom:+.0f} px, across {across:+.0f} px '
                                f'(worst {worst["camera"]} frame {worst["index"]}, IoU {worst["iou"]:.2f})',
                        'fix': 'astra vehicle-fit and astra align on the vehicle spec, then rebuild'})
    return sorted(out, key=lambda p: p['iou'])


def problems(run_dir, tag, max_outlines=12, log=None):
    run = pathlib.Path(run_dir).resolve()
    val = run / 'outputs' / 'validation'
    log = log or RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    names = {k: val / f'audit_{tag}_{k}' for k in ('problems.md', 'problems.json', 'review.jpg')}
    if not enabled(run):
        raise ProblemsError(f'`astra problems` is not part of this trial\'s toolkit version ({FEATURE} is off)')
    if any(p.exists() for p in names.values()):
        raise ProblemsError(f'{names["problems.md"].name} exists; problem lists never overwrite')
    audit = _read(val / f'audit_{tag}.json')
    sa, rows = _read(val / f'scene_audit_{tag}.json'), _read(val / f'contact_rows_{tag}.json')
    fp, om = _read(val / f'footprint_overlap_audit_{tag}.json'), _read(val / f'outline_metrics_{tag}.json')
    if not any([audit, sa, fp, om, (val / f'material_roles_{tag}.json').is_file()]):
        raise ProblemsError(f'no reports of audit {tag} in {val}')
    spec = _read(run / fp['spec']) if fp and fp.get('spec') else None
    static_of = {v['object_name']: v.get('static') for v in spec['vehicles']} if spec else {}
    t0 = rows['times'][0] if rows and rows.get('times') else 0
    curb = None
    if spec and feature_enabled('parked_support', run):
        sup, by_name = _street_support(run, tag), {v['object_name']: v for v in spec['vehicles']}
        curb = (lambda name: curb_shift(sup, by_name[name]) if sup and name in by_name else None) if sup else (lambda name: None)
    contact = contact_problems(sa, rows, static_of, curb) if sa else None
    wc = _read(val / f'wheel_contact_{tag}.json')
    wheels = wheel_problems(wc) if wc else None
    oc = _read(val / f'object_contact_{tag}.json')
    street_objects = object_problems(oc) if oc else None
    sc = _read(val / f'sidewalk_check_{tag}.json')
    walks = sidewalk_problems(sc) if sc else None
    feet = footprint_problems(fp, t0) if fp else None
    outlines = outline_problems(run, om) if om else None
    al = _read(val / f'alignment_{tag}.json')  # frame_alignment: every vehicle in many photos
    aligned = alignment_problems(al) if al else None
    bu = _read(val / f'buildings_{tag}.json')  # building_audit: every building against the photos
    blds = building_problems(bu) if bu else None
    tr = _read(val / f'trees_{tag}.json')  # tree_check: every tree against the photos
    tps = tree_problems(tr) if tr else None
    sp = _read(val / f'sidewalk_photos_{tag}.json')  # sidewalk_photo_check: strips against the photos
    lw = _read(val / f'lidar_walls_{tag}.json')  # lidar_fronts: buildings on their LiDAR walls
    lo = _read(val / f'lidar_objects_{tag}.json')  # lidar_objects: clusters nothing built explains
    los = lidar_object_problems(lo) if lo else None
    vg = _read(val / f'vegetation_{tag}.json')  # vegetation_refit: vegetation against the photos
    other = _other_checks(val, tag, audit)
    missing = [k for k, v in [('contact', sa), ('footprints', fp), ('outlines', om)] if v is None]
    state = ('did not finish' if audit is None else f'stopped ({audit["stopped"]})' if audit.get('stopped')
             else 'PASS' if audit['passed'] else 'FAIL')
    tiles = review_sheet(run, om, outlines, names['review.jpg'], max_outlines) if outlines else 0
    report = {'producer': PRODUCER, 'audit': tag, 'state': state, 'missing_reports': missing, 'contact': contact,
              **({'wheels': wheels} if wheels is not None else {}),
              **({'objects': street_objects, 'objects_unsupported': [r['object'] for r in oc['objects']
                                                                     if r['state'] == 'unsupported']}
                 if street_objects is not None else {}),
              **({'sidewalks': walks, 'sidewalk_view': sc['top_view'], 'sidewalk_agreeing_share': sc['summary']['agreeing_share']}
                 if walks is not None else {}),
              'footprints': feet, 'outlines': outlines, **({'alignment': aligned, 'alignment_summary': al['summary'],
                                                            'alignment_sheet': al.get('review_sheet')} if aligned is not None else {}),
              **({'buildings': blds, 'buildings_summary': bu['summary']} if blds is not None else {}),
              **({'trees': tps, 'trees_summary': tr['summary'], 'trees_sheet': tr.get('review_sheet')} if tps is not None else {}),
              **({'sidewalk_photos': sp['stretches'], 'sidewalk_photos_summary': sp['summary']} if sp else {}),
              **({'lidar_walls': lw['problems'], 'lidar_walls_summary': lw['summary']} if lw else {}),
              **({'lidar_objects': los, 'lidar_objects_summary': lo['summary'], 'lidar_objects_sheet': lo.get('review_sheet')}
                 if los is not None else {}),
              **({'vegetation': [r for r in vg['objects'] if r['flags']], 'vegetation_summary': vg['summary'], 'vegetation_sheet': vg.get('review_sheet')} if vg else {}),
              'other': other, 'review_sheet': names['review.jpg'].name if tiles else None,
              'review_tiles': tiles, 'outline_mean_iou': om['overall']['mean_iou'] if om else None,
              'outlines_measured': om['overall']['measured_objects'] if om else None,
              'outlines_unmeasured': om['overall']['unmeasured_objects'] if om else None}
    write_new_json(names['problems.json'], report)
    names['problems.md'].open('x').write(_markdown(report))
    n = sum(len(report.get(k) or []) for k in ('contact', 'wheels', 'objects', 'footprints', 'outlines', 'other'))
    log('audit', 'problems', audit=tag, state=state, problems=n, contact=len(contact or []), footprints=len(feet or []),
        outlines=len(outlines or []), other=len(other), review_tiles=tiles)
    return {'problems_md': str(names['problems.md'].relative_to(run)), 'problems': n, 'review_tiles': tiles, 'state': state}


def _markdown(r):
    n = sum(len(r.get(k) or []) for k in ('contact', 'wheels', 'objects', 'footprints', 'other'))
    L = [f'# Audit {r["audit"]}: {r["state"]} · {n} problems in pass/fail checks · {len(r["outlines"] or [])} outlines to review', '']
    if r['missing_reports']:
        L += [f'The audit did not write these reports: {", ".join(r["missing_reports"])}. The list covers the rest.', '']
    if r['other']:
        L += ['## Other checks', ''] + [f'- **{o["check"]}**: {o["text"]}. Fix: {o["fix"]}.' for o in r['other']] + ['']
    if r['contact'] is not None:
        L += [f'## Contact: {len(r["contact"])} vehicles (gaps over {GAP_M:.2f} m)', '']
        for p in r['contact']:
            kind = {True: 'static', False: 'moving'}.get(p['static'], 'vehicle')
            L.append(f'- `{p["object"]}` ({kind}, {p["pattern"].replace("_", " ")}): {p["text"]}. Fix: {p["fix"]}.')
        L += ([] if r['contact'] else ['None.']) + ['']
    if r.get('wheels') is not None:
        L += [f'## Wheels: {len(r["wheels"])} vehicles (a wheel over 2 cm above or 5 cm into the surface)', '']
        L += [f'- `{p["object"]}` ({p["pattern"].replace("_", " ")}): {p["text"]}. Fix: {p["fix"]}.' for p in r['wheels']] or ['None.']
        L.append('')
    if r.get('objects') is not None:
        L += [f'## Street objects: {len(r["objects"])} off the surface under them (over {GAP_M:.2f} m above or below)', '']
        L += [f'- `{p["object"]}` ({p["source"]}, {p["pattern"]}): {p["text"]}. Fix: {p["fix"]}.' for p in r['objects']] or ['None.']
        if r.get('objects_unsupported'):
            L.append(f'- No surface under (reported, not failed): {", ".join(f"`{o}`" for o in r["objects_unsupported"])}.')
        L.append('')
    if r.get('sidewalks') is not None:
        L += [f'## Sidewalks: {len(r["sidewalks"])} stretches where the scene\'s raised ground differs from the photos '
              f'(reported; {r["sidewalk_agreeing_share"]:.0%} of the compared ground agrees; top view '
              f'`outputs/validation/{r["sidewalk_view"]}`: red raised in the photos only, blue in the scene only)', '']
        L += [f'- {p["text"]}. Fix: {p["fix"]}.' for p in r['sidewalks']] or ['None.']
        L.append('')
    if r['footprints'] is not None:
        L += [f'## Footprints: {len(r["footprints"])} overlapping pairs', '']
        L += [f'- `{p["a"]}` and `{p["b"]}`: {p["text"]}. Fix: {p["fix"]}.' for p in r['footprints']] or ['None.']
        L.append('')
    if r.get('buildings') is not None:
        s = r['buildings_summary']
        L += [f'## Buildings: {len(r["buildings"])} to look at (reported; {s["buildings_seen"]} buildings in {s["views"]} views, median '
              f'IoU {s["median_building_iou"]}, photo share {s["median_photo_share"]})', '']
        L += [f'- {p["text"]}. Fix: {p["fix"]}.' for p in r['buildings']] or ['None.']
        L.append('')
    if r.get('lidar_walls') is not None:
        s = r['lidar_walls_summary']
        L += [f'## LiDAR walls: {len(r["lidar_walls"])} to fix (reported; {s["in_openings"]} buildings in openings, '
              f'{s["past_their_front"]} past their LiDAR front, {s["bare_front_m"]:g} m of LiDAR front with no building)', '']
        L += [f'- {p["text"]}. Fix: {p["fix"]}.' for p in r['lidar_walls']] or ['None.']
        L.append('')
    if r.get('sidewalk_photos') is not None:
        s = r['sidewalk_photos_summary']
        L += [f'## Sidewalks against the photos: {len(r["sidewalk_photos"])} stretches where the photos show road (reported; '
              f'{s["confirmed_m"]:g} of {s["checked_m"]:g} m confirmed by the photos, {s["unseen_m"]:g} m unseen)', '']
        L += [f'- {p["text"]}. Fix: {p["fix"]}.' for p in r['sidewalk_photos']] or ['None.']
        L.append('')
    if r.get('lidar_objects') is not None:
        s = r['lidar_objects_summary']
        sheet = f'; sheet `outputs/validation/{r["lidar_objects_sheet"]}`' if r.get('lidar_objects_sheet') else ''
        L += [f'## LiDAR objects: {s["unexplained"]} clusters nothing built explains (reported; {s["clusters"]} clusters, '
              f'{s["unexplained_by_kind"]}{sheet})', '']
        L += [f'- {p["text"]}. Fix: {p["fix"]}.' for p in r['lidar_objects']] or ['None.']
    if r.get('vegetation') is not None:
        s = r['vegetation_summary']
        L += [f'## Vegetation: {len(r["vegetation"])} hedges, shrubs or grass areas to look at (reported; {s.get("seen", 0)} of '
              f'{s["objects"]} seen in the photos, view IoU against the photos\' hedges, bushes and grass {s.get("mean_view_iou")}; sheet '
              f'`outputs/validation/{r["vegetation_sheet"]}`: green built and seen, red built only, blue seen only)', '']
        for p in r['vegetation']:
            bits = []
            if p.get('width_ratio'):
                bits.append(f'{p["width_ratio"]:.2f} times as wide and {p["height_ratio"]:.2f} times as tall as its photo masks (worst {p["worst"]})')
            if 'on the street' in p['flags']:
                bits.append(f'{p["street_share"]:.0%} of its ground footprint on the road or paved sidewalk')
            L.append(f'- `{p["id"]}` ({p["kind"]}; {", ".join(p["flags"])}): {"; ".join(bits) or "see the sheet"}. Fix: look at the photos, '
                     f'then `astra vegetation --run <project> --refit {p["id"]} --spec <street spec> --out derived/static/vegetation_vNNN.json '
                     f'{p["refit"]}` (`--as hedge|shrub`, `--raise`, `--keep-off sidewalk`: what the photos show), put it in the street spec, rebuild.')
        if not r['vegetation']:
            L.append('None.')
        L.append('')
    if r.get('trees') is not None:
        s = r['trees_summary']
        L += [f'## Trees: {len(r["trees"])} to look at (reported; {s["trees_seen"]} trees in {s["views"]} views, view IoU against the '
              f'photos\' trees {s["mean_view_iou"]}, {s["missing_near"]} photo trees within 40 m not built; sheet '
              f'`outputs/validation/{r["trees_sheet"]}`: green built and seen, red built only, blue seen only)', '']
        L += [f'- {p["text"]}. Fix: {p["fix"]}.' for p in r['trees']] or ['None.']
        L.append('')
    if r.get('alignment') is not None:
        s = r['alignment_summary']
        L += [f'## Alignment over many photos: {len(r["alignment"])} vehicles off (reported; median IoU {s["median_iou"]} over '
              f'{s["frames"]} photos of {s["measured_vehicles"]} vehicles, own masks only)', '']
        L += [f'- `{p["object"]}`: {p["text"]}. Fix: {p["fix"]}.' for p in r['alignment']] or ['None.']
        L.append('')
    if r['outlines'] is not None:
        mean = 'n/a' if r['outline_mean_iou'] is None else f'{r["outline_mean_iou"]:.3f}'
        L += [f'## Outlines: {len(r["outlines"])} of {r["outlines_measured"]} measured below IoU {IOU_BELOW:.2f} (mean {mean}; '
              f'{r["outlines_unmeasured"]} without an observed outline)', '',
              'Outlines are reported, not pass/fail: fix what is clearly wrong (a hidden, shifted or missized object).', '']
        if r['review_sheet']:
            L += [f'The worst {r["review_tiles"]} in one sheet: `outputs/validation/{r["review_sheet"]}` (green observed, magenta rendered).', '']
        for p in r['outlines'][:LIST_OUTLINES]:
            iou = 'n/a' if p['iou'] is None else f'{p["iou"]:.2f}'
            L.append(f'- `{p["object"]}` IoU {iou}, {p["camera"]} frame {p["frame"]} ({p["reason"].replace("_", " ")}): {p["text"]}. '
                     f'Fix: {p["fix"]}.')
        if len(r['outlines']) > LIST_OUTLINES:
            L.append(f'- … {len(r["outlines"]) - LIST_OUTLINES} more in the JSON.')
        L += ([] if r['outlines'] else ['None.']) + ['']
    L.append(f'Details: `outputs/validation/audit_{r["audit"]}_problems.json` and the audit reports it names.')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description='An audit\'s results as a short list of what to fix, worst first, plus a review sheet')
    ap.add_argument('--run', required=True)
    ap.add_argument('--audit', required=True, help='audit tag (also an audit that stopped early)')
    ap.add_argument('--max-outlines', type=int, default=12, help='outline problems in the review sheet')
    a = ap.parse_args()
    require_project(a.run)
    try:
        print(json.dumps(problems(a.run, a.audit, a.max_outlines), indent=2))
    except ProblemsError as e:
        sys.exit(f'astra problems: {e}')


if __name__ == '__main__':
    main()
