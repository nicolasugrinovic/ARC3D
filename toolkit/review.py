"""review: the agent reviews each stage's output before the build (feature stage_review).

    python -m toolkit.review --run RUN_DIR --file derived/buildings/far_context_v001.json --verdict accept --reason "..."
    python -m toolkit.review --run RUN_DIR --file derived/static/bridge_v001.json --verdict correct \
                             --corrected-by derived/static/bridge_v002.json --reason "..."

Flags: far context, the bridge and the sun check their own values against the scene's own data with general limits
(LIMITS; set on a nuScenes scene) and write them as `flags` in their JSON: [{id, flag, level
(check | info), value, limit, message}]; their sheets mark them. A `check` flag is where a reviewer should look first.
Review: after each of those tools, read its flags and look at its sheet (the photo with the result drawn on it); then
accept the file, or correct it with the tool's own options, never values typed in by eye:
    astra skyline --run P --from <far_context json> --drop far_13 far_14 [--near far_20] --out <new version>
    astra bridge --run P --from <bridge json> --remeasure rail_03 [--no-build rail_09] --out <new version>
    astra sun --run P --from <sun json> --assume-default --out <new version>
and review the corrected file in turn. Each review is derived/reviews/<file stem>.json: the file and its sha256, the
verdict, the reason, the flags it had, and the file that corrects it. With the feature on, astra build and specs check
refuse a recipe whose far_context, bridge or sun file has no `accept` review of exactly that content.
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import sys

import numpy as np

from toolkit.runtime import RunLog, feature_enabled, require_project

PRODUCER = 'toolkit.review'
FEATURE = 'stage_review'
STAGES = ('far_context', 'bridge', 'sun')
LIMITS = {'base_step_m': 0.15, 'spread_m': 0.15, 'lidar_behind_ratio': 2.0, 'over_near_share': 0.3, 'tall_assumed_m': 150.0,
          'top_range_m': (0.9, 1.6), 'min_mcc': 0.35, 'on_sky_share': 0.1}


class ReviewError(RuntimeError):
    pass


def _flag(id_, flag, value, limit, message, level='check'):
    return {'id': id_, 'flag': flag, 'level': level, 'value': value, 'limit': limit, 'message': message}


def flags_far(run, report):
    """Far context's flags: a block mostly over a building the LiDAR puts nearer than far context's 60 m (a near
    building taken for far), a block whose LiDAR returns lie mostly far behind its nearest surface (glass, or a nearer
    thing in front), blocks of assumed range (tall ones to check), near buildings the build misses (info), check views
    with blocks on sky."""
    from toolkit import far_context as fc, photo_stats as ps
    from toolkit.look import Frames
    from toolkit.sidewalks import Ground
    run = pathlib.Path(run)
    out = []
    frames = Frames(run)
    points = np.load(run / 'derived/geometry/static_fused_v001.npz')['points']
    ground = Ground(run)
    steps = {(c, f['index']): s for c, f, s in ps.keyframes(run)}
    views = {}
    for b in report.get('blocks', []):
        src = b['distance_source']
        if src.startswith('assumed'):
            tall = b['height_m'] > LIMITS['tall_assumed_m']
            out.append(_flag(b['id'], 'tall_assumed' if tall else 'assumed_range', b['height_m'] if tall else b['distance_m'],
                             LIMITS['tall_assumed_m'] if tall else None,
                             f'{b["id"]}: range assumed ({b["distance_m"]:g} m)' + (f', {b["height_m"]:g} m tall' if tall else ''),
                             'check' if tall else 'info'))
        if b.get('kind') == 'pier':
            continue
        cam, idx = b['view'].split('/')
        f = frames.frames[(cam, int(idx))]
        shape, px = fc._grid(f)
        if b['view'] not in views:
            lidar = fc.lidar_cells(f, points, shape)
            nb = fc.near_instances(run, f, steps[(cam, int(idx))], shape, px, lidar, ground, np.ones(shape, bool), []) \
                if (cam, int(idx)) in steps else np.zeros(shape, bool)
            views[b['view']] = (lidar, nb)
        (p, flat), nb = views[b['view']]
        cov = fc.coverage(f, [b], shape)
        share = float((cov & nb).sum() / max(cov.sum(), 1))
        if share >= LIMITS['over_near_share']:
            out.append(_flag(b['id'], 'over_near_building', round(share, 2), LIMITS['over_near_share'],
                             f'{b["id"]} ({b["distance_m"]:g} m): {share:.0%} of it covers a building the LiDAR puts under '
                             f'{fc.MIN_FAR_M:g} m: a near building taken for far?'))
        sel = np.isin(flat, np.flatnonzero(cov))
        if src.startswith('lidar') and sel.sum() >= fc.MIN_POINTS:
            r = np.linalg.norm(p[sel, :2] - fc._centre(f)[:2], axis=1)
            ratio = float(np.median(r) / max(fc.nearest_surface(r), 1e-3))
            if ratio >= LIMITS['lidar_behind_ratio']:
                out.append(_flag(b['id'], 'lidar_behind', round(ratio, 2), LIMITS['lidar_behind_ratio'],
                                 f'{b["id"]}: its LiDAR returns lie mostly behind its nearest surface (median {np.median(r):.0f} m '
                                 f'against {fc.nearest_surface(r):.0f} m): glass, or a nearer thing in front?'))
    for n in report.get('near', []):
        if n.get('instance'):
            out.append(_flag(n['view'], 'near_building', n['distance_m'], fc.MIN_FAR_M,
                             f'{n["view"]}: building {n["instance"]} {n["distance_m"]:g} m away is not built (build it)', 'info'))
    for c in report.get('check', []):
        if c['on_sky_share'] > LIMITS['on_sky_share']:
            out.append(_flag(f'{c["camera"]}/{c["frame"]:03d}', 'on_sky', c['on_sky_share'], LIMITS['on_sky_share'],
                             f'{c["camera"]}/{c["frame"]:03d}: {c["on_sky_share"]:.0%} of the blocks there land on sky'))
    return out


def flags_bridge(report):
    """The bridge's flags: steps in a line's base, a barrier whose returns spread like two structures without parts,
    tops outside a railing's range."""
    out = []
    for ln in report.get('lines', []):
        if not ln.get('build'):
            continue
        base = np.array(ln['base_z'])
        if len(base) > 1:
            step = float(np.abs(np.diff(base)).max())
            if step > LIMITS['base_step_m']:
                k = int(np.abs(np.diff(base)).argmax())
                out.append(_flag(ln['id'], 'base_step', round(step, 3), LIMITS['base_step_m'],
                                 f'{ln["id"]}: its base jumps {step:.2f} m between vertices {k} and {k + 1} of {len(base)}'))
        if ln['kind'] == 'bridge_barrier' and ln['rms_m'] > LIMITS['spread_m'] and not ln.get('parts'):
            out.append(_flag(ln['id'], 'two_structures', ln['rms_m'], LIMITS['spread_m'],
                             f'{ln["id"]}: returns spread {ln["rms_m"]:.2f} m across it: maybe two structures in one line'))
        top = (ln.get('build_heights') or {}).get('top_m')
        lo, hi = LIMITS['top_range_m']
        if top is not None and not lo <= top <= hi:
            out.append(_flag(ln['id'], 'top_range', top, [lo, hi], f'{ln["id"]}: top {top} m outside {lo}-{hi} m'))
    return out


def flags_sun(report):
    """The sun's flags: a direction assumed, a weak shadow fit, an overcast photo set (informative); with the log's sun,
    the image fit far from it."""
    out = []
    info = report.get('image_sun') or {}
    if report.get('direction_source') == 'assumed':
        out.append(_flag('sun', 'assumed_direction', None, None, f'direction assumed: {info.get("reason")}'))
    mcc = info.get('mcc')
    lv = report.get('log_vs_images') or {}
    if report.get('direction_source') == 'log':  # the log's sun, the image fit its check
        if lv.get('image_determined') and lv.get('angle_deg') is not None and lv['angle_deg'] > lv.get('disagree_limit_deg', 25.0):
            out.append(_flag('sun', 'log_images_disagree', lv['angle_deg'], lv.get('disagree_limit_deg', 25.0),
                             f'the photos put the sun {lv["angle_deg"]} degrees from the log\'s place and time: check the '
                             f'shadows on the sheet (the log\'s time zone, the scene\'s north) or use --source images'))
    elif info.get('source') == 'shadows' and mcc is not None and mcc < LIMITS['min_mcc']:
        out.append(_flag('sun', 'weak_shadows', mcc, LIMITS['min_mcc'], f'the shadow fit is weak (agreement {mcc})'))
    r = (report.get('shadow_contrast') or {}).get('lit_over_shadow_median')
    if r is not None and r < 1.3:
        out.append(_flag('sun', 'overcast', r, 1.3, f'lit road only {r}x its shadows: a soft sun, its direction matters little', 'info'))
    return out


# ---------- review tiles: one item over one photo ----------

def _font(size=26):
    from PIL import ImageFont
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', size)
    except OSError:
        return ImageFont.load_default()


def _label(d, xy, text, colour):
    """A readable label (dark box, large type) at xy on a full-resolution photo."""
    font = _font()
    x, y = max(xy[0], 0), max(xy[1], 0)
    box = d.textbbox((x, y), text, font=font)
    d.rectangle([box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3], fill=(0, 0, 0, 180))
    d.text((x, y), text, fill=colour, font=font)


def _photo(run, f):
    from PIL import Image
    return Image.open(pathlib.Path(run) / 'data' / f['filename']).convert('RGB')


def far_tile(run, report, view, flags=(), width=1000):
    """One view of far context: every block made there outlined (yellow; red with its flag when flagged), with id,
    range and its source."""
    from PIL import ImageDraw
    from toolkit.look import Frames
    cam, idx = view.split('/')
    f = Frames(pathlib.Path(run)).frames[(cam, int(idx))]
    img = _photo(run, f)
    d = ImageDraw.Draw(img, 'RGBA')
    flagged = {}
    for x in flags:
        flagged.setdefault(x['id'], []).append(x['flag'])
    for b in report['blocks']:
        q = np.array(b['outline_world']) @ f['R'].T + f['T']
        if (q[:, 2] < 0.5).any():
            continue
        uv = (q @ f['Kmat'].T)[:, :2] / (q @ f['Kmat'].T)[:, 2:3]
        if b['view'] != view:
            continue
        colour = (255, 40, 40, 255) if b['id'] in flagged else (255, 230, 0, 255)
        d.line([tuple(p) for p in uv] + [tuple(uv[0])], fill=colour, width=4)
        label = f'{b["id"]} {b["distance_m"]:.0f} m {b["distance_source"]}' + (f' [{", ".join(flagged[b["id"]])}]' if b['id'] in flagged else '')
        _label(d, (uv[:, 0].min() + 4, uv[:, 1].min() + 4), label, colour)
    return img.resize((width, round(width * img.size[1] / img.size[0])))


def bridge_tile(run, report, line_id, flags=(), view=None, width=1000):
    """One bridge line over the photo that sees it longest (or `view`): its foot cyan, its top yellow (red where
    flagged), labelled."""
    from PIL import ImageDraw
    from toolkit import bridge as br
    ln = next(x for x in report['lines'] if x['id'] == line_id)
    frames = br._frames(pathlib.Path(run))
    if not view:
        view = (((ln.get('style') or {}).get('views') or [{}])[0]).get('view', 'CAM_FRONT/000')
    cam, idx = view.split('/')
    f = frames.frames[(cam, int(idx))]
    img = _photo(run, f)
    d = ImageDraw.Draw(img, 'RGBA')
    poly, base = np.array(ln['polyline_xy']), np.array(ln['base_z'])
    top = (ln.get('build_heights') or {}).get('top_m', 1.1)
    bad = [x['flag'] for x in flags if x['id'] == line_id]
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    ss = np.linspace(0, cum[-1], 300)
    xy = np.c_[np.interp(ss, cum, poly[:, 0]), np.interp(ss, cum, poly[:, 1])]
    zb = np.interp(ss, cum, base)
    for z, colour in ((zb, (0, 230, 255, 255)), (zb + top, (255, 40, 40, 255) if bad else (255, 230, 0, 255))):
        q = np.c_[xy, z] @ f['R'].T + f['T']
        ok = q[:, 2] > 0.5
        uv = (q[ok] @ f['Kmat'].T)[:, :2] / (q[ok] @ f['Kmat'].T)[:, 2:3]
        if len(uv) > 1:
            d.line([tuple(p) for p in uv], fill=colour, width=4)
    label = f'{line_id} {ln["kind"]} top {top} m' + (f' [{", ".join(bad)}]' if bad else '')
    _label(d, (14, 14), label, (255, 255, 255, 255))
    return img.resize((width, round(width * img.size[1] / img.size[0])))


def sun_tile(run, report, flags=(), width=1000):
    """The sun's direction checked on a photo: from ground points 6-14 m ahead of the camera the shadow a 2 m post would
    cast (yellow; red when flagged), against the photo's own shadows."""
    from PIL import ImageDraw
    from toolkit.look import Frames
    from toolkit.sidewalks import Ground
    frames = Frames(pathlib.Path(run))
    to_sun = report.get('direction_to_sun_world')
    ground = Ground(pathlib.Path(run))
    tiles = []
    cams = [c for c in ('CAM_FRONT', 'CAM_BACK') if c in frames.order] or list(frames.order)[:2]
    for cam in cams:
        idx = min(k[1] for k in frames.frames if k[0] == cam)
        f = frames.frames[(cam, idx)]
        img = _photo(run, f)
        d = ImageDraw.Draw(img, 'RGBA')
        c = -f['R'].T @ f['T']
        fwd = f['R'][2][:2] / np.linalg.norm(f['R'][2][:2])
        side = np.array([-fwd[1], fwd[0]])
        colour = (255, 40, 40, 255) if flags else (255, 230, 0, 255)
        if to_sun and to_sun[2] > 0.02:
            sh = -np.array(to_sun[:2]) / to_sun[2] * 2.0  # the shadow of a 2 m post on flat ground
            for dist in (6.0, 10.0, 14.0):
                for lat in (-3.0, 0.0, 3.0):
                    p0 = c[:2] + fwd * dist + side * lat
                    z = float(ground.z(np.array([p0[0]]), np.array([p0[1]]))[0])
                    pts = np.array([[*p0, z], [*p0, z + 2.0], [*(p0 + sh), z]])
                    q = pts @ f['R'].T + f['T']
                    if (q[:, 2] < 0.5).any():
                        continue
                    uv = (q @ f['Kmat'].T)[:, :2] / (q @ f['Kmat'].T)[:, 2:3]
                    d.line([tuple(uv[0]), tuple(uv[1])], fill=(255, 255, 255, 200), width=2)
                    d.line([tuple(uv[0]), tuple(uv[2])], fill=colour, width=4)
        label = (f'sun az {report.get("solar_azimuth_deg")} el {report.get("solar_elevation_deg")} '
                 f'({report.get("direction_source", "place and time")})' + (f' [{", ".join(x["flag"] for x in flags)}]' if flags else ''))
        _label(d, (14, 14), label + f'  {cam}/{idx:03d}', (255, 255, 255, 255))
        tiles.append(img.resize((width, round(width * img.size[1] / img.size[0]))))
    from PIL import Image
    if not tiles:
        return None
    out = Image.new('RGB', (width, sum(t.size[1] for t in tiles)), 'black')
    y = 0
    for t in tiles:
        out.paste(t, (0, y))
        y += t.size[1]
    return out


def _mosaic(tiles, path, cols=2):
    from PIL import Image
    if not tiles:
        return None
    w = max(t.size[0] for t in tiles)
    h = max(t.size[1] for t in tiles)
    sheet = Image.new('RGB', (min(cols, len(tiles)) * w, ((len(tiles) + cols - 1) // cols) * h), 'black')
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * w, (i // cols) * h))
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=85)
    return path


def review_sheet(stage, run, report, path, max_tiles=4, width=800):
    """The compact sheet a reviewer looks at: the views or lines with `check` flags first (up to max_tiles), else
    the busiest ones; flagged items in red."""
    flags = [x for x in report.get('flags', [])]
    check = [x for x in flags if x['level'] == 'check']
    if stage == 'far_context':
        by_id = {b['id']: b['view'] for b in report['blocks']}
        views = []
        for x in check:
            v = by_id.get(x['id'], x['id'] if '/' in str(x['id']) else None)
            if v and v not in views and any(b['view'] == v for b in report['blocks']):
                views.append(v)
        busy = sorted({b['view'] for b in report['blocks']}, key=lambda v: -sum(b['view'] == v for b in report['blocks']))
        views += [v for v in busy if v not in views]
        tiles = [far_tile(run, report, v, flags, width) for v in views[:max_tiles]]
    elif stage == 'bridge':
        ids = list(dict.fromkeys([x['id'] for x in check] + [ln['id'] for ln in report['lines'] if ln.get('build')]))
        tiles = [bridge_tile(run, report, i, flags, width=width) for i in ids[:max_tiles]]
    else:
        tiles = [x for x in [sun_tile(run, report, check, width)] if x is not None]
    return _mosaic(tiles, path)


# ---------- records ----------

def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def record_path(run, rel):
    return pathlib.Path(run) / 'derived' / 'reviews' / (pathlib.Path(rel).stem + '.json')


def accepted(run, rel):
    """(True, '') if `rel` has an accept review of exactly its current content, else (False, why)."""
    p = record_path(run, rel)
    if not p.is_file():
        return False, f'{rel} has no review: look at its sheet and flags, then astra review --file {rel} --verdict accept|correct'
    r = json.loads(p.read_text())
    if r.get('sha256') != _sha(pathlib.Path(run) / rel):
        return False, f'{rel} changed since its review'
    if r.get('verdict') != 'accept':
        return False, f'{rel} was reviewed "correct" (by {r.get("corrected_by")}): name the corrected file, reviewed'
    return True, ''


def review(run_dir, rel, verdict, reason, corrected_by=None):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'review_start', file=rel, verdict=verdict)
    try:
        if not feature_enabled(FEATURE, run):
            raise ReviewError(f'`astra review` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        src = run / rel
        if not src.is_file():
            raise ReviewError(f'{rel} not found')
        if verdict not in ('accept', 'correct'):
            raise ReviewError('--verdict is accept or correct')
        if not reason or len(reason.strip()) < 8:
            raise ReviewError('--reason: say what you checked on the sheet and the flags (a sentence)')
        if verdict == 'correct':
            if not corrected_by or not (run / corrected_by).is_file():
                raise ReviewError('--corrected-by: the new file the tool made with its options (e.g. astra skyline --from '
                                  f'{rel} --drop ... --out <new version>)')
            made = json.loads((run / corrected_by).read_text())
            if made.get('corrected_from') != rel:
                raise ReviewError(f'{corrected_by} was not made from {rel} by the tool\'s options (its corrected_from is '
                                  f'{made.get("corrected_from")})')
        out = record_path(run, rel)
        if out.exists():
            raise ReviewError(f'{rel} is already reviewed ({out.relative_to(run)}); a corrected file gets its own review')
        data = json.loads(src.read_text())
        rec = {'producer': PRODUCER, 'file': rel, 'sha256': _sha(src), 'verdict': verdict, 'reason': reason.strip(),
               'corrected_by': corrected_by, 'flags': data.get('flags', []),
               'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1))
        log('specs', 'review_complete', file=rel, verdict=verdict, flags=len(rec['flags']), corrected_by=corrected_by)
        return rec
    except Exception as e:
        log('specs', 'review_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Review a stage output (far context, bridge, sun) before the build')
    ap.add_argument('--run', required=True)
    ap.add_argument('--file', required=True, help='e.g. derived/buildings/far_context_v001.json')
    ap.add_argument('--verdict', required=True, choices=['accept', 'correct'])
    ap.add_argument('--reason', required=True, help='what the sheet and the flags showed, one sentence')
    ap.add_argument('--corrected-by', help='with --verdict correct: the file the tool made with its options')
    a = ap.parse_args()
    require_project(a.run)
    try:
        rec = review(a.run, a.file, a.verdict, a.reason, a.corrected_by)
        print(f'{a.file}: {rec["verdict"]} ({len(rec["flags"])} flags) -> {record_path(".", a.file).relative_to(".")}'
              + (f'; now review {a.corrected_by}' if rec['corrected_by'] else ''))
    except ReviewError as e:
        sys.exit(f'astra review: {e}')


if __name__ == '__main__':
    main()
