"""photo-check: an opening or a building checked on the input frames, and the agent's verdict (feature photo_check).

    python -m toolkit.photo_check --run RUN_DIR --walls derived/buildings/walls_vNNN.json --item O2
    python -m toolkit.photo_check --run RUN_DIR --walls <walls> --building Glass_corner [--buildings <inventory>]
    python -m toolkit.photo_check --run RUN_DIR --walls <walls> --item F3                  (a proposed LiDAR front)
    ... [--frame CAM_FRONT_RIGHT 7] [--time CAM_FRONT 3.5]        another input frame (by index, or seconds from the start)
    python -m toolkit.photo_check --run RUN_DIR --walls <walls> --item O2 --verdict street --frames CAM_FRONT_RIGHT 7 \
                                  --reason "a street with parked cars runs off to the right"

Sheet: without --frame/--time, the BEST input frames that show the item best: for an opening, the views looking most
straight into it from 6-40 m with its mouth in the picture; for a building or a front, the views that see its whole
front most squarely from 8-60 m. The item is drawn on each: an opening's ground outline (yellow) and the walls on
either side of its mouth (cyan, up to 8 m); a building's footprint at its base and roof (yellow, front in magenta); a
front's wall (magenta, up to the LiDAR's top). Asked frames are drawn the same way, at most EXTRA_SHEETS sheets of them
per item. Writes outputs/look/photo_check_<item>_vNNN.jpg and .json (the frames it showed), never overwriting.

Verdict: what the photos show, recorded with the frames looked at (each one shown in a sheet of that item) and a reason,
in derived/reviews/photo_checks/<item>_vNNN.json (the newest counts). An opening: street, driveway, plaza or not_open
(the LiDAR saw ground but the photos show a building, e.g. glass). A building: confirmed (bound to its current
footprint and height) or changed (you will change its spec: check the new one again). The build and specs check read
them (toolkit.walls.gate).
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import re
import sys

import numpy as np

from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.photo_check'
FEATURE = 'photo_check'
BEST, EXTRA_SHEETS, TILE_W = 2, 3, 800
OPENING_VERDICTS = ('street', 'driveway', 'plaza', 'not_open')
BUILDING_VERDICTS = ('confirmed', 'changed')
REVIEWS = 'derived/reviews/photo_checks'


class PhotoCheckError(RuntimeError):
    pass


def _safe(text):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', text)


def opening_key(walls_rel, item):
    return f'{_safe(pathlib.Path(walls_rel).stem)}__{item}'


def building_key(bid):
    return f'building__{_safe(bid)}'


def _versions(folder, stem, suffix):
    pat = re.compile(re.escape(stem) + r'_v(\d+)' + re.escape(suffix) + '$')
    return sorted(((int(m.group(1)), p) for p in folder.glob(f'{stem}_v*{suffix}') if (m := pat.match(p.name))), key=lambda x: x[0])


def _next(folder, stem, suffix):
    v = _versions(folder, stem, suffix)
    return folder / f'{stem}_v{(v[-1][0] + 1) if v else 1:03d}{suffix}'


def verdict(run, key):
    """The newest verdict recorded for an item key, or None."""
    v = _versions(pathlib.Path(run) / REVIEWS, key, '.json')
    return json.loads(v[-1][1].read_text()) if v else None


def shown(run, key):
    """[(camera, index, asked)] of every frame a sheet of this item showed."""
    out = []
    for _, p in _versions(pathlib.Path(run) / 'outputs/look', f'photo_check_{key}', '.json'):
        d = json.loads(p.read_text())
        out += [(f['camera'], f['index'], d.get('asked', False)) for f in d['frames']]
    return out


# -- what is drawn ----------------------------------------------------------------------------------------------------

def _item(run, walls_rel, item=None, building=None, inventory=None):
    """(key, kind, title, lines [(a xyz, b xyz, colour)], anchor points, facing direction or None, 'into'|'front')."""
    from toolkit.ground import Ground
    from toolkit import walls as tw
    ground = Ground.load(run)
    W = json.loads((run / walls_rel).read_text())
    z = lambda xy: float(ground.z(float(xy[0]), float(xy[1])))  # noqa: E731
    if building:
        inv = inventory or _recipe_buildings(run)
        if not inv:
            raise PhotoCheckError('no building inventory: pass --buildings')
        found = {bid: spec for bid, spec, _ in tw.buildings(run, inv)}
        if building not in found:
            raise PhotoCheckError(f'{building} is not in {inv}')
        spec = found[building]
        fp = tw.footprint(spec)
        base = float(spec.get('base_z', z(fp[0])))
        top = base + float(spec.get('height_m', 10))
        lines = []
        for k in range(len(fp)):
            a, b = fp[k], fp[(k + 1) % len(fp)]
            col = (255, 40, 220) if k == 0 else (255, 230, 0)
            lines += [((*a, base), (*b, base), col), ((*a, top), (*b, top), col), ((*a, base), (*a, top), (255, 230, 0))]
        inward = np.array(spec.get('inward_xy', [0, 0]), float)
        anchors = [(*p, base + 1.0) for p in np.linspace(fp[0], fp[1], 9)] + [(*p, min(top, base + 8)) for p in np.linspace(fp[0], fp[1], 5)]
        return (building_key(building), 'building', f'{building}: footprint (front magenta) and roof, {spec.get("height_m")} m',
                lines, np.array(anchors), -inward, 'front')
    if item and item.startswith('O'):
        o = next((x for x in W['openings'] if x['id'] == item), None)
        if o is None:
            raise PhotoCheckError(f'{item} is not an opening of {walls_rel}')
        poly = np.array(o['polygon_xy'], float)
        lines = []
        for k in range(len(poly)):
            a, b = poly[k], poly[(k + 1) % len(poly)]
            lines.append(((*a, z(a) + 0.1), (*b, z(b) + 0.1), (255, 230, 0)))
        for c in poly[:2]:  # the mouth's two sides, as walls
            lines.append(((*c, z(c)), (*c, z(c) + 8.0), (0, 230, 255)))
        mouth = (poly[0] + poly[1]) / 2
        anchors = [(*p, z(p) + 0.3) for p in [poly[0], poly[1], mouth, np.array(o['center_xy'])]]
        return (opening_key(walls_rel, item), 'opening',
                f'{item}: {o["side"]}, {o["s_range"][0]:g}-{o["s_range"][1]:g} m along the drive, {o["width_m"]:g} m wide, '
                f'open {o["open_depth_m"]:g} m deep', lines, np.array(anchors), np.array(o['into_xy'], float), 'into')
    if item and item.startswith('F'):
        f = next((x for x in W.get('fronts', []) if x['id'] == item), None)
        if f is None:
            raise PhotoCheckError(f'{item} is not a front of {walls_rel}')
        a, b = np.array(f['start_xy'], float), np.array(f['end_xy'], float)
        za, zb = z(a), z(b)
        h = f['height_seen_m']
        lines = [((*a, za), (*b, zb), (255, 40, 220)), ((*a, za + h), (*b, zb + h), (255, 40, 220)),
                 ((*a, za), (*a, za + h), (255, 40, 220)), ((*b, zb), (*b, zb + h), (255, 40, 220))]
        anchors = [(*p, za + 1.0) for p in np.linspace(a, b, 9)]
        return (f'{_safe(pathlib.Path(walls_rel).stem)}__{item}', 'front',
                f'{item}: LiDAR front, {f["side"]}, {f["width_m"]:g} m, LiDAR top {h:g} m', lines, np.array(anchors),
                -np.array(f['inward_xy'], float), 'front')
    raise PhotoCheckError('name an --item (O1, F2, ...) or a --building')


def _recipe_buildings(run):
    from toolkit.look import newest_recipe
    return newest_recipe(run).get('buildings')


def _score(frames, f, anchors, facing, mode):
    uv, depth = frames.project(f, anchors)
    ok = (depth > 1.0) & (uv[:, 0] >= 0) & (uv[:, 0] < f['width']) & (uv[:, 1] >= 0) & (uv[:, 1] < f['height'])
    if ok.mean() < 0.5:
        return 0.0
    fwd = f['R'][2, :2]  # the camera's optical axis in world xy (row 2 of world->camera)
    fwd = fwd / max(np.linalg.norm(fwd), 1e-9)
    dist = float(np.linalg.norm(anchors[:, :2].mean(0) - (-f['R'].T @ f['T'])[:2]))
    lo, hi = (6, 40) if mode == 'into' else (8, 60)
    if not lo <= dist <= hi:
        return 0.0
    face = float(fwd @ facing) if facing is not None and np.linalg.norm(facing) > 0 else 0.5
    return float(ok.mean()) * (0.3 + max(face, 0.0)) / (1 + dist / 40)


def _pick(frames, anchors, facing, mode, n=BEST):
    scored = sorted(((_score(frames, f, anchors, facing, mode), key) for key, f in frames.frames.items()), reverse=True)
    out = []
    for sc, (cam, idx) in scored:
        if sc <= 0:
            break
        if any(c == cam and abs(i - idx) < 3 for c, i in out):
            continue
        out.append((cam, idx))
        if len(out) == n:
            break
    return out


def _tile(run, frames, key, lines, title, width=TILE_W):
    from PIL import Image, ImageDraw
    from toolkit.review import _font
    f = frames.frames[key]
    im = Image.open(pathlib.Path(run) / 'data' / f['filename']).convert('RGB')
    sc = width / im.width
    im = im.resize((width, int(im.height * sc)))
    d = ImageDraw.Draw(im)
    for a, b, col in lines:
        pts = np.array([a, b], float)
        n = 24  # draw in pieces so a line partly behind the camera keeps its visible part
        ts = np.linspace(0, 1, n + 1)
        seg = pts[0][None] * (1 - ts[:, None]) + pts[1][None] * ts[:, None]
        uv, depth = frames.project(f, seg)
        for k in range(n):
            if depth[k] > 0.5 and depth[k + 1] > 0.5:
                d.line([tuple(uv[k] * sc), tuple(uv[k + 1] * sc)], fill=col, width=3)
    t0 = min(g['timestamp_us'] for (c, _), g in frames.frames.items() if c == key[0])
    d.rectangle([0, 0, width, 46], fill=(0, 0, 0))
    d.text((6, 3), f'{key[0]} {key[1]}  ({(f["timestamp_us"] - t0) / 1e6:.1f} s)', fill=(255, 255, 0), font=_font(18))
    d.text((6, 25), title[:110], fill=(255, 255, 255), font=_font(14))
    return im


def sheet(run_dir, walls_rel, item=None, building=None, inventory=None, frame=(), time=()):
    from PIL import Image
    from toolkit.look import Frames
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    if not feature_enabled(FEATURE, run):
        raise PhotoCheckError(f'`astra photo-check` is not part of this trial\'s toolkit version ({FEATURE} is off)')
    key, kind, title, lines, anchors, facing, mode = _item(run, walls_rel, item, building, inventory)
    frames = Frames(run)
    asked = bool(frame or time)
    if asked:
        n = sum(1 for _, p in _versions(run / 'outputs/look', f'photo_check_{key}', '.json') if json.loads(p.read_text()).get('asked'))
        if n >= EXTRA_SHEETS:
            raise PhotoCheckError(f'{EXTRA_SHEETS} sheets of asked frames already made for this item: decide from what you have seen')
        keys = []
        for cam, idx in frame:
            if (cam, int(idx)) not in frames.frames:
                raise PhotoCheckError(f'no frame {idx} of {cam} (cameras: {", ".join(frames.order)})')
            keys.append((cam, int(idx)))
        for cam, sec in time:
            fr = [(i, g) for (c, i), g in frames.frames.items() if c == cam]
            if not fr:
                raise PhotoCheckError(f'no camera {cam} (cameras: {", ".join(frames.order)})')
            t0 = min(g['timestamp_us'] for _, g in fr)
            keys.append((cam, min(fr, key=lambda x: abs((x[1]['timestamp_us'] - t0) / 1e6 - float(sec)))[0]))
        keys = keys[:2]
    else:
        keys = _pick(frames, anchors, facing, mode)
        if not keys:
            raise PhotoCheckError('no input frame shows it whole from a usable distance: ask for one with --frame or --time')
    tiles = [_tile(run, frames, k, lines, title) for k in keys]
    sheet_im = Image.new('RGB', (TILE_W * len(tiles), max(t.height for t in tiles)), (20, 20, 20))
    for k, t in enumerate(tiles):
        sheet_im.paste(t, (k * TILE_W, 0))
    folder = run / 'outputs/look'
    folder.mkdir(parents=True, exist_ok=True)
    jpg = _next(folder, f'photo_check_{key}', '.jpg')
    sheet_im.save(jpg, quality=84)
    meta = {'producer': PRODUCER, 'item': item or building, 'kind': kind, 'walls': walls_rel, 'asked': asked,
            'frames': [{'camera': c, 'index': i, 'filename': frames.frames[(c, i)]['filename']} for c, i in keys]}
    write_new_json(jpg.with_suffix('.json'), meta)
    log('specs', 'photo_check_sheet', item=item or building, kind=kind, sheet=str(jpg.relative_to(run)), asked=asked,
        frames=[f'{c} {i}' for c, i in keys])
    return {'sheet': str(jpg.relative_to(run)), 'frames': [f'{c} {i}' for c, i in keys], 'item': title}


def record(run_dir, walls_rel, item=None, building=None, inventory=None, verdict_=None, frames_=(), reason=''):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    if not feature_enabled(FEATURE, run):
        raise PhotoCheckError(f'`astra photo-check` is not part of this trial\'s toolkit version ({FEATURE} is off)')
    from toolkit import walls as tw
    key, kind, title, *_ = _item(run, walls_rel, item, building, inventory)
    allowed = OPENING_VERDICTS if kind == 'opening' else BUILDING_VERDICTS if kind == 'building' else ()
    if not allowed:
        raise PhotoCheckError('a LiDAR front has no verdict of its own: check the building you put on it (--building)')
    if verdict_ not in allowed:
        raise PhotoCheckError(f'--verdict for {"an opening" if kind == "opening" else "a building"}: one of {", ".join(allowed)}')
    if not reason.strip():
        raise PhotoCheckError('--reason: say what the photos show')
    seen = {(c, i) for c, i, _ in shown(run, key)}
    cited = [(c, int(i)) for c, i in frames_]
    if not cited:
        raise PhotoCheckError('--frames: the frames you looked at (CAMERA INDEX ...)')
    unseen = [f'{c} {i}' for c, i in cited if (c, i) not in seen]
    if unseen:
        raise PhotoCheckError(f'frames {", ".join(unseen)} were not in a sheet of this item: make the sheet first '
                              f'(astra photo-check ... {"--item " + item if item else "--building " + building})')
    rec = {'producer': PRODUCER, 'item': item or building, 'kind': kind, 'verdict': verdict_, 'reason': reason,
           'frames': [{'camera': c, 'index': i} for c, i in cited], 'walls': walls_rel,
           'walls_sha256': hashlib.sha256((run / walls_rel).read_bytes()).hexdigest(),
           'recorded': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
    if kind == 'building':
        inv = inventory or _recipe_buildings(run)
        spec = {bid: s for bid, s, _ in tw.buildings(run, inv)}[building]
        rec.update(inventory=inv, footprint_key=tw.footprint_key(spec))
    folder = run / REVIEWS
    folder.mkdir(parents=True, exist_ok=True)
    path = _next(folder, key, '.json')
    write_new_json(path, rec)
    log('specs', 'photo_check_verdict', item=item or building, kind=kind, verdict=verdict_, out=str(path.relative_to(run)))
    return {'verdict': verdict_, 'item': title, 'out': str(path.relative_to(run))}


def main():
    ap = argparse.ArgumentParser(description='An opening or a building on the input frames, and your verdict')
    ap.add_argument('--run', required=True)
    ap.add_argument('--walls', required=True, help='astra walls output')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--item', help='an opening (O1, ...) or a proposed LiDAR front (F1, ...)')
    g.add_argument('--building', help='a building of the inventory')
    ap.add_argument('--buildings', help='the building inventory (default: the newest recipe\'s)')
    ap.add_argument('--frame', nargs=2, action='append', default=[], metavar=('CAMERA', 'INDEX'))
    ap.add_argument('--time', nargs=2, action='append', default=[], metavar=('CAMERA', 'SECONDS'))
    ap.add_argument('--verdict', help='record: street|driveway|plaza|not_open (opening), confirmed|changed (building)')
    ap.add_argument('--frames', nargs='+', default=[], help='with --verdict: CAMERA INDEX pairs you looked at')
    ap.add_argument('--reason', default='')
    a = ap.parse_args()
    require_project(a.run)
    try:
        if a.verdict:
            if len(a.frames) % 2:
                raise PhotoCheckError('--frames takes CAMERA INDEX pairs')
            r = record(a.run, a.walls, a.item, a.building, a.buildings, a.verdict, list(zip(a.frames[::2], a.frames[1::2])), a.reason)
        else:
            r = sheet(a.run, a.walls, a.item, a.building, a.buildings, a.frame, a.time)
    except PhotoCheckError as e:
        sys.exit(f'astra photo-check: {e}')
    print(json.dumps(r, indent=1))


if __name__ == '__main__':
    main()
