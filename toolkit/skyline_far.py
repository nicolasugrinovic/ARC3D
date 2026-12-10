"""skyline_far: the skyline only far away, checked before astra skyline finalizes its blocks (feature
skyline_far_check).

Unchecked, a skyline's far blocks can stand close to the drive's path, in the street and over buildings. With the
feature, astra skyline (far context) keeps a block only as a proper skyline, checked once every view has made its
blocks, before any is finalized: a refused block is dropped and listed with the reason, never added to `near`, and it
still covers the photos for the later views, so `near` is the same as without the check: the check changes nothing the
agent builds.

Checks (checker(); verdicts() for a list at once):
  far       its footprint (the front's ends, extruded depth_m away) SKYLINE_MIN_M or more from every pose of the drive;
  sides     not ahead on the drive's path: its centre within AHEAD_DEG of the heading at the drive's last pose, in front
            of it (the car drives into it);
  street    its footprint off the modelled road, slabs and sidewalks (street spec);
  buildings its footprint overlapping no building of the inventory;
  photos    projected into every EVERY-th keyframe of every camera where it covers VIEW_MIN_CELLS or more cells (STEP
            pixels): never ROAD_MAX or more of its cells on the photo's road, and at most SKY_MAX of them on sky (median
            over the keyframes with sky masks).
The street spec and the inventory are the ones the scene was built from (recipe_files()); a check whose file is missing
is skipped. Textures are left as they are (one front colour from the photo, cut out where the photo sees sky).
"""
import json
import math
import pathlib
import re

import numpy as np

from toolkit import photo_stats as ps
from toolkit.runtime import feature_enabled

FEATURE = 'skyline_far_check'
SKYLINE_MIN_M = 150.0
AHEAD_DEG = 30.0
EVERY = 2
STEP = ps.STEP
VIEW_MIN_CELLS = 40
ROAD_MAX, SKY_MAX = 0.10, 0.5


def enabled(run):
    return feature_enabled(FEATURE, run)


def rules():
    return {'min_drive_m': SKYLINE_MIN_M, 'ahead_deg': AHEAD_DEG, 'road_max': ROAD_MAX, 'sky_max': SKY_MAX, 'every': EVERY}


def recipe_files(run, blend):
    """(street spec, building inventory) named by the recipe the .blend was built from (build_<v>.json records it); None
    where it names none."""
    m = re.search(r'_(v\d+)\.blend$', str(blend))
    report = pathlib.Path(run) / 'outputs' / 'validation' / f'build_{m.group(1)}.json' if m else None
    street = inventory = None
    try:
        r = json.loads((pathlib.Path(run) / json.loads(report.read_text())['recipe']).read_text())
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        return street, inventory
    for e in r.get('modules', []):
        kw = e.get('kwargs', {})
        if e['module'].startswith('apply_static_'):
            street = kw.get('spec_path', street)
        if e['module'].startswith('buildings_apply_'):
            inventory = kw.get('inventory_path', inventory)
    return street, inventory


# -- geometry ---------------------------------------------------------------------------------------------------------

def footprint(b):
    """The block's ground quad (xy): the front's ends, extruded depth_m away from the camera (against normal_xy)."""
    n = np.array(b['normal_xy'], float)
    xy = np.array(b['outline_world'], float)[:, :2]
    along = np.array([-n[1], n[0]])
    s = xy @ along
    a, c = xy[np.argmin(s)], xy[np.argmax(s)]
    return np.array([a, c, c - n * b['depth_m'], a - n * b['depth_m']])


def solid(b):
    """Vertices (front outline, then the back) and faces as apply_far_context builds them: [front, back, side k ...]."""
    front = np.array(b['outline_world'], float)
    away = -np.array([*b['normal_xy'], 0.0]) * b['depth_m']
    n = len(front)
    faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))] + [[k, n + k, n + (k + 1) % n, (k + 1) % n] for k in range(n)]
    return np.vstack([front, front + away]), faces


def _seg_dist(p, a, b):
    d = b - a
    t = np.clip(((p - a) @ d) / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * d), axis=1)


def min_drive_distance(quad, path):
    """The shortest distance (m) from the drive's poses to the footprint quad (0 inside it)."""
    if _inside(path, quad).any():
        return 0.0
    return float(min(_seg_dist(path, quad[i], quad[(i + 1) % 4]).min() for i in range(4)))


def _inside(pts, poly):
    """Points (n, 2) inside a simple polygon (m, 2)."""
    x, y = pts[:, 0], pts[:, 1]
    out = np.zeros(len(pts), bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, 0)):
        cross = (y0 > y) != (y1 > y)
        xi = x0 + (y - y0) * (x1 - x0) / np.where(y1 != y0, y1 - y0, 1e-12)
        out ^= cross & (x < xi)
    return out


def _overlap(a, b):
    """Two simple polygons overlap (a vertex inside the other or two edges crossing)."""
    if _inside(a, b).any() or _inside(b, a).any():
        return True
    for p, q in zip(a, np.roll(a, -1, 0)):
        for r, s in zip(b, np.roll(b, -1, 0)):
            d = (q[0] - p[0]) * (s[1] - r[1]) - (q[1] - p[1]) * (s[0] - r[0])
            if abs(d) < 1e-12:
                continue
            t = ((r[0] - p[0]) * (s[1] - r[1]) - (r[1] - p[1]) * (s[0] - r[0])) / d
            u = ((r[0] - p[0]) * (q[1] - p[1]) - (r[1] - p[1]) * (q[0] - p[0])) / d
            if 0 <= t <= 1 and 0 <= u <= 1:
                return True
    return False


def drive(run):
    """The drive's poses (n, 2) and its heading at the last pose (unit xy, over its last 10 m)."""
    w = json.loads((pathlib.Path(run) / 'derived/geometry/world_v001.json').read_text())
    path = np.array([[q['x'], q['y']] if isinstance(q, dict) else q[:2] for q in w['ego_path_local']], float)
    far = np.flatnonzero(np.linalg.norm(path - path[-1], axis=1) >= 10.0)
    h = path[-1] - (path[far.max()] if len(far) else path[0])
    return path, h / max(np.linalg.norm(h), 1e-9)


def ahead(quad, path, heading):
    v = quad.mean(0) - path[-1]
    d = np.linalg.norm(v)
    return bool(d > 0 and v @ heading > 0 and math.degrees(math.acos(np.clip(v @ heading / d, -1, 1))) < AHEAD_DEG)


def _street_parts(spec):
    """The street spec's road, slabs and sidewalks as a test on (s, t) points."""
    r, w = spec['road'], spec['world']
    ax, lat = np.array(w['street_axis_xy'], float), np.array(w['street_lateral_xy'], float)
    from toolkit import sidewalk_strips
    walks = sidewalk_strips.Index(sidewalk_strips.from_spec(spec))

    def curb(which, s):
        f = r['curb_fits'][which]
        t = f['intercept'] + f['slope'] * s
        for a in r.get('local_curb_adjustments', []):
            if a.get('side') == which:
                d = np.abs(s - a['s_center']) / a['half_length_m']
                t = t + a['offset_t_m'] * np.clip(1 - d * d, 0, None) ** 2
        return t

    def on(xy):
        s, t = xy @ ax, xy @ lat
        e0, e1 = r.get('extent_s', [-1e9, 1e9])
        road = (s >= e0) & (s <= e1) & (t <= curb('left', s)) & (t >= curb('right', s))
        walk = walks.query(xy) >= 0  # the strips the build makes (sidewalk_strips)
        slab = np.zeros(len(s), bool)
        for x in r.get('slabs', []):
            if not x.get('corridor_from_curbs') and 't_min' in x:
                slab |= (s >= x['s_start']) & (s <= x['s_end']) & (t >= x['t_min']) & (t <= x['t_max'])
        return road | walk | slab
    return on


def _building_feet(run, inventory):
    out = []
    try:
        inv = json.loads((pathlib.Path(run) / inventory).read_text())
    except (OSError, ValueError, TypeError):
        return out
    for o in inv.get('objects', []):
        try:
            b = json.loads((pathlib.Path(run) / o['path']).read_text())
        except (OSError, ValueError, KeyError):
            continue
        if b.get('footprint_xy'):
            out.append((b.get('id'), np.array(b['footprint_xy'], float)))
        elif all(k in b for k in ('front_start_xy', 'front_tangent_xy', 'inward_xy', 'width_m', 'depth_m')):
            s, t, n = (np.array(b[k], float) for k in ('front_start_xy', 'front_tangent_xy', 'inward_xy'))
            out.append((b.get('id'), np.array([s, s + t * b['width_m'], s + t * b['width_m'] + n * b['depth_m'], s + n * b['depth_m']])))
    return out


def _cells(f, b, shape):
    """The block's cells (STEP pixels) in frame f, or None when part of it is behind the camera or it is out of view."""
    import cv2
    verts, faces = solid(b)
    c = verts @ f['R'].T + f['T']
    if (c[:, 2] < 1.0).any():
        return None
    q = c @ f['Kmat'].T
    uv = q[:, :2] / q[:, 2:3] / STEP
    m = np.zeros(shape, np.uint8)
    for face in faces:
        cv2.fillPoly(m, [np.round(uv[face]).astype(np.int32)], 1)
    return m.astype(bool) if m.any() else None


# -- the checks -------------------------------------------------------------------------------------------------------

def checker(run, street=None, inventory=None, photos=True, every=EVERY):
    """A function blocks -> verdict rows [{id, keep, reasons, min_drive_m, ahead, road_share, sky_share, views}], with
    the drive, the street, the buildings, the keyframes and their masks read once."""
    from toolkit.look import Frames
    run = pathlib.Path(run)
    path, heading = drive(run)
    on_street = None
    if street:
        try:
            on_street = _street_parts(json.loads((run / street).read_text()))
        except (OSError, ValueError, KeyError, TypeError):
            on_street = None
    feet = _building_feet(run, inventory) if inventory else []
    frames = Frames(run) if photos else None
    keys = [(cam, fr['index'], step) for cam, fr, step in ps.keyframes(run, every)] if photos else []
    masks = {}

    def masks_of(cam, idx, step, shape):
        if (cam, idx) not in masks:
            road = ps.mask(run, cam, step, ('road',))
            sky = ps.mask(run, cam, step, ('sky',))
            masks[(cam, idx)] = (road[:shape[0], :shape[1]] if road is not None else np.zeros(shape, bool),
                                 sky[:shape[0], :shape[1]] if sky is not None else None)
        return masks[(cam, idx)]

    def check(blocks):
        rows = []
        for b in blocks:
            quad = footprint(b)
            r = {'id': b['id'], 'reasons': [], 'min_drive_m': round(min_drive_distance(quad, path), 1),
                 'ahead': ahead(quad, path, heading), 'road_share': 0.0, 'sky_share': None, 'views': 0}
            if r['min_drive_m'] < SKYLINE_MIN_M:
                r['reasons'].append(f'mid-range: {r["min_drive_m"]:g} m from the drive (the skyline starts at {SKYLINE_MIN_M:g} m)')
            if r['ahead']:
                r['reasons'].append(f'ahead on the drive\'s path (within {AHEAD_DEG:g} degrees of its heading at the end)')
            if on_street is not None:
                edge = np.vstack([quad[i] + (quad[(i + 1) % 4] - quad[i]) * k / 8 for i in range(4) for k in range(8)] + [quad.mean(0)])
                if on_street(edge).any():
                    r['reasons'].append('on the modelled street (road, slab or sidewalk)')
            hit = [i for i, foot in feet if _overlap(quad, foot)]
            if hit:
                r['reasons'].append(f'overlaps building {", ".join(map(str, hit[:3]))}')
            rows.append(r)
        if photos:
            skies = {r['id']: [] for r in rows}
            for cam, idx, step in keys:
                f = frames.frames[(cam, idx)]
                shape = (f['height'] // STEP, f['width'] // STEP)
                for b, r in zip(blocks, rows):
                    cells = _cells(f, b, shape)
                    if cells is None or cells.sum() < VIEW_MIN_CELLS:
                        continue
                    road, sky = masks_of(cam, idx, step, shape)
                    n = cells.sum()
                    r['views'] += 1
                    share = float((cells[:road.shape[0], :road.shape[1]] & road).sum() / n)
                    if share > r['road_share']:
                        r['road_share'], r['road_view'] = round(share, 3), f'{cam}/{idx:03d}'
                    if sky is not None:
                        skies[r['id']].append(float((cells[:sky.shape[0], :sky.shape[1]] & sky).sum() / n))
            for r in rows:
                if r['road_share'] >= ROAD_MAX:
                    r['reasons'].append(f'covers road in {r["road_view"]} ({r["road_share"]:.0%} of it)')
                if skies[r['id']]:
                    r['sky_share'] = round(float(np.median(skies[r['id']])), 3)
                    if r['sky_share'] > SKY_MAX:
                        r['reasons'].append(f'mostly on sky ({r["sky_share"]:.0%} of it, median of {len(skies[r["id"]])} keyframes)')
        for r in rows:
            r['keep'] = not r['reasons']
        return rows
    return check


def verdicts(run, blocks, street=None, inventory=None, photos=True, every=EVERY):
    """Per block {id, keep, reasons, ...}: the checks above on a list of blocks at once."""
    return checker(run, street, inventory, photos, every)(blocks)


def keep_far(check, blocks):
    """(kept blocks, refused rows {id, view, kind, distance_m, min_drive_m, reasons}) of astra skyline's blocks; a refused
    deck's piers go with it."""
    rows = check(blocks)
    decks = {b['id'] for b, r in zip(blocks, rows) if b.get('kind') == 'deck' and not r['keep']}
    for b, r in zip(blocks, rows):
        deck = b['id'].rsplit('_pier', 1)[0]
        if b.get('kind') == 'pier' and r['keep'] and deck in decks:
            r['reasons'].append(f'a pier of refused deck {deck}')
            r['keep'] = False
    kept, refused = [], []
    for b, r in zip(blocks, rows):
        if r['keep']:
            kept.append(b)
        else:
            refused.append({'id': b['id'], 'view': b['view'], 'kind': b.get('kind'), 'distance_m': b['distance_m'],
                            'min_drive_m': r['min_drive_m'], 'reasons': r['reasons']})
    return kept, refused
