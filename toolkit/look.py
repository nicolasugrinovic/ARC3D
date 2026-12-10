"""look: one compact image sheet per visual question, from the source frames (and a render, when given).

    python -m toolkit.look --run RUN_DIR objects --names Vehicle_x Stone_light_000 [--views 3] [--render preview_v003]
                           [--spec derived/agents/vehicle_specs_v019.json] [--street derived/static/street_specs_v016.json]
    python -m toolkit.look --run RUN_DIR region --view CAM_FRONT 39 1020 450 1180 580 [--view ...] [--grid 20] [--render ...]
    python -m toolkit.look --run RUN_DIR point --xyz 101.2 -28.4 0.9 [--xyz ...] [--views 4]

objects  each named vehicle (its annotated box at the frame's time, at the height the build gives it: the world's ground
         plane plus `support_offset_m` for a parked one, `dynamic_support_poses` or the plane for a moving one) or street
         object (a 1 m box of its height at its location), in the views that see it best (one per camera, largest fully visible box first), cropped with the box
         drawn; with --render, the same crop of that render beside it (only frames the render has).
region   the given pixel box of a camera frame, zoomed, with a labelled pixel grid in source pixels: for picking points
         for `astra triangulate`.
point    a 3D point (local metres) in the views that see it (one per camera, nearest the image centre), zoomed around it,
         with its pixel position: for checking a triangulated point or finding the same feature in other views.
The feature `look_sheets` adds three sheets:
    python -m toolkit.look --run RUN_DIR frames --view CAM_FRONT 20 [--view ...] --render preview_v002
    python -m toolkit.look --run RUN_DIR assets --names Vehicle_x [...] [--candidates 3] [--sam3d derived/agents/sam3d_frames_v002.json]
                           [--extra <generated asset folder> ...]
    python -m toolkit.look --run RUN_DIR overlay --view CAM_FRONT_LEFT 30 [--view ...] --geometry derived/static/street_specs_v004.json
                           derived/buildings/building_inventory_v002.json derived/composites/composites_v001.json ...
frames   whole source frames beside the same frames of a render or preview (scenes compared as a whole).
assets   each named vehicle in its best view beside its SAM3D candidates (cutout and turntable of the matched existing
         assets, ranked as sam3d-frames ranked them, plus --extra folders with preview.png / cutout.png / turntable.png).
overlay  your spec geometry drawn onto the source frames, to check a spec before building: street specs (curb lines and
         sidewalk edges), shared boundaries (curbs), building inventories (front facades and footprints), composites
         (every part's outline), triangulated points (astra triangulate output) and vehicle specs (boxes at the frame's
         time); each file is recognised by its content.
Specs default to those of the newest recipe (derived/recipe_vNNN.json). Writes outputs/look/<name or look>_<mode>_vNNN.jpg (at
most 1600 px wide), never overwriting, logs to logs/main_logs.txt and prints the views and pixel boxes it used.
Inside a trial the feature `astra_look` switches it (toolkit.runtime.feature_enabled).
"""
import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np

from toolkit import motion
from toolkit.ground import Ground
from toolkit.runtime import RunLog, feature_enabled, require_project

PRODUCER = 'toolkit.look'
FEATURE = 'astra_look'
SHEETS = ('frames', 'assets', 'overlay')  # feature look_sheets
TILE = (400, 300)
REGION_TILE = (790, 450)
CAPTION = 34
WIDTH = 1600
BG = (24, 26, 28)


class LookError(RuntimeError):
    pass


class Frames:
    """The source cameras: every (camera, index) frame with its K, world_from_cv, size, time and image."""

    def __init__(self, run):
        spec = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())
        self.order = spec['camera_order']
        self.frames = {}
        for ch in self.order:
            c = spec['cameras'][ch]
            for f in c['frames']:
                cam = np.linalg.inv(np.array(f['world_from_cv']))
                self.frames[(ch, f['index'])] = dict(f, camera=ch, width=c['width'], height=c['height'], R=cam[:3, :3], T=cam[:3, 3],
                                                     Kmat=np.array(f['K']))

    def project(self, f, pts):
        """Pixels (n, 2) and camera depths (n,) of world points (n, 3)."""
        c = pts @ f['R'].T + f['T']
        q = c @ f['Kmat'].T
        return q[:, :2] / q[:, 2:3], c[:, 2]


def _no_frame(frames, ch, idx):
    """The error for a view that is not a source frame: a camera without photos says so."""
    if ch not in frames.order:
        return LookError(f'{ch} has no photos here: the cameras with photos are {", ".join(frames.order)}')
    return LookError(f'no frame {idx} of {ch}')


def newest_recipe(run):
    rs = sorted(run.glob('derived/recipe_v*.json'), key=lambda p: int(re.search(r'_v(\d+)', p.name).group(1)))
    return json.loads(rs[-1].read_text()) if rs else {}


def _yaw_at(poses, ts):
    tt = np.array([p['timestamp_us'] for p in poses], float)
    xyz = np.array([p['location'] for p in poses], float)
    yaw = np.unwrap([p['yaw'] for p in poses])
    return np.array([np.interp(ts, tt, xyz[:, i]) for i in range(3)]), float(np.interp(ts, tt, yaw))


def object_boxes(run, names, spec=None, street=None):
    """name -> function(timestamp_us) -> 8 box corners (world), from the vehicle and street specs, at the build's heights."""
    ground = Ground.load(run)
    plane = ground.z  # the ground the build stands things on (the measured surface, else the plane)
    continued = feature_enabled(motion.FEATURE, run)  # past its last pose, as the build continues it
    rec = newest_recipe(run)
    spec, street = spec or rec.get('vehicles'), street or rec.get('street')
    road = motion.street_support(run, street) if continued else None
    vehicles = {v['object_name']: v for v in json.loads((run / spec).read_text())['vehicles']} if spec else {}
    objects = {o['id']: o for o in json.loads((run / street).read_text()).get('objects', [])} if street else {}
    out, unknown = {}, []
    for n in names:
        if n in vehicles:
            v = vehicles[n]
            length, width, height = v['dimensions_lwh_m']
            poses = v['poses'] if not v.get('static') else [v['poses'][len(v['poses']) // 2]]
            lift = float(v.get('support_offset_m', 0.0)) if v.get('static') else 0.0
            support = v.get('dynamic_support_poses') if not v.get('static') else None

            def box(ts, poses=poses, dims=(length, width, height), lift=lift, support=support, moving=not v.get('static'), v=v):
                if moving and continued and ts > poses[-1]['timestamp_us']:
                    c, yaw, _ = motion.pose_at(v, ts, ground, road)
                else:
                    c, yaw = _yaw_at(poses, ts) if len(poses) > 1 else (np.array(poses[0]['location'], float), poses[0]['yaw'])
                if support:
                    c[2] = float(np.interp(ts, [q['timestamp_us'] for q in support], [q['location'][2] for q in support]))
                else:
                    c[2] = plane(c[0], c[1]) + lift
                return _corners(c, yaw, *dims)
            out[n] = box
        elif n in objects:
            o = objects[n]
            c = np.array(o['location'], float)
            xy = o.get('outline_xy') or o.get('line_xy')  # hedges and grass span their outline or line
            if xy:
                q = np.array(xy, float)[:, :2]
                pad = float(o.get('depth_m', 0.0)) / 2
                lo, hi = q.min(0) - pad, q.max(0) + pad
                c = np.array([*(lo + hi) / 2, c[2]])
                dims = (*(hi - lo), float(max(o.get('heights') or [o.get('height', 1.0)])))
            elif o.get('kind') == 'shrub':
                dims = (2 * float(o['radius']), 2 * float(o['radius']), float(o.get('height', 1.0)))
            else:
                dims = (1.0, 1.0, float(o.get('height', 1.0)))
            out[n] = (lambda ts, c=c, d=dims: _corners(c, 0.0, *d))
        else:
            unknown.append(n)
    if unknown:
        raise LookError(f'not in {spec} or {street}: {unknown}')
    return out


def _corners(c, yaw, length, width, height):
    z0 = c[2]
    r = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    xy = np.array([[-length / 2, -width / 2], [length / 2, -width / 2], [length / 2, width / 2], [-length / 2, width / 2]]) @ r.T + c[:2]
    return np.array([[x, y, z] for z in (z0, z0 + height) for x, y in xy])


def render_path(run, render, f):
    """The render's image of frame f and its scale to source pixels, or (None, None)."""
    for folder, scale in (('comparisons', 0.25), ('frames', 1.0)):
        p = run / 'outputs' / folder / render / f['camera'] / f'frame_{f["index"]:04d}.png'
        if p.is_file():
            return p, scale
    return None, None


def best_views(frames, corners_at, n, allowed=None, min_visible=0.6):
    """Up to n views (one per camera) where the box is in front of the camera and mostly inside the image, largest first."""
    best = {}
    for key, f in frames.frames.items():
        if allowed and not allowed(f):
            continue
        uv, depth = frames.project(f, corners_at(f['timestamp_us']))
        if (depth < 0.5).any():
            continue
        x0, y0, x1, y1 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, f['width']), min(y1, f['height'])
        full, seen = (x1 - x0) * (y1 - y0), max(0, cx1 - cx0) * max(0, cy1 - cy0)
        if full <= 0 or seen / full < min_visible:
            continue
        if f['camera'] not in best or seen > best[f['camera']][0]:
            best[f['camera']] = (seen, f, uv)
    return [v[1:] for v in sorted(best.values(), key=lambda v: -v[0])[:n]]


def _crop_box(x0, y0, x1, y1, f, margin=0.3, minimum=64, aspect=None):
    w, h = max(x1 - x0, minimum), max(y1 - y0, minimum)
    w, h = w * (1 + 2 * margin), h * (1 + 2 * margin)
    if aspect:
        w, h = max(w, h * aspect), max(h, w / aspect)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return [int(max(0, cx - w / 2)), int(max(0, cy - h / 2)), int(min(f['width'], cx + w / 2)), int(min(f['height'], cy + h / 2))]


def _tile(images, caption, size=TILE):
    from PIL import Image, ImageDraw, ImageOps
    tile = Image.new('RGB', (size[0], size[1] + CAPTION), BG)
    part = size[0] // len(images)
    for i, im in enumerate(images):
        im = ImageOps.contain(im, (part - 4, size[1] - 4))
        tile.paste(im, (i * part + (part - im.width) // 2, (size[1] - im.height) // 2))
    d = ImageDraw.Draw(tile)
    for k, line in enumerate(caption[:2]):
        d.text((6, size[1] + 3 + 15 * k), line[:90], fill=(235, 235, 235) if k == 0 else (170, 175, 180))
    return tile


def _sheet(tiles, path):
    from PIL import Image
    tw, th = tiles[0].size
    cols = max(1, min(len(tiles), WIDTH // tw))
    rows = -(-len(tiles) // cols)
    sheet = Image.new('RGB', (cols * tw, rows * th), BG)
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tw, (i // cols) * th))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'xb') as fh:
        sheet.save(fh, 'JPEG', quality=88)
    return sheet.size


def _source(run, f):
    from PIL import Image
    return Image.open(run / 'data' / f['filename']).convert('RGB')


def look_objects(run, frames, names, views=3, render=None, spec=None, street=None):
    from PIL import ImageDraw
    boxes = object_boxes(run, names, spec, street)
    allowed = (lambda f: render_path(run, render, f)[0] is not None) if render else None
    tiles, used = [], []
    for name in names:
        chosen = best_views(frames, boxes[name], views, allowed)
        if not chosen:
            used.append({'object': name, 'views': [], 'note': 'not fully visible in any frame' + (f' of {render}' if render else '')})
            continue
        rows = []
        for f, uv in chosen:
            box = _crop_box(uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max(), f, aspect=TILE[0] / TILE[1] / (2 if render else 1))
            img = _source(run, f)
            d = ImageDraw.Draw(img)
            for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
                d.line([tuple(uv[a]), tuple(uv[b])], fill=(0, 220, 255), width=2)
            parts = [img.crop(box)]
            if render:
                from PIL import Image
                rp, scale = render_path(run, render, f)
                parts.append(Image.open(rp).convert('RGB').crop([round(v * scale) for v in box]))
            tiles.append(_tile(parts, [f'{name} · {f["camera"]} {f["index"]}', 'source' + (f' | {render}' if render else '') + f' · box {box}']))
            rows.append({'camera': f['camera'], 'frame': f['index'], 'crop_px': box})
        used.append({'object': name, 'views': rows})
    return tiles, used


def look_region(run, frames, views, grid=None, render=None):
    from PIL import Image, ImageDraw
    tiles, used = [], []
    for ch, idx, x0, y0, x1, y1 in views:
        f = frames.frames.get((ch, int(idx)))
        if f is None:
            raise _no_frame(frames, ch, idx)
        if not (x0 < x1 and y0 < y1):
            raise LookError(f'box {x0:g} {y0:g} {x1:g} {y1:g} of {ch} {idx}: give x0 y0 x1 y1 with x0 < x1 and y0 < y1 '
                            '(left, top, right, bottom; y grows downward)')
        box = [int(max(0, x0)), int(max(0, y0)), int(min(f['width'], x1)), int(min(f['height'], y1))]
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            raise LookError(f'box {x0:g} {y0:g} {x1:g} {y1:g} lies outside {ch} {idx} ({f["width"]} x {f["height"]} px)')
        parts = [_source(run, f).crop(box)]
        if render:
            rp, scale = render_path(run, render, f)
            if rp is None:
                raise LookError(f'{render} has no frame {idx} of {ch}')
            parts.append(Image.open(rp).convert('RGB').crop([round(v * scale) for v in box]))
        w, h = box[2] - box[0], box[3] - box[1]
        zoom = min((REGION_TILE[0] // len(parts) - 4) / w, (REGION_TILE[1] - 4) / h)
        step = grid or next((s for s in (5, 10, 20, 50, 100, 200) if max(w, h) / s <= 14), 200)
        drawn = []
        for im in parts:
            im = im.resize((max(1, round(w * zoom)), max(1, round(h * zoom))), Image.NEAREST if zoom >= 2 else Image.BICUBIC)
            d = ImageDraw.Draw(im)
            for x in range(-(-box[0] // step) * step, box[2], step):
                xx = (x - box[0]) * zoom
                d.line((xx, 0, xx, im.height), fill=(255, 255, 0), width=1)
                d.text((xx + 2, 2), str(x), fill=(255, 255, 0))
            for y in range(-(-box[1] // step) * step, box[3], step):
                yy = (y - box[1]) * zoom
                d.line((0, yy, im.width, yy), fill=(255, 255, 0), width=1)
                d.text((2, yy + 2), str(y), fill=(255, 255, 0))
            drawn.append(im)
        tiles.append(_tile(drawn, [f'{ch} {idx} · pixels {box}', f'grid every {step} source px · zoom {zoom:.1f}x' + (f' · | {render}' if render else '')],
                           REGION_TILE))
        used.append({'camera': ch, 'frame': int(idx), 'box_px': box, 'grid_px': step, 'zoom': round(zoom, 2)})
    return tiles, used


def look_point(run, frames, points, views=4, window=(240, 180)):
    from PIL import ImageDraw
    tiles, used = [], []
    for p in points:
        x = np.array(p, float)
        best = {}
        for key, f in frames.frames.items():
            uv, depth = frames.project(f, x[None])
            u, v = uv[0]
            if depth[0] < 0.5 or not (0 <= u < f['width'] and 0 <= v < f['height']):
                continue
            off = math.hypot(u - f['width'] / 2, v - f['height'] / 2)
            if f['camera'] not in best or off < best[f['camera']][0]:
                best[f['camera']] = (off, f, (float(u), float(v)), float(depth[0]))
        chosen = sorted(best.values(), key=lambda b: b[3])[:views]
        rows = []
        for _, f, (u, v), dist in chosen:
            box = [int(max(0, u - window[0] / 2)), int(max(0, v - window[1] / 2)), int(min(f['width'], u + window[0] / 2)), int(min(f['height'], v + window[1] / 2))]
            img = _source(run, f)
            d = ImageDraw.Draw(img)
            d.line((u - 14, v, u - 4, v), fill=(255, 40, 40), width=2)
            d.line((u + 4, v, u + 14, v), fill=(255, 40, 40), width=2)
            d.line((u, v - 14, u, v - 4), fill=(255, 40, 40), width=2)
            d.line((u, v + 4, u, v + 14), fill=(255, 40, 40), width=2)
            tiles.append(_tile([img.crop(box)], [f'point {[round(c, 2) for c in p]} · {f["camera"]} {f["index"]}',
                                                 f'pixel ({u:.1f}, {v:.1f}) · {dist:.1f} m away']))
            rows.append({'camera': f['camera'], 'frame': f['index'], 'pixel': [round(u, 1), round(v, 1)], 'distance_m': round(dist, 2)})
        used.append({'point': list(p), 'views': rows})
    return tiles, used


def look_frames(run, frames, views, render):
    from PIL import Image
    tiles, used = [], []
    for ch, idx in views:
        f = frames.frames.get((ch, int(idx)))
        if f is None:
            raise _no_frame(frames, ch, idx)
        rp, _ = render_path(run, render, f)
        if rp is None:
            raise LookError(f'{render} has no frame {idx} of {ch} (a preview has a few frames: see its folder)')
        tiles.append(_tile([_source(run, f), Image.open(rp).convert('RGB')], [f'{ch} {idx} · source | {render}', ''],
                           size=(1560, 460)))
        used.append({'camera': ch, 'frame': int(idx)})
    return tiles, used


def look_assets(run, frames, names, candidates=3, sam3d=None, extra=()):
    from PIL import Image, ImageDraw
    if sam3d is None:
        fs = sorted(run.glob('derived/agents/sam3d_frames_v*.json'), key=lambda p: int(re.search(r'_v(\d+)', p.name).group(1)))
        if not fs:
            raise LookError('no derived/agents/sam3d_frames_vNNN.json: run astra sam3d-frames first (or pass --sam3d)')
        sam3d = str(fs[-1].relative_to(run))
    found = json.loads((run / sam3d).read_text())['vehicles']
    boxes = object_boxes(run, names)
    tiles, used = [], []
    for n in names:
        chosen = best_views(frames, boxes[n], 1)
        imgs, caps = [], []
        if chosen:
            f, uv = chosen[0]
            box = _crop_box(*uv.min(0), *uv.max(0), f)
            img = _source(run, f).crop(box)
            ImageDraw.Draw(img).rectangle([uv[:, 0].min() - box[0], uv[:, 1].min() - box[1], uv[:, 0].max() - box[0],
                                           uv[:, 1].max() - box[1]], outline=(0, 255, 120))
            imgs.append(img)
            caps.append(f'source {f["camera"]} {f["index"]}')
        cands = (found.get(n) or {}).get('existing_assets', [])[:candidates]
        folders = [(c['asset_dir'], f'{pathlib.Path(c["asset_dir"]).name} rank {c.get("rank_score", 0):.2f}') for c in cands]
        folders += [(e, pathlib.Path(e).name + ' (extra)') for e in extra]
        for folder, cap in folders:
            got = [pathlib.Path(folder) / k for k in ('cutout.png', 'preview.png', 'inspect/turntable.png', 'turntable.png')]
            got = [g for g in got if g.is_file()][:2]
            imgs += [Image.open(g).convert('RGB') for g in got]
            if got:
                caps.append(cap)
        if not imgs:
            raise LookError(f'{n}: no view and no candidate images')
        tiles.append(_tile(imgs, [f'{n} · {caps[0]} | candidates: cutout, turntable', '; '.join(caps[1:]) or 'no candidates'],
                           size=(1560, 300)))
        used.append({'name': n, 'candidates': [c for _, c in folders], 'sam3d': sam3d})
    return tiles, used


def _xy(axis, lateral, s, t):
    return np.outer(s, axis) + np.outer(t, lateral)


def _composite_lines(spec):
    """World polylines outlining every part of a composite object (copies included)."""
    h = math.radians(spec.get('heading_deg', 0))
    ch, sh = math.cos(h), math.sin(h)
    org = np.array([*spec['origin_xy'], spec['base_z']], float)
    world = lambda p: np.c_[p[:, 0] * ch - p[:, 1] * sh, p[:, 0] * sh + p[:, 1] * ch, p[:, 2]] + org  # noqa: E731
    ring = lambda c, r, z, n=32: np.array([[c[0] + r * math.cos(2 * math.pi * k / n), c[1] + r * math.sin(2 * math.pi * k / n), z]  # noqa: E731
                                           for k in range(n + 1)])
    lines = []
    parts = {p['id']: p for p in spec['parts']}

    def rot(p):
        a, b, c = [math.radians(x) for x in p.get('rotation_deg', [0, 0, 0])]
        rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
        return rz @ ry @ rx

    for p in spec['parts']:
        at = np.array(p.get('at_m', [0, 0, 0]), float)
        own = []
        if p['shape'] in ('lathe', 'cylinder', 'cone'):
            prof = p['profile_m'] if p['shape'] == 'lathe' else (
                [[0, p['radius_m']], [p['height_m'], p['radius_m']]] if p['shape'] == 'cylinder'
                else [[0, p['radius_m'][0]], [p['height_m'], p['radius_m'][1]]])
            own += [ring(at, r, at[2] + z) for z, r in prof]
            for k in range(0, 32, 8):
                a = 2 * math.pi * k / 32
                own.append(np.array([[at[0] + r * math.cos(a), at[1] + r * math.sin(a), at[2] + z] for z, r in prof]))
        elif p['shape'] in ('box', 'extrude'):
            if p['shape'] == 'box':
                dx, dy, dz = p['size_m']
                foot = [(-dx / 2, -dy / 2), (dx / 2, -dy / 2), (dx / 2, dy / 2), (-dx / 2, dy / 2)]
            else:
                foot, dz = p['footprint_m'], p['height_m']
            lo = np.array([[at[0] + x, at[1] + y, at[2]] for x, y in foot + foot[:1]])
            hi = lo + [0, 0, dz]
            own += [lo, hi] + [np.array([a, b]) for a, b in zip(lo[:-1], hi[:-1])]
        elif p['shape'] == 'sphere':
            sc = p.get('scale', [1, 1, 1])
            r = p['radius_m']
            own += [np.array([[at[0] + sc[0] * r * math.cos(t), at[1] + sc[1] * r * math.sin(t), at[2]] for t in np.linspace(0, 2 * math.pi, 33)]),
                    np.array([[at[0] + sc[0] * r * math.cos(t), at[1], at[2] + sc[2] * r * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 33)])]
        elif p['shape'] == 'decal':
            host = parts.get(p['on'], {})
            hat = np.array(host.get('at_m', [0, 0, 0]), float)
            w, hh = p['size_m']
            az = math.radians(p['azimuth_deg'])
            r = 0.0
            if host.get('shape') == 'lathe':
                prof = host['profile_m']
                zz = p['z_m'] - hat[2]
                r = next((r0 + (r1 - r0) * (zz - z0) / (z1 - z0) for (z0, r0), (z1, r1) in zip(prof, prof[1:]) if z0 <= zz <= z1 and z1 > z0), prof[0][1])
            elif host.get('shape') in ('cylinder', 'cone'):
                r = host['radius_m'] if host['shape'] == 'cylinder' else max(host['radius_m'])
            if r:
                own.append(np.array([[hat[0] + (r + .03) * math.cos(az + (w / 2) * math.cos(t) / r),
                                      hat[1] + (r + .03) * math.sin(az + (w / 2) * math.cos(t) / r),
                                      p['z_m'] + hh / 2 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 49)]))
        if p['shape'] != 'decal' and p.get('rotation_deg'):
            R = rot(p)
            own = [(q - at) @ R.T + at for q in own]
        rep = p.get('repeat') or {}
        copies = [np.eye(3)] if not rep else None
        if 'around' in rep:
            copies = [np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
                      for a in np.radians(rep.get('start_deg', 0) + 360 * np.arange(rep['around']) / rep['around'])]
            own = [q @ m.T for m in copies for q in own]
        elif 'along' in rep:
            own = [q + np.array(rep['step_m']) * i for i in range(rep['along']) for q in own]
        lines += [world(q) for q in own]
    return lines


def _geometry(run, rel):
    """(label, colour, [world polylines], [(text, world point)]) for one spec file, recognised by its content."""
    data = json.loads((run / rel).read_text())
    w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    axis = np.array(w['street_axis_xy'], float)
    ground = Ground.load(run, w)
    ego = np.array(w['ego_path_local'])[:, :2]
    s_ego = ego @ axis
    s = np.arange(s_ego.min() - 40, s_ego.max() + 40, 0.5)
    lines, labels = [], []
    if isinstance(data, dict) and isinstance(data.get('road'), dict) and 'curb_fits' in data['road']:
        from toolkit import sidewalk_strips  # the strips the build makes (curves, gaps)
        for walk in sidewalk_strips.from_spec(data):
            for xy, h in ((walk['curb'], 0.0), (walk['outer'], walk['curb_h'])):
                lines.append(np.c_[xy, ground.z(xy[:, 0], xy[:, 1]) + h])
            labels.append((str(walk['id']), np.r_[walk['curb'][len(walk['curb']) // 2], ground.z(*walk['curb'][len(walk['curb']) // 2]) + walk['curb_h']]))
        return 'street: curbs and sidewalk edges', (255, 210, 0), lines, labels
    if isinstance(data, dict) and str(data.get('schema', '')).startswith('shared-boundaries'):
        ax, la = np.array(data['axes']['s'], float), np.array(data['axes']['t'], float)
        for which, fit in (data.get('curbs') or {}).items():
            if isinstance(fit, dict) and _num(fit.get('intercept')) and _num(fit.get('slope')):
                t = fit['intercept'] + fit['slope'] * s
                xy = _xy(ax, la, s, t)
                lines.append(np.c_[xy, ground.z(xy[:, 0], xy[:, 1])])
        return 'boundaries: curbs', (255, 140, 0), lines, labels
    if isinstance(data, dict) and isinstance(data.get('objects'), list) and data['objects'] and 'parts' in data['objects'][0]:
        for o in data['objects']:
            lines += _composite_lines(o)
            labels.append((o['id'], np.array([*o['origin_xy'], o['base_z']], float)))
        return 'composites', (255, 60, 220), lines, labels
    if isinstance(data, dict) and isinstance(data.get('objects'), list) and data['objects'] and 'path' in data['objects'][0]:
        for row in data['objects']:
            b = json.loads((run / row['path']).read_text())
            if b.get('kind') == 'building':
                st, tg, inw = np.array(b['front_start_xy']), np.array(b['front_tangent_xy']), np.array(b['inward_xy'])
                fp = [st, st + tg * b['width_m'], st + tg * b['width_m'] + inw * b['depth_m'], st + inw * b['depth_m'], st]
                z0, z1 = b['base_z'], b['base_z'] + b['height_m']
                lines.append(np.array([[*q, z0] for q in fp]))
                lines.append(np.array([[*st, z0], [*st, z1], [*(st + tg * b['width_m']), z1], [*(st + tg * b['width_m']), z0]]))
                labels.append((b['id'], np.array([*(st + tg * b['width_m'] / 2), z1])))
            elif b.get('kind') == 'lathed_landmark':
                c, H, R = b['center_xy'], b['height_m'], b['body_radius_m']
                for z, r in b['profile_normalized']:
                    lines.append(np.array([[c[0] + r * R * math.cos(a), c[1] + r * R * math.sin(a), b['base_z'] + z * H]
                                           for a in np.linspace(0, 2 * math.pi, 33)]))
                labels.append((b['id'], np.array([*c, b['base_z'] + H])))
        return 'buildings: fronts and footprints', (0, 220, 255), lines, labels
    if isinstance(data, dict) and isinstance(data.get('points'), list):
        for q in data['points']:
            if isinstance(q, dict) and _vec3(q.get('world_local')):
                labels.append((q.get('id', '?'), np.array(q['world_local'], float)))
        return 'points', (255, 60, 60), lines, labels
    if isinstance(data, dict) and isinstance(data.get('vehicles'), list):
        return 'vehicles', (60, 255, 120), [], [('__vehicles__', rel)]
    raise LookError(f'{rel}: not a street spec, boundaries, building inventory, composites, points or vehicle spec')


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _vec3(x):
    return isinstance(x, list) and len(x) == 3 and all(_num(v) for v in x)


def look_overlay(run, frames, views, geometry):
    from PIL import ImageDraw
    layers = [_geometry(run, g) for g in geometry]
    tiles, used = [], []
    for ch, idx in views:
        f = frames.frames.get((ch, int(idx)))
        if f is None:
            raise _no_frame(frames, ch, idx)
        img = _source(run, f)
        d = ImageDraw.Draw(img)
        drawn = {}
        for (label, colour, lines, labels), rel in zip(layers, geometry):
            n = 0
            if labels and labels[0][0] == '__vehicles__':
                spec = json.loads((run / rel).read_text())
                boxes = object_boxes(run, [v['object_name'] for v in spec['vehicles']], spec=rel)
                lines = []
                for name, fn in boxes.items():
                    c = fn(f['timestamp_us'])
                    lines += [c[[0, 1, 2, 3, 0]], c[[4, 5, 6, 7, 4]]] + [c[[i, i + 4]] for i in range(4)]
                labels = []
            for line in lines:
                dense = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.25) + 1)) for a, b in zip(line[:-1], line[1:])])
                uv, depth = frames.project(f, dense)
                seg = []
                for (u, v), z in [*zip(uv, depth), ((0.0, 0.0), -1.0)]:  # a sentinel flushes the last segment
                    if z > 0.5 and -2000 < u < f['width'] + 2000 and -2000 < v < f['height'] + 2000:
                        seg.append((float(u), float(v)))
                        continue
                    if len(seg) > 1:
                        d.line(seg, fill=colour, width=2)
                        n += 1
                    seg = []
            for text, xyz in labels:
                uv, depth = frames.project(f, np.array([xyz], float))
                u, v = uv[0]
                if depth[0] > 0.5 and 0 <= u < f['width'] and 0 <= v < f['height']:
                    d.ellipse([u - 4, v - 4, u + 4, v + 4], outline=colour, width=2)
                    d.text((u + 6, v - 6), str(text)[:28], fill=colour)
                    n += 1
            drawn[label] = n
        tiles.append(_tile([img], [f'{ch} {idx} · ' + ', '.join(f'{k} ({v})' for k, v in drawn.items()),
                                   'colours: ' + ', '.join(l[0] for l in layers)], size=(1560, 880)))
        used.append({'camera': ch, 'frame': int(idx), 'drawn': drawn})
    return tiles, used


def look(run_dir, mode, name=None, **kw):
    run = pathlib.Path(run_dir).resolve()
    if not feature_enabled(FEATURE, run):
        raise LookError(f'`astra look` is not part of this trial\'s toolkit version ({FEATURE} is off)')
    if mode in SHEETS and not feature_enabled('look_sheets', run):
        raise LookError(f'`astra look {mode}` is not part of this trial\'s toolkit version (look_sheets is off)')
    frames = Frames(run)
    if mode == 'objects':
        tiles, used = look_objects(run, frames, **kw)
    elif mode == 'region':
        tiles, used = look_region(run, frames, **kw)
    elif mode == 'frames':
        tiles, used = look_frames(run, frames, **kw)
    elif mode == 'assets':
        tiles, used = look_assets(run, frames, **kw)
    elif mode == 'overlay':
        tiles, used = look_overlay(run, frames, **kw)
    else:
        tiles, used = look_point(run, frames, **kw)
    if not tiles:
        raise LookError(f'nothing to show: {used}')
    d, n = run / 'outputs' / 'look', 1
    stem = f'{name}_{mode}' if name else f'look_{mode}'
    while (d / f'{stem}_v{n:03d}.jpg').exists():
        n += 1
    out = d / f'{stem}_v{n:03d}.jpg'
    size = _sheet(tiles, out)
    rel = str(out.relative_to(run))
    RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)('specs', f'look_{mode}', output=rel, tiles=len(tiles), size_px=list(size))
    return {'sheet': rel, 'size_px': list(size), 'tiles': len(tiles), 'views': used}


def main():
    ap = argparse.ArgumentParser(description='One compact image sheet per visual question')
    ap.add_argument('--run', required=True)
    sub = ap.add_subparsers(dest='mode', required=True)
    o = sub.add_parser('objects', help='named vehicles or street objects in the views that see them best')
    o.add_argument('--names', nargs='+', required=True)
    o.add_argument('--views', type=int, default=3)
    o.add_argument('--render', help='a render or preview version to crop beside the source, e.g. preview_v003')
    o.add_argument('--spec', help='vehicle spec (default: the newest recipe\'s)')
    o.add_argument('--street', help='street spec (default: the newest recipe\'s)')
    o.add_argument('--name')
    r = sub.add_parser('region', help='a zoomed pixel box with a labelled pixel grid')
    r.add_argument('--view', nargs=6, action='append', required=True, metavar=('CAMERA', 'FRAME', 'X0', 'Y0', 'X1', 'Y1'))
    r.add_argument('--grid', type=int, help='grid step in source pixels (default: about 10 lines across)')
    r.add_argument('--render')
    r.add_argument('--name')
    p = sub.add_parser('point', help='a 3D point in the views that see it')
    p.add_argument('--xyz', nargs=3, type=float, action='append', required=True)
    p.add_argument('--views', type=int, default=4)
    p.add_argument('--name')
    fr = sub.add_parser('frames', help='whole source frames beside a render\'s')
    fr.add_argument('--view', nargs=2, action='append', required=True, metavar=('CAMERA', 'FRAME'))
    fr.add_argument('--render', required=True)
    fr.add_argument('--name')
    asx = sub.add_parser('assets', help='vehicles beside their SAM3D candidates')
    asx.add_argument('--names', nargs='+', required=True)
    asx.add_argument('--candidates', type=int, default=3)
    asx.add_argument('--sam3d', help='sam3d-frames output (default: the newest)')
    asx.add_argument('--extra', nargs='*', default=[], help='generated asset folders to show too')
    asx.add_argument('--name')
    ov = sub.add_parser('overlay', help='your spec geometry drawn onto source frames')
    ov.add_argument('--view', nargs=2, action='append', required=True, metavar=('CAMERA', 'FRAME'))
    ov.add_argument('--geometry', nargs='+', required=True, help='street spec, boundaries, inventory, composites, points, vehicle spec')
    ov.add_argument('--name')
    a = ap.parse_args()
    require_project(a.run)
    if a.mode == 'frames':
        kw = dict(views=[(v[0], int(v[1])) for v in a.view], render=a.render)
    elif a.mode == 'assets':
        kw = dict(names=a.names, candidates=a.candidates, sam3d=a.sam3d, extra=a.extra)
    elif a.mode == 'overlay':
        kw = dict(views=[(v[0], int(v[1])) for v in a.view], geometry=a.geometry)
    elif a.mode == 'objects':
        kw = dict(names=a.names, views=a.views, render=a.render, spec=a.spec, street=a.street)
    elif a.mode == 'region':
        kw = dict(views=[(v[0], int(v[1]), *map(float, v[2:])) for v in a.view], grid=a.grid, render=a.render)
    else:
        kw = dict(points=a.xyz, views=a.views)
    try:
        print(json.dumps(look(a.run, a.mode, a.name, **kw), indent=1))
    except LookError as e:
        sys.exit(f'astra look: {e}')


if __name__ == '__main__':
    main()
