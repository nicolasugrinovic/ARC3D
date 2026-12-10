"""colors: how close each building's colours are to the source photos (feature astra_colors).

    python -m toolkit.colors --run RUN_DIR --buildings derived/buildings/building_inventory_vNNN.json
                             [--render preview_vNNN] [--views 3] [--name facades]
    python -m toolkit.colors --run RUN_DIR --regions road rail skyline [--render preview_vNNN]
                             [--gains derived/light/camera_gains_vNNN.json] [--far-context derived/buildings/far_context_vNNN.json]

The audit does not judge buildings, and buildings can come out much less saturated than the source. This gives a
measured signal per building and side: each side (front, the two ends, the back; front_start_xy, front_tangent_xy,
width_m, base_z, height_m; above max(2.5 m, a quarter of its height), to leave out cars and people,
and inside the outer tenth of its width) is projected into the source views that face it, nearest first (one per
camera; a view counts where the facade covers MIN_COVER of the photo or half of the facade is in it; views where the
camera looks at it within NEAR_COS of head-on first, slanted ones only for a facade no camera faces; the facade is
clipped to the photo, so a close view that it overflows counts; at least MIN_CLEAR of its pixels free of objects).
Nearest first because a near building fills the picture: a near facade measured from far away can read dark and keep
a wrong brick. Pixels of cars, trees, poles and other objects (outdoor3D's masks) are left out. In each view
the median colour of the facade's pixels is measured in the source image and, with --render, in the same pixels of
that render or preview (the comparison that counts: same light, same place). Colours are compared in CIE Lab: the
colour difference (delta E), the saturation (chroma) and the lightness. The spec's own wall colour (linear, as the
build uses it) is converted to sRGB and reported beside them; light and shading differ, so treat it as a hint.
Writes derived/colors/<name>_colors_vNNN.json and one sheet .jpg (source crop | render crop | swatches source, render,
spec, per building, worst first), never overwriting, and logs to logs/main_logs.txt. Inside a trial the feature
`astra_colors` switches it (toolkit.runtime.feature_enabled).

Regions (feature measured_colors): `--regions` measures the road, the railings (fence and barrier
masks) and the far context blocks (where SAM3 sees no sky) instead of the buildings, in every fourth keyframe of every
camera, after each photo's gains (astra camera-gains: the reference camera's exposure), and with --render in the same
pixels of the render (toolkit/measured_colors.py regions()): the photo's colour per region (linear, for the street
spec's colours), the render's, their difference with the camera's gain put back on the render, and photo / render
(the road's: how far the render's exposure is off, the recipe's exposure_offset in stops is its log2).
"""
import argparse
import json
import pathlib
import sys

import numpy as np

from toolkit import photo_stats as ps
from toolkit.look import Frames, _crop_box, _sheet, _source, _tile, render_path
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.colors'
FEATURE = 'astra_colors'
SWATCH = (120, 120)
MIN_COVER, NEAR_COS, MIN_CLEAR = 0.02, 0.3, 0.5  # facade covers 2 % of the photo; camera within ~73 deg of head-on;
# half of the facade's pixels free of cars, trees and poles
OCCLUDERS = tuple(o for o in ps.OBJECTS if o not in ('building', 'wall', 'house'))


class ColorsError(RuntimeError):
    pass


def _lab(rgb255):
    import cv2
    a = np.array(rgb255, np.float32).reshape(1, -1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def _srgb(linear):
    c = np.clip(np.array(linear, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055) * 255


SIDES = ('front', 'start', 'end', 'back')


def side_quads(b):
    """The measured part of each side of a building: {side: (4 world corners, outward normal)}, front first; `start` is
    the end wall at front_start_xy, `end` the one width_m along front_tangent_xy (the spec's side_colors names)."""
    if b.get('kind') != 'building':
        return {}
    s, t, n = np.array(b['front_start_xy'], float), np.array(b['front_tangent_xy'], float), np.array(b['inward_xy'], float)
    w, d, h, z = b['width_m'], b['depth_m'], b['height_m'], b['base_z']
    lo = z + max(2.5, h / 4)
    if lo >= z + h - 0.5:
        return {}
    quad = lambda p, q: np.array([[*p, lo], [*q, lo], [*q, z + h], [*p, z + h]])  # noqa: E731
    if b.get('footprint_xy'):  # a polygon's edges; the front first, `end` next, `start` last, the longest other `back`
        p = np.array(b['footprint_xy'], float)
        k = len(p)
        c = p.mean(0)
        names = {0: 'front', 1: 'end', k - 1: 'start'}
        rest = [i for i in range(k) if i not in names]
        if rest:
            names[max(rest, key=lambda i: np.linalg.norm(p[(i + 1) % k] - p[i]))] = 'back'
        out = {}
        for i, name in sorted(names.items()):
            a, e = p[i], p[(i + 1) % k]
            out_n = np.array([(e - a)[1], -(e - a)[0]]) / max(np.linalg.norm(e - a), 1e-9)
            if out_n @ (a - c) < 0:
                out_n = -out_n
            out[name] = (quad(a + (e - a) * .1, a + (e - a) * .9), out_n)
        return out
    return {'front': (quad(s + t * w * .1, s + t * w * .9), -n),
            'start': (quad(s + n * d * .1, s + n * d * .9), -t),
            'end': (quad(s + t * w + n * d * .1, s + t * w + n * d * .9), t),
            'back': (quad(s + n * d + t * w * .1, s + n * d + t * w * .9), n)}


def facade_quad(b):
    """The measured part of a building's front facade: 4 world corners and its outward normal, or None."""
    return side_quads(b).get('front')


def _clip_near(c, near=1.0):
    """The polygon (camera coordinates, in order) clipped to depth >= near."""
    out = []
    for p, q in zip(c, np.roll(c, -1, 0)):
        if p[2] >= near:
            out.append(p)
        if (p[2] >= near) != (q[2] >= near):
            out.append(p + (q - p) * (near - p[2]) / (q[2] - p[2]))
    return np.array(out)


def _views(frames, quad, normal, n, allowed=None, clear=None):
    """Up to n views [(frame, polygon in pixels)], one per camera, nearest first (see the module's doc); `clear(f, poly)`:
    the share of the facade's pixels free of objects, at least MIN_CLEAR."""
    import cv2
    best, slanted = {}, {}
    a, b = quad[0, :2], quad[1, :2]
    for f in frames.frames.values():
        if allowed and not allowed(f):
            continue
        cam = -f['R'].T @ f['T']
        if np.dot(cam[:2] - quad.mean(0)[:2], normal) <= 0:
            continue  # the camera is behind the facade
        axis = f['R'][2, :2] / max(np.linalg.norm(f['R'][2, :2]), 1e-9)
        pick = best if -np.dot(axis, normal) >= NEAR_COS else slanted  # slanted: looking along the facade
        c = _clip_near(quad @ f['R'].T + f['T'])
        if len(c) < 3:
            continue
        q = c @ f['Kmat'].T
        poly = (q[:, :2] / q[:, 2:3]).astype(np.float32)
        area = abs(cv2.contourArea(poly))
        frame_box = np.array([[0, 0], [f['width'], 0], [f['width'], f['height']], [0, f['height']]], np.float32)
        inter, clipped = cv2.intersectConvexConvex(poly, frame_box)  # a quad seen from in front is convex
        if clipped is None or inter < 400 or (inter < MIN_COVER * f['width'] * f['height'] and inter < 0.5 * area):
            continue
        k = np.clip(np.dot(cam[:2] - a, b - a) / max(np.dot(b - a, b - a), 1e-9), 0, 1)
        dist = float(np.linalg.norm(cam[:2] - (a + k * (b - a))))
        if (f['camera'] not in pick or dist < pick[f['camera']][0]) and (clear is None or clear(f, clipped.reshape(-1, 2)) >= MIN_CLEAR):
            pick[f['camera']] = (dist, f, clipped.reshape(-1, 2))
    return [v[1:] for v in sorted((best or slanted).values(), key=lambda v: v[0])[:n]]


def _median_in(img, uv, scale=1.0, keep=None):
    """Median colour of the pixels inside polygon uv (and in `keep`, a bool array of any size) and their count."""
    from PIL import Image, ImageDraw
    mask = Image.new('L', img.size, 0)
    ImageDraw.Draw(mask).polygon([tuple(p * scale) for p in uv], fill=255)
    m = np.asarray(mask) > 0
    if keep is not None:
        m &= np.asarray(Image.fromarray(keep).resize(img.size, Image.NEAREST))
    px = np.asarray(img)[m]
    return (np.median(px, 0), int(m.sum())) if len(px) >= 50 else (None, int(m.sum()))


def _clear(run, steps, f, cache={}):
    """The photo's pixels that are not a car, tree, pole or other object (outdoor3D's masks, at ps.STEP), or None."""
    key = (str(run), f['camera'], f['index'], OCCLUDERS)
    if key not in cache:
        step = steps.get((f['camera'], f['index']))
        blocked = ps.mask(run, f['camera'], step, OCCLUDERS) if step else None
        cache[key] = None if blocked is None else ~blocked
    return cache[key]


def _clear_share(keep, f, poly):
    """The share of polygon poly's pixels (in the photo) that `keep` marks free."""
    if keep is None:
        return 1.0
    from PIL import Image, ImageDraw
    h, w = keep.shape
    m = Image.new('L', (w, h), 0)
    ImageDraw.Draw(m).polygon([(x * w / f['width'], y * h / f['height']) for x, y in poly], fill=255)
    m = np.asarray(m) > 0
    return float(keep[m].mean()) if m.any() else 0.0


def _side_row(run, frames, steps, b, side, quad, normal, render, views, allowed):
    """One side of one building measured in its nearest clear views (a row), or None for an unseen end or back."""
    from PIL import Image, ImageDraw
    chosen = _views(frames, quad, normal, views, allowed, lambda f, poly: _clear_share(_clear(run, steps, f), f, poly))
    if not chosen:
        return {'id': b['id'], 'side': side, 'views': 0, 'status': 'no view sees its facade' + (f' in {render}' if render else '')} \
            if side == 'front' else None
    src, ren, used, crops = [], [], [], None
    for f, uv in chosen:
        img = _source(run, f)
        keep = _clear(run, steps, f)
        s_med, npx = _median_in(img, uv, keep=keep)
        if s_med is None:
            continue
        r_med = None
        if render:
            rp, scale = render_path(run, render, f)
            r_img = Image.open(rp).convert('RGB')
            r_med, _ = _median_in(r_img, uv, scale, keep)
        src.append(s_med)
        ren.append(r_med)
        used.append({'camera': f['camera'], 'frame': f['index'], 'pixels': npx,
                     'distance_m': round(float(np.linalg.norm((-f['R'].T @ f['T'])[:2] - quad.mean(0)[:2])), 1)})
        if crops is None:
            box = _crop_box(*uv.min(0), *uv.max(0), f, margin=0.15)
            sc = img.crop(box)
            ImageDraw.Draw(sc).polygon([(x - box[0], y - box[1]) for x, y in uv], outline=(0, 255, 120))
            crops = [sc]
            if render:
                crops.append(r_img.crop([round(v * scale) for v in box]))
    if not src:
        return {'id': b['id'], 'side': side, 'views': 0, 'status': 'facade too small in every view'} if side == 'front' else None
    s = np.median(src, 0)
    spec_color = (b.get('side_colors') or {}).get(side, b.get('brick_color'))
    lab_s = _lab(s)[0]
    row = {'id': b['id'], 'side': side, 'views': len(used), 'used': used, 'source_srgb': s.round(1).tolist(),
           'source_lab': lab_s.round(2).tolist(), 'source_chroma': round(float(np.hypot(*lab_s[1:])), 2)}
    if render and all(r is not None for r in ren):
        r = np.median(ren, 0)
        lab_r = _lab(r)[0]
        row.update(render_srgb=r.round(1).tolist(), render_lab=lab_r.round(2).tolist(),
                   render_chroma=round(float(np.hypot(*lab_r[1:])), 2),
                   delta_e_render_source=round(float(np.linalg.norm(lab_r - lab_s)), 2),
                   lightness_render_minus_source=round(float(lab_r[0] - lab_s[0]), 2))
    if spec_color:
        lab_p = _lab(_srgb(spec_color))[0]
        row.update(spec_color_linear=spec_color, spec_srgb=_srgb(spec_color).round(1).tolist(),
                   spec_chroma=round(float(np.hypot(*lab_p[1:])), 2),
                   delta_e_spec_source=round(float(np.linalg.norm(lab_p - lab_s)), 2))
    row['crops'] = crops
    return row


def colors(run, buildings, render=None, views=3):
    from PIL import Image
    frames = Frames(run)
    steps = {(c, f['index']): s for c, f, s in ps.keyframes(run)}
    inv = json.loads((run / buildings).read_text())
    allowed = (lambda f: render_path(run, render, f)[0] is not None) if render else None
    rows, tiles = [], []
    for item in inv['objects']:
        b = json.loads((run / item['path']).read_text())
        for side, (quad, normal) in side_quads(b).items():
            row = _side_row(run, frames, steps, b, side, quad, normal, render, views, allowed)
            if row is not None:
                rows.append(row)
    key = 'delta_e_render_source' if render else 'delta_e_spec_source'
    measured = sorted([r for r in rows if key in r], key=lambda r: -r[key])
    for r in measured:
        sw = [Image.new('RGB', SWATCH, tuple(int(v) for v in r[k])) for k in ('source_srgb', 'render_srgb', 'spec_srgb') if k in r]
        cap = [f'{r["id"]} {r["side"]} · {key.replace("delta_e_", "dE ").replace("_", " ")} {r[key]:.1f}',
               f'chroma source {r["source_chroma"]:.1f}' + (f' / render {r["render_chroma"]:.1f}' if 'render_chroma' in r else '')
               + (f' / spec {r["spec_chroma"]:.1f}' if 'spec_chroma' in r else '') + '  (swatches: source, render, spec)']
        tiles.append(_tile(r.pop('crops') + sw, cap, size=(780, 260)))
    for r in rows:
        r.pop('crops', None)
    mean = lambda k: round(float(np.mean([r[k] for r in measured if k in r])), 2) if any(k in r for r in measured) else None  # noqa: E731
    ids = {r['id'] for r in rows}
    summary = {'buildings_measured': len({r['id'] for r in measured}), 'buildings_unmeasured': len(ids - {r['id'] for r in measured}),
               'sides_measured': len(measured),
               'mean_source_chroma': mean('source_chroma'), 'mean_render_chroma': mean('render_chroma'),
               'mean_spec_chroma': mean('spec_chroma'), 'mean_delta_e': mean(key),
               'worst': [{'id': r['id'], 'side': r['side'], key: r[key]} for r in measured[:5]]}
    return {'producer': PRODUCER, 'buildings': buildings, 'render': render, 'summary': summary, 'rows': rows,
            'method': __doc__.split('\n\n')[2].replace('\n', ' ')}, tiles


def run_cli(run_dir, buildings, render=None, views=3, name=None):
    run = pathlib.Path(run_dir).resolve()
    if not feature_enabled(FEATURE, run):
        raise ColorsError(f'`astra colors` is not part of this trial\'s toolkit version ({FEATURE} is off)')
    if render and not (run / 'outputs' / 'comparisons' / render).is_dir() and not (run / 'outputs' / 'frames' / render).is_dir():
        raise ColorsError(f'no render or preview {render} in outputs/comparisons or outputs/frames')
    report, tiles = colors(run, buildings, render, views)
    d, n = run / 'derived' / 'colors', 1
    d.mkdir(parents=True, exist_ok=True)
    stem = f'{name or "buildings"}_colors'
    while (d / f'{stem}_v{n:03d}.json').exists():
        n += 1
    out = d / f'{stem}_v{n:03d}.json'
    write_new_json(out, report)
    sheet = None
    if tiles:
        sheet = out.with_suffix('.jpg')
        _sheet(tiles, sheet)
    rel = str(out.relative_to(run))
    summary = {'json': rel, 'sheet': str(sheet.relative_to(run)) if sheet else None, **report['summary']}
    RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)('fix' if render else 'specs', 'colors', output=rel,
                                                      **{k: v for k, v in summary.items() if k not in ('json', 'worst')})
    return summary


def run_regions(run_dir, names, render=None, gains=None, far_context=None, name=None):
    from toolkit import camera_gains, measured_colors
    run = pathlib.Path(run_dir).resolve()
    if not feature_enabled('measured_colors', run):
        raise ColorsError('--regions is not part of this trial\'s toolkit version (measured_colors is off)')
    if 'skyline' in names and not far_context:
        raise ColorsError('--regions skyline needs --far-context (astra skyline\'s far context file)')
    report = {'producer': PRODUCER, 'render': render, 'gains': gains, 'far_context': far_context,
              'regions': measured_colors.regions(run, names, render, camera_gains.load(run, gains) if gains else None, far_context)}
    road = report['regions'].get('road', {})
    if road.get('photo_over_render'):
        report['exposure_offset_stops'] = round(float(np.log2(max(np.mean(road['photo_over_render']), 1e-3))), 3)
    d, n = run / 'derived' / 'colors', 1
    d.mkdir(parents=True, exist_ok=True)
    while (d / f'{name or "regions"}_colors_v{n:03d}.json').exists():
        n += 1
    out = d / f'{name or "regions"}_colors_v{n:03d}.json'
    write_new_json(out, report)
    rel = str(out.relative_to(run))
    summary = {'json': rel, 'exposure_offset_stops': report.get('exposure_offset_stops'),
               **{k: {x: v.get(x) for x in ('views', 'photo_linear', 'render_linear', 'mean_delta_e')} for k, v in report['regions'].items()}}
    RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)('fix' if render else 'specs', 'colors_regions', output=rel,
                                                      regions=list(names), exposure_offset_stops=summary['exposure_offset_stops'])
    return summary


def main():
    ap = argparse.ArgumentParser(description='Building colours against the source photos (and a render)')
    ap.add_argument('--run', required=True)
    ap.add_argument('--buildings', help='building inventory, relative to the run folder')
    ap.add_argument('--regions', nargs='+', choices=['road', 'rail', 'skyline'],
                    help='these regions instead of the buildings')
    ap.add_argument('--gains', help='astra camera-gains\' file (with --regions)')
    ap.add_argument('--far-context', help='astra skyline\'s far context file (--regions skyline)')
    ap.add_argument('--render', help='a render or preview version to measure in the same pixels, e.g. preview_v003')
    ap.add_argument('--views', type=int, default=3)
    ap.add_argument('--name')
    a = ap.parse_args()
    require_project(a.run)
    try:
        if a.regions:
            print(json.dumps(run_regions(a.run, a.regions, a.render, a.gains, a.far_context, a.name), indent=1))
        elif not a.buildings:
            raise ColorsError('give --buildings (or --regions)')
        else:
            print(json.dumps(run_cli(a.run, a.buildings, a.render, a.views, a.name), indent=1))
    except ColorsError as e:
        sys.exit(f'astra colors: {e}')


if __name__ == '__main__':
    main()
