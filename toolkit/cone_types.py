"""cones: each street cone's type (cone, post, drum) from its annotated box, with the photos to check it (feature
cone_types).

    python -m toolkit.cone_types --run RUN_DIR --spec derived/static/street_specs_vNNN.json --out derived/static/cones_vNNN.json

Datasets label every road-work cone, post and drum a traffic cone. For every street-spec object of kind `cone`: its
annotated box (`annotation_instance`, the corrected annotations' median size), the type the box gives (box_type: POST_MIN_H
or taller a post, DRUM_MIN_W or wider and lower a drum, else a cone; without a box, its height), the spec's own `type` if
it has one, and the type the build will use (the spec's, else the box's). A review sheet (<out stem>_review.jpg) shows
each cone in the nearest photo that sees it 3-20 m away, grouped by type: set `type` in the street spec where the photo
shows another. Never overwrites.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.cone_types'
FEATURE = 'cone_types'
TYPES = ('cone', 'post', 'drum')
POST_MIN_H, DRUM_MIN_W = 1.1, 0.5  # as the build (blender_modules/cone_types_v001.py)


class ConesError(RuntimeError):
    pass


def box_type(size_wlh):
    w, l, h = size_wlh
    if h >= POST_MIN_H:
        return 'post'
    if max(w, l) >= DRUM_MIN_W:
        return 'drum'
    return 'cone'


def annotated_sizes(run):
    """{instance token: median size_wlh} of the corrected annotations."""
    by = {}
    for a in json.loads((pathlib.Path(run) / 'derived/geometry/annotations_v001.json').read_text())['annotations']:
        by.setdefault(a['instance_token'], []).append(a['size_wlh'])
    return {t: np.median(v, 0).tolist() for t, v in by.items()}


def rows(run, spec):
    sizes = annotated_sizes(run)
    out = []
    for o in spec.get('objects', []):
        if not isinstance(o, dict) or o.get('kind') != 'cone':
            continue
        tok = o.get('annotation_instance') if isinstance(o.get('annotation_instance'), str) else None
        box = sizes.get(tok)
        by_box = box_type(box) if box else ('post' if (o.get('height') or 0) >= POST_MIN_H else 'cone')
        out.append({'id': o.get('id'), 'annotation_instance': tok, 'location': o.get('location'), 'height_m': o.get('height'),
                    'box_wlh': [round(x, 3) for x in box] if box else None, 'box_type': by_box, 'spec_type': o.get('type'),
                    'build_type': o.get('type') if o.get('type') in TYPES else by_box,
                    'disagrees': o.get('type') in TYPES and o.get('type') != by_box})
    return out


def review_sheet(run, cones, path, tile=240, cols=6):
    """Each cone in the nearest photo that sees it 3-20 m away, grouped by the type the build will use."""
    from PIL import Image, ImageDraw
    from toolkit.review import _font
    cams = json.loads((pathlib.Path(run) / 'derived/cameras/camera_specs_v001.json').read_text())
    frames = [(n, f, c['width'], c['height']) for n, c in cams['cameras'].items() for f in c['frames']]
    tiles = []
    for t in TYPES:
        for r in [r for r in cones if r['build_type'] == t]:
            if not r['location']:
                continue
            loc = np.array(r['location'], float)
            h = float(r['height_m'] or 1.0)
            pts = np.array([loc, loc + [0, 0, h]])
            best = None
            for name, f, W, H in frames:
                T = np.array(f['world_from_cv'], float)
                M = np.linalg.inv(T)
                c = pts @ M[:3, :3].T + M[:3, 3]
                if (c[:, 2] < 1).any():
                    continue
                K = np.array(f['K'], float)
                uv = c[:, :2] / c[:, 2:3] @ K[:2, :2].T + K[:2, 2]
                if uv[:, 0].min() < 0 or uv[:, 1].min() < 0 or uv[:, 0].max() >= W or uv[:, 1].max() >= H:
                    continue
                d = float(np.linalg.norm(loc[:2] - T[:2, 3]))
                if 3 <= d <= 20 and (best is None or d < best[0]):
                    best = (d, f, uv)
            im = Image.new('RGB', (tile, tile), (30, 30, 30))
            if best:
                d, f, uv = best
                ph = Image.open(pathlib.Path(run) / 'data' / f['filename']).convert('RGB')
                cx, cy = uv.mean(0)
                half = max(30, int(abs(uv[0, 1] - uv[1, 1]) * 0.9))
                im = ph.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).resize((tile, tile))
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, tile, 40], fill=(0, 0, 0))
            col = (255, 80, 80) if r['disagrees'] else (255, 230, 0)
            dr.text((4, 2), f'{r["build_type"].upper()} {r["id"]}', fill=col, font=_font(14))
            box = 'x'.join(f'{x:g}' for x in r['box_wlh']) if r['box_wlh'] else 'no box'
            dr.text((4, 21), f'box {box} m' + (f', spec {r["spec_type"]}' if r['spec_type'] else ''), fill=(255, 255, 255), font=_font(12))
            tiles.append(im)
    if not tiles:
        return False
    n = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * tile, n * tile), (20, 20, 20))
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % cols) * tile, (k // cols) * tile))
    sheet.save(path, quality=86)
    return True


def cones(run_dir, spec_rel, out_rel):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    if not feature_enabled(FEATURE, run):
        raise ConesError(f'`astra cones` is not part of this trial\'s toolkit version ({FEATURE} is off)')
    out = run / out_rel
    if out.exists():
        raise ConesError(f'{out_rel} exists; never overwrite: choose a new version')
    r = rows(run, json.loads((run / spec_rel).read_text()))
    counts = {t: sum(x['build_type'] == t for x in r) for t in TYPES}
    report = {'producer': PRODUCER, 'spec': spec_rel, 'counts': counts, 'disagreeing': [x['id'] for x in r if x['disagrees']], 'cones': r}
    sheet = out.with_name(out.stem + '_review.jpg')
    report['review_sheet'] = sheet.name if review_sheet(run, r, sheet) else None
    write_new_json(out, report)
    log('specs', 'cone_types', out=out_rel, **counts, disagreeing=len(report['disagreeing']))
    return report


def main():
    ap = argparse.ArgumentParser(description='Each annotated cone\'s type (cone, post, drum) from its box, with photo crops')
    ap.add_argument('--run', required=True)
    ap.add_argument('--spec', required=True, help='the street spec')
    ap.add_argument('--out', required=True, help='e.g. derived/static/cones_v001.json')
    a = ap.parse_args()
    require_project(a.run)
    try:
        r = cones(a.run, a.spec, a.out)
    except ConesError as e:
        sys.exit(f'astra cones: {e}')
    print(json.dumps({'out': a.out, 'counts': r['counts'], 'disagreeing': r['disagreeing'], 'review_sheet': r['review_sheet']}, indent=1))


if __name__ == '__main__':
    main()
