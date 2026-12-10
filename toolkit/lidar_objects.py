"""lidar_objects: every static LiDAR cluster above the ground, and the ones nothing in the scene explains (feature
lidar_objects).

    python -m toolkit.lidar_objects --run RUN_DIR --spec derived/static/street_specs_vNNN.json
        --out derived/static/lidar_objects_vNNN.json [--scene outputs/validation/scene_boxes_<build version>.json]

Clusters: the fused static LiDAR (ingest removed the annotated objects) above the measured ground, within REACH_M of the
drive (street-candidates' corridor, which stays as it is): points MIN_H_M and higher in CELL_M cells, joined where cells
touch; then again with the points LOW_BAND_M only, so a low thing under a tree crown or beside a wall (a hydrant, a
bucket) is its own cluster, kept where its first-pass cluster is a crown, a wall or a structure.
Kinds by shape (the cluster's length and width along its main axis, its height above the ground): wall (long, thin and
tall: a building's face), structure (long, wide and tall: buildings, rows of crowns), line (long and thin, not tall:
railings, fences, tape, barrier rows), post (narrow and tall: meters, signs, bollards, poles), crown (tall and wide: a
tree), low (lower than LOW_BAND_M[1]: hydrants, buckets, bins, machines, blocks).
Explained: a cluster with EXPLAINED_SHARE of its points over something in the scene: an annotated object's box (grown
BOX_GROW_M), a street-spec object (its location within its radius: a tree's crown, else OBJECT_RADIUS_M; a tree explains
a cluster lower than TRUNK_ONLY_BELOW_M only at its trunk; vegetation kinds:
a hedge's or grass area's outline, or a hedge's line and depth, and a shrub's own radius, each grown BOX_GROW_M), or a built
object's footprint (the build's scene boxes: every top-level object's hull; the ground, the sky, water and anything
larger than HUGE_M2 left out). Walls and structures are the buildings' business: listed, never reported.
Writes the clusters with their kind, size, place, points and what explains them (--out), and a review sheet of the
unexplained ones, biggest first (<out stem>_review.jpg): each in the nearest photo that sees it, its box drawn. Never
overwrites. The audit runs the same check on the built scene (reported only).
"""
import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np

from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.lidar_objects'
FEATURE = 'lidar_objects'
MIN_H_M = 0.3                # raised curbs and medians (0.15-0.25 m) are ground
LOW_BAND_M = (0.3, 1.7)
CELL_M, LOW_CELL_M = 0.15, 0.12
MIN_POINTS = 15
REACH_M = 20.0
BOX_GROW_M = 0.3
OBJECT_RADIUS_M = {'lamp': 0.6, 'signal': 0.6, 'parking_sign': 0.6, 'alarm': 0.6, 'hydrant': 0.5, 'cone': 0.5, 'mailbox': 0.6,
                   'bin': 0.6, 'bike_dock': 1.5}
DEFAULT_RADIUS_M = 1.0
EXPLAINED_SHARE = 0.5
HUGE_M2 = 3000.0
NOT_EXPLAINING = ('road', 'pavement', 'sidewalk', 'crosswalk', 'terrain', 'ground', 'plaza', 'curb', 'kerb', 'lane', 'asphalt',
                  'water', 'harbor', 'harbour', 'sky', 'skydome', 'horizon', 'markings', 'camera', 'cam')
SHEET_MAX = 24
TRUNK_ONLY_BELOW_M, TRUNK_RADIUS_M = 2.0, 0.6


class ObjectsError(RuntimeError):
    pass


def _near_line(line, half):
    """inside(xy): the points within `half` of the polyline `line`."""
    L = np.asarray(line, float)

    def inside(xy):
        d = np.full(len(xy), np.inf)
        for a, b in zip(L[:-1], L[1:]):
            ab = b - a
            t = np.clip(((xy - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
            d = np.minimum(d, np.linalg.norm(xy - (a + t[:, None] * ab), axis=1))
        return d <= half
    return inside


def _in_area(outline, grow):
    """inside(xy): the points in the polygon `outline` or within `grow` of its edge."""
    from matplotlib.path import Path
    P = np.asarray(outline, float)
    path, edge = Path(P), _near_line(np.vstack([P, P[:1]]), grow)
    return lambda xy: path.contains_points(xy) | edge(xy)


def vegetation_shape(o):
    """What a street-spec hedge, shrub or grass area covers from above, or None."""
    kind = o.get('kind')
    if kind in ('hedge', 'grass') and len(o.get('outline_xy') or []) >= 3:
        return _in_area(o['outline_xy'], BOX_GROW_M)
    if kind == 'hedge' and len(o.get('line_xy') or []) >= 2:
        return _near_line(o['line_xy'], float(o.get('depth_m') or 0.6) / 2 + BOX_GROW_M)
    if kind == 'shrub' and o.get('location') and o.get('radius'):
        return (np.array(o['location'][:2], float), float(o['radius']) + BOX_GROW_M)
    return None


def _named(name, words):
    text = re.sub(r'[^a-z]+', '_', name.lower())
    return any(re.search(rf'(^|_){w}s?(_|$)', text) for w in words)


def _components(xy, cell):
    """Labels of the points by connected cells (8-neighbour) on a grid of `cell`."""
    from scipy import ndimage
    ij = np.floor((xy - xy.min(0)) / cell).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    lab, _ = ndimage.label(grid, structure=np.ones((3, 3), bool))
    return lab[ij[:, 0], ij[:, 1]]


def _shape(P, h):
    """Length and width along the cluster's main axis (from its cells), its height above the ground, its centre and axis."""
    xy = P[:, :2]
    c = xy.mean(0)
    if len(xy) >= 3:
        w, v = np.linalg.eigh(np.cov((xy - c).T))
        axis = v[:, int(np.argmax(w))]
    else:
        axis = np.array([1.0, 0.0])
    side = np.array([-axis[1], axis[0]])
    a, b = (xy - c) @ axis, (xy - c) @ side
    return float(np.ptp(a)) + CELL_M, float(np.ptp(b)) + CELL_M, float(h.max()), c, axis, (a.min(), a.max(), b.min(), b.max())


def kind_of(length, width, height):
    if length >= 8 and height >= 3:
        return 'wall' if width <= 2.0 else 'structure'
    if length >= 2.5 and width <= 0.6 and height < 2.5:
        return 'line'
    if max(length, width) <= 0.8 and height >= 0.9:
        return 'post'
    if height >= 2.5:
        return 'crown' if max(length, width) >= 1.0 else 'post'
    if height < LOW_BAND_M[1]:
        return 'low'
    return 'other'


def clusters(run):
    """[{points (n, 3), heights}, ...] of the static LiDAR above the ground near the drive, both passes."""
    from scipy.spatial import cKDTree
    from toolkit.sidewalks import Ground
    from toolkit.street_candidates import drive_corridor
    world = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    pts = np.load(run / 'derived/geometry/static_fused_v001.npz')['points'].astype(float)
    near = cKDTree(drive_corridor(world)).query(pts[:, :2], distance_upper_bound=REACH_M)[0] < REACH_M
    pts = pts[near]
    G = Ground(run)
    h = pts[:, 2] - G.z(pts[:, 0], pts[:, 1])
    keep = (h >= MIN_H_M) & (h < 40)
    pts, h = pts[keep], h[keep]
    out = []
    if not len(pts):
        return out
    lab = _components(pts[:, :2], CELL_M)
    first = {}
    for k in np.unique(lab):
        m = lab == k
        if m.sum() < MIN_POINTS:
            continue
        L, W, H, c, axis, ext = _shape(pts[m], h[m])
        kd = kind_of(L, W, H)
        first[k] = kd
        out.append({'pass': 'all', 'P': pts[m], 'h': h[m], 'length_m': L, 'width_m': W, 'height_m': H, 'centre': c, 'axis': axis,
                    'extent': ext, 'kind': kd})
    low = (h >= LOW_BAND_M[0]) & (h <= LOW_BAND_M[1])
    if low.sum():
        lab2 = _components(pts[low, :2], LOW_CELL_M)
        parent = lab[low]
        for k in np.unique(lab2):
            m = lab2 == k
            if m.sum() < MIN_POINTS:
                continue
            par = np.bincount(parent[m]).argmax()
            if first.get(par) not in ('crown', 'wall', 'structure'):
                continue  # the first pass has it already
            P, hh = pts[low][m], h[low][m]
            L, W, H, c, axis, ext = _shape(P, hh)
            if max(L, W) > 4.0:
                continue  # a wall's foot or a hedge, not an object
            # its real top: the first pass's points over its footprint up to 2.5 m (a hydrant's cap, a sign under a crown)
            out.append({'pass': 'low', 'P': P, 'h': hh, 'length_m': L, 'width_m': W, 'height_m': H, 'centre': c, 'axis': axis,
                        'extent': ext, 'kind': kind_of(L, W, H)})
    return out


class Explainers:
    """What can explain a cluster: annotated boxes, street-spec objects, built objects' footprints."""

    def __init__(self, run, spec, scene):
        from matplotlib.path import Path
        self.shapes = []  # (label, Path, (centre, radius) or inside(xy), z range or None, trunk)
        ann = json.loads((run / 'derived/geometry/annotations_v001.json').read_text())['annotations']
        by = {}
        for a in ann:
            by.setdefault(a['instance_token'], []).append(a)
        for tok, rows in by.items():
            for r in rows[::max(len(rows) // 8, 1)]:
                w, l, hgt = r['size_wlh']
                wq, xq, yq, zq = r['rotation_wxyz']
                yaw = math.atan2(2 * (wq * zq + xq * yq), 1 - 2 * (yq * yq + zq * zq))
                cx, cy = r['translation_local'][:2]
                ca, sa = math.cos(yaw), math.sin(yaw)
                corners = [(cx + ca * x - sa * y, cy + sa * x + ca * y) for x, y in
                           ((l / 2 + BOX_GROW_M, w / 2 + BOX_GROW_M), (-l / 2 - BOX_GROW_M, w / 2 + BOX_GROW_M),
                            (-l / 2 - BOX_GROW_M, -w / 2 - BOX_GROW_M), (l / 2 + BOX_GROW_M, -w / 2 - BOX_GROW_M))]
                self.shapes.append((f'annotation {r["category"]} {tok[:8]}', Path(corners), None, None))
        for o in (spec or {}).get('objects', []):
            veg = vegetation_shape(o)
            if veg is not None:
                self.shapes.append((f'street {o.get("kind")} {o.get("id")}', veg, None, None))
                continue
            loc = o.get('location')
            if not loc:
                continue
            rad = float(o.get('radius') or 0) + 0.5 if o.get('kind') == 'tree' else OBJECT_RADIUS_M.get(o.get('kind'), DEFAULT_RADIUS_M)
            trunk = np.array(loc[:2], float) if o.get('kind') == 'tree' else None
            self.shapes.append((f'street {o.get("kind")} {o.get("id")}', (np.array(o.get('crown_xy') or loc[:2], float), rad), None, trunk))
        self.scene_objects = 0
        for o in (scene or {}).get('objects', []):
            hull = np.array(o['hull_xy'], float)
            if len(hull) < 3 or _named(o['name'], NOT_EXPLAINING):
                continue
            x, y = hull[:, 0], hull[:, 1]
            area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
            if area > HUGE_M2:
                continue
            c = hull.mean(0)
            grown = c + (hull - c) * (1 + BOX_GROW_M / max(np.linalg.norm(hull - c, axis=1).mean(), 0.1))
            trunk = np.array(o['base_xy'], float) if o.get('kind') == 'tree' and o.get('base_xy') else None
            self.shapes.append((f'built {o["name"]}', Path(grown), o['z'], trunk))
            self.scene_objects += 1

    def explain(self, P, height=None):
        """What covers EXPLAINED_SHARE of the points; a tree explains a cluster lower than TRUNK_ONLY_BELOW_M only at its
        trunk (a hydrant or a sign under a crown is not the tree)."""
        xy = P[:, :2]
        for label, shape, zr, trunk in self.shapes:
            if trunk is not None and height is not None and height < TRUNK_ONLY_BELOW_M:
                inside = np.linalg.norm(xy - trunk, axis=1) <= TRUNK_RADIUS_M
            elif isinstance(shape, tuple):
                inside = np.linalg.norm(xy - shape[0], axis=1) <= shape[1]
            elif callable(shape):  # a hedge's or grass area's outline, a hedge's line
                inside = shape(xy)
            else:
                inside = shape.contains_points(xy)
            if zr is not None:
                inside &= (P[:, 2] >= zr[0] - 0.5) & (P[:, 2] <= zr[1] + 0.5)
            if inside.mean() >= EXPLAINED_SHARE:
                return label
        return None


def check(run, spec_rel, scene_rel, out_rel, log=None, sheet=True):
    """The clusters and what explains them; writes `out_rel` and (with `sheet`) its review sheet."""
    run = pathlib.Path(run)
    spec = json.loads((run / spec_rel).read_text()) if spec_rel else None
    scene = json.loads((run / scene_rel).read_text()) if scene_rel else None
    ex = Explainers(run, spec, scene)
    rows = []
    for k, c in enumerate(sorted(clusters(run), key=lambda c: -len(c['P']))):
        by = ex.explain(c['P'], c['height_m'])
        rows.append({'id': f'L{k + 1:03d}', 'kind': c['kind'], 'pass': c['pass'], 'xy': [round(float(v), 2) for v in c['centre']],
                     'length_m': round(c['length_m'], 2), 'width_m': round(c['width_m'], 2), 'height_m': round(c['height_m'], 2),
                     'points': int(len(c['P'])), 'explained_by': by,
                     'reported': by is None and c['kind'] not in ('wall', 'structure'),
                     '_c': c})
    rep = [r for r in rows if r['reported']]
    kinds = sorted({r['kind'] for r in rows})
    summary = {'clusters': len(rows), 'by_kind': {k: sum(r['kind'] == k for r in rows) for k in kinds},
               'unexplained': len(rep), 'unexplained_by_kind': {k: sum(r['kind'] == k for r in rep) for k in kinds if any(r['kind'] == k for r in rep)},
               'built_objects_used': ex.scene_objects}
    out = run / out_rel
    report = {'producer': PRODUCER, 'spec': spec_rel, 'scene': scene_rel, 'summary': summary,
              'clusters': [{k: v for k, v in r.items() if k != '_c'} for r in rows]}
    if sheet and rep:
        p = out.with_name(out.stem + '_review.jpg')
        report['review_sheet'] = p.name if review_sheet(run, [r for r in rows if r['reported']][:SHEET_MAX], p) else None
    write_new_json(out, report)
    if log:
        log('specs', 'lidar_objects', out=out_rel, **{k: v for k, v in summary.items() if k != 'by_kind'})
    return report


def review_sheet(run, rows, path, tile=360, cols=4):
    """Each unexplained cluster in the nearest photo that sees it (4-25 m, in the image), its box drawn, labelled."""
    from PIL import Image, ImageDraw
    from toolkit.review import _font
    cams = json.loads((run / 'derived/cameras/camera_specs_v001.json').read_text())
    frames = [(name, f, c['width'], c['height']) for name, c in cams['cameras'].items() for f in c['frames']]
    tiles = []
    for r in rows:
        c = r['_c']
        a0, a1, b0, b1 = c['extent']
        side = np.array([-c['axis'][1], c['axis'][0]])
        zb = float(c['P'][:, 2].min())
        zt = zb + c['height_m'] + 0.1
        base = [c['centre'] + c['axis'] * a + side * b for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
        box = np.array([[*p, z] for z in (zb, zt) for p in base])
        best = None
        for name, f, W, H in frames:
            T = np.array(f['world_from_cv'], float)
            M = np.linalg.inv(T)
            cc = box @ M[:3, :3].T + M[:3, 3]
            if (cc[:, 2] < 1.0).any():
                continue
            K = np.array(f['K'], float)
            uv = cc[:, :2] / cc[:, 2:3] @ K[:2, :2].T + K[:2, 2]
            if uv[:, 0].min() < 0 or uv[:, 1].min() < 0 or uv[:, 0].max() >= W or uv[:, 1].max() >= H:
                continue
            d = float(np.linalg.norm(c['centre'] - T[:2, 3]))
            if 4 <= d <= 25 and (best is None or d < best[0]):
                best = (d, name, f, uv)
        im = Image.new('RGB', (tile, tile), (30, 30, 30))
        d = ImageDraw.Draw(im)
        if best:
            dist, name, f, uv = best
            photo = Image.open(run / 'data' / f['filename']).convert('RGB')
            cx, cy = uv.mean(0)
            half = max(80, int(np.ptp(uv, axis=0).max() * 0.9))
            crop = photo.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
            dd = ImageDraw.Draw(crop)
            q = uv - [cx - half, cy - half]
            for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
                dd.line([tuple(q[i]), tuple(q[j])], fill=(255, 40, 40), width=max(2, half // 60))
            im = crop.resize((tile, tile))
            d = ImageDraw.Draw(im)
            where = f'{name} {f["index"]}, {dist:.0f} m'
        else:
            where = 'no photo sees it at 4-25 m'
        d.rectangle([0, 0, tile, 44], fill=(0, 0, 0))
        d.text((4, 2), f'{r["id"]} {r["kind"]} {r["length_m"]}x{r["width_m"]}x{r["height_m"]} m', fill=(255, 255, 0), font=_font(16))
        d.text((4, 22), f'({r["xy"][0]}, {r["xy"][1]}) {where}', fill=(255, 255, 255), font=_font(14))
        tiles.append(im)
    if not tiles:
        return False
    rows_n = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * tile, rows_n * tile), (20, 20, 20))
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % cols) * tile, (k // cols) * tile))
    sheet.save(path, quality=86)
    return True


def latest_scene(run):
    found = sorted((run / 'outputs/validation').glob('scene_boxes_*.json'), key=lambda p: p.stat().st_mtime)
    return str(found[-1].relative_to(run)) if found else None


def main():
    ap = argparse.ArgumentParser(description='Static LiDAR clusters no object explains, with photo crops')
    ap.add_argument('--run', required=True)
    ap.add_argument('--spec', required=True, help='the street spec (derived/static/street_specs_vNNN.json)')
    ap.add_argument('--out', required=True, help='e.g. derived/static/lidar_objects_v001.json')
    ap.add_argument('--scene', help='a build\'s objects (outputs/validation/scene_boxes_<version>.json; default: the latest build\'s)')
    a = ap.parse_args()
    require_project(a.run)
    run = pathlib.Path(a.run).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    try:
        if not feature_enabled(FEATURE, run):
            raise ObjectsError(f'`astra lidar-objects` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        if (run / a.out).exists():
            raise ObjectsError(f'{a.out} exists; never overwrite: choose a new version')
        scene = a.scene or latest_scene(run)
        rep = check(run, a.spec, scene, a.out, log)
    except ObjectsError as e:
        sys.exit(f'astra lidar-objects: {e}')
    s = rep['summary']
    print(json.dumps({'out': a.out, 'scene': scene, 'clusters': s['clusters'], 'unexplained': s['unexplained'],
                      'unexplained_by_kind': s['unexplained_by_kind'], 'review_sheet': rep.get('review_sheet')}, indent=1))


if __name__ == '__main__':
    main()
