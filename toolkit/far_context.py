"""far context: what the cameras see beyond the built scene, as blocks at measured distances (feature
far_context). With the feature on, `astra skyline` runs this instead of its candidate towers.

    python -m toolkit.skyline --run RUN_DIR --blend outputs/<scene>_v004.blend --out derived/buildings/far_context_v001.json
                              [--frames 0 10 20 30 39] [--check-frames 5 15 25 34] [--cameras CAM_FRONT ...]

Pixels: in each chosen keyframe of each camera, every GRID_PX-th pixel above the horizon that SAM3 does not call sky
(astra segment's `sky` masks, made here for the frames that lack them: needs a GPU), that no near-object mask covers
(trees, poles, vehicles, people, signals, barriers, fences; buildings stay) and whose ray meets nothing in the built
scene (headless Blender, as astra skyline). Views are taken in turn; what the blocks found so far cover is not counted
again. Regions of MIN_CELLS or more.
Distance, per BAND_PX-wide column band of a region: the LiDAR's where MIN_POINTS fused static points fall inside: the
nearest dense surface among their ranges (nearest_surface; the fused points are not tested for occlusion, so points
behind a facade, or seen through glass, fall in the same band); else triangulated: SIFT features inside the region matched in two other keyframes of the same camera at
least MIN_BASE_M of travel away, kept within EPI_PX of the epipolar line of the known poses and with a parallax of at
least MIN_PARALLAX_DEG, their median range (MIN_TRI or more); else a measured band's of the same region. A block still
without a measured range (few features: a tower's top, a plain wall) gets the silhouette's: its top outline is placed at
SIL_RANGES and projected into the other chosen views (any camera, MIN_BASE_M or more of travel away), and the range
where it falls on their sky line (SAM3 sky above, not sky below) most often wins, if at least SIL_MIN_SCORE of it does,
both ends of the ranges do SIL_MARGIN worse and doubling the range moves it SIL_SHIFT_PX or more in some view (else the
range is not pinned down); else assumed: ASSUMED_BEHIND_M behind what is built below, or the median range of the
measured blocks (ASSUMED_M without any). Neighbouring bands within MERGE_SHARE of each
other's range make one block; a part nearer than MIN_FAR_M is not far context but something the build misses nearby:
it is listed under `near` (view, pixel box, range) for the agent to build, not made a block.
Near buildings first: each building instance in the view (outdoor3D's building, house and wall objects, else astra
segment's `building` masks, made here where missing) is looked at direction by direction, as the camera sees it: in
each GRID_PX cell of its mask the nearest of the LiDAR points ABOVE_GROUND_M or more above the ground (the
NEAR_DIR_MIN-th nearest, so that one stray return does not decide). The fused points of the whole drive are not tested
for occlusion, so returns from far behind fall in the same cells; but where the building stands nearer, its own
returns are the nearest. If NEAR_DIR_SHARE or more of the cells with returns see something nearer than MIN_FAR_M, the
instance is near, at the median of those (its street-level part, where the LiDAR reaches, sets the range of the part
above it, where it does not). A wall that runs away from the camera spreads its returns over many depths, and a big
building far behind bunches its returns at one: a rule over all the returns at once (the densest depth) put such a
wall, 10 m away, 63 m away. An instance near by that test that, standing at that
range, would rise NEAR_MIN_H_M or more above the ground (a lamp or a sign in front of a far tower gives a lamp-sized
one) is near as a whole (`instance`), and none of its pixels become far blocks behind it. Their masks are widened by NEAR_GROW cells, and a part beside them whose range stays
assumed is taken as theirs (`near_adjacent_cells`), not made a block.
Block: the region's top outline over its bands (simplified to SIMPLIFY_PX), on a vertical plane facing the camera at that
range, down to the ground, DEPTH_SHARE of its width deep (within DEPTH_RANGE_M; assumed). Colour: the median of its
photo pixels (linear; the front), the other faces SIDE_SHADE of it (assumed). With the feature measured_colors and
--gains (astra camera-gains), the front's colour is an albedo: divided by its photo's gains and by the light a vertical
face in the open gets against lit open ground (toolkit/measured_colors.py, the default daylight), and the faces no
camera sees are a dark neutral grey (measured_colors.unseen_color).
Views: by default the quarter frames of every camera (first, last and three between); check views: the keyframes
halfway between them. Check: the blocks are projected into the check views and compared with that photo: the share of
its far pixels (as above, leaving out cells where the LiDAR sees something nearer than MIN_FAR_M and the near
buildings) they cover, and the
share of their pixels above the horizon that land on sky.
Per building and bridge: a region is split into SAM3's building instances (one block each,
at the instance's LiDAR range where it has one, else its parts' measured range) and its `bridge` masks (astra segment,
made here where missing): a far bridge is a deck hanging at its range (with what stands on it, ranged together) and
piers where the photo shows them (toolkit/far_fronts.py). Triangulation also uses TRI_PER_SIDE
keyframes each way and the nearest keyframes of the cameras within NEIGHBOUR_AXIS_DEG. A block whose range stays assumed
is dropped when more than ASSUMED_SKY_MAX of it lands on sky in the check views (`dropped`), and a block that stands
within PATH_CLEAR_M of the drive's path (the ego poses) is not made: nothing stands on the road the car drove along (a
view down the street put one 99 m ahead, where the car is 30 frames later). No photo pixels go on a front, only its
colour chosen from them (the guide's rule). Where the photo
it was found in sees sky inside a front (a truss, a roofline's gaps), that part is cut out (far_fronts.front_cutout: a
mask from SAM3's sky), PNGs in <out>_cutouts/.
With the feature skyline_far_check: once every view has made its blocks,
before any is finalized, they go through toolkit/skyline_far.py's checks: only blocks 150 m or more from the whole drive,
beside or behind it, off the street and the buildings the scene was built from and not on the photos' road or sky stay.
A refused one is dropped (`skyline.refused`, with why; a refused deck's piers with it), never added to `near`; it still
covers the photos for the later views, so `near` is the same as without the check.
Writes the JSON (summary, blocks, per-view and check rows) and a .jpg sheet, never overwriting; logs. Name the file in
the recipe as `far_context`: the build makes the blocks (collection Far_context; each counts as a building).
"""
import json
import pathlib
import time

import numpy as np

from toolkit import far_fronts as ff, far_textures, photo_stats as ps, skyline_far
from toolkit.runtime import RunLog, feature_enabled, quarter_frames, write_new_json

PRODUCER = 'toolkit.far_context'
FEATURE = 'far_context'
NEAR = tuple(o for o in ps.OBJECTS if o not in ('building', 'wall', 'house'))
GRID_PX, MIN_CELLS, HORIZON_DEG = 8, 30, 0.3
BAND_PX, MIN_POINTS = 96, 20
MIN_BASE_M, EPI_PX, MIN_PARALLAX_DEG, MIN_TRI, MAX_RANGE_M = 8.0, 2.0, 0.5, 5, 1500.0
ASSUMED_BEHIND_M, ASSUMED_M, MERGE_SHARE, MIN_FAR_M = 15.0, 250.0, 0.2, 60.0
NEAREST_WINDOW, NEAREST_SHARE, ABOVE_GROUND_M = 0.15, 0.1, 2.5
INSTANCE_PROMPTS = ('building', 'house', 'wall')
NEAR_GROW, NEAR_MIN_H_M = 2, 6.0
NEAR_DIR_MIN, NEAR_DIR_SHARE = 3, 0.25
SIMPLIFY_PX, DEPTH_SHARE, DEPTH_RANGE_M, SIDE_SHADE = 6, 0.6, (8.0, 40.0), 0.5
SIL_RANGES, SIL_MIN_SCORE, SIL_MARGIN, SIL_SHIFT_PX = np.geomspace(MIN_FAR_M, MAX_RANGE_M, 60), 0.5, 0.15, 16.0
TRI_PER_SIDE, NEIGHBOUR_AXIS_DEG, ASSUMED_SKY_MAX = 2, 70.0, 0.1
PATH_CLEAR_M = 2.5  # a block standing within this of the drive's path is on the road the car drove along


class FarContextError(RuntimeError):
    pass


def _grid(f):
    """(rows, cols) of the GRID_PX cells of a frame and their pixel centres (rows, cols, 2)."""
    shape = (f['height'] // GRID_PX, f['width'] // GRID_PX)
    v, u = np.mgrid[0:shape[0], 0:shape[1]]
    return shape, np.stack([(u + .5) * GRID_PX, (v + .5) * GRID_PX], -1)


def _at_grid(m, px):
    """A mask at photo_stats' STEP sampled at the cells' centres (False where there is no mask)."""
    if m is None:
        return np.zeros(px.shape[:2], bool)
    r = np.clip((px[..., 1] / ps.STEP).astype(int), 0, m.shape[0] - 1)
    c = np.clip((px[..., 0] / ps.STEP).astype(int), 0, m.shape[1] - 1)
    return m[r, c]


def _dirs(f, px):
    """World ray directions (unit) through pixels (..., 2)."""
    d = np.concatenate([px, np.ones(px.shape[:-1] + (1,))], -1) @ np.linalg.inv(f['Kmat']).T @ f['R']
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _centre(f):
    return -f['R'].T @ f['T']


SKYLINE_VIEWS = 'skyline_views.json'  # in derived/masks/sky: the views astra skyline asked sky masks for (feature sky_hdri)


def ensure_sky(run, views):
    """astra segment's `sky` masks for these (camera, index) views (computed for the ones that lack them). With the
    feature sky_hdri, the views are also recorded in derived/masks/sky/SKYLINE_VIEWS: astra
    sky-hdri needs sky masks on every keyframe, and the building check keeps to the ones astra skyline asked for."""
    from toolkit import segment
    by_cam = {}
    for cam, idx in views:
        by_cam.setdefault(cam, set()).add(idx)
    for cam, idx in by_cam.items():
        segment.segment(run, ['sky'], cameras=[cam], frames=sorted(idx))
    if feature_enabled('sky_hdri', run):
        rec = pathlib.Path(run) / 'derived' / 'masks' / 'sky' / SKYLINE_VIEWS
        old = json.loads(rec.read_text()) if rec.is_file() else []
        rec.parent.mkdir(parents=True, exist_ok=True)
        rec.write_text(json.dumps(sorted({tuple(v) for v in old} | {(c, int(i)) for c, i in views})))


def ensure_bridges(run, views):
    """astra segment's `bridge` masks for these views (computed where missing)."""
    from toolkit import segment
    by_cam = {}
    for cam, idx in views:
        by_cam.setdefault(cam, set()).add(idx)
    for cam, idx in by_cam.items():
        segment.segment(run, ['bridge'], cameras=[cam], frames=sorted(idx))


def _piers(run, f, deck, part):
    """Pier blocks under a deck block (its cells `part` in photo f), from the photo (far_fronts.piers), at its range."""
    rows, cols = part
    cs = np.unique(cols)
    top = np.array([rows[cols == c].min() for c in cs])
    bottom = np.array([rows[cols == c].max() for c in cs])
    cam, h = _centre(f), -np.array(deck['normal_xy'])
    out = []
    for a, b, dark in ff.piers(run, f, cs, bottom, top, GRID_PX):
        y0 = float(np.median(bottom[(cs >= a) & (cs <= b)]) + 1) * GRID_PX
        quad = np.array([[a * GRID_PX, y0], [(b + 1) * GRID_PX, y0], [(b + 1) * GRID_PX, y0 + dark], [a * GRID_PX, y0 + dark]], float)
        d = _dirs(f, quad)
        pts = cam + d * (deck['distance_m'] / (d[:, :2] @ h))[:, None]
        out.append(dict(deck, id=f'{deck["id"]}_pier{len(out) + 1}', kind='pier',
                        outline_world=[[round(x, 2) for x in p] for p in pts.tolist()], depth_m=4.0,
                        width_m=round(float(np.linalg.norm(pts[1][:2] - pts[0][:2])), 1),
                        height_m=round(float(pts[:, 2].max() - pts[:, 2].min()), 1), base_z=round(float(pts[:, 2].min()), 2),
                        evidence=dict(deck['evidence'], outline='photo: a dark run under the deck, darker than the water beside it',
                                      depth='assumed', color='the deck\'s (assumed)'), _cells=(np.zeros(0, int), np.zeros(0, int))))
    return out


def ensure_buildings(run, views):
    """astra segment's `building` masks for these views where outdoor3D has no building objects for the scene."""
    seg = ps.segmentation(run)
    if seg and any(d.name.rsplit('_', 1)[0] in INSTANCE_PROMPTS for d in seg.glob('*/*') if d.is_dir()):
        return
    from toolkit import segment
    by_cam = {}
    for cam, idx in views:
        by_cam.setdefault(cam, set()).add(idx)
    for cam, idx in by_cam.items():
        segment.segment(run, ['building'], cameras=[cam], frames=sorted(idx))


def instances(run, camera, step):
    """[(name, mask at photo_stats' STEP)] of the building instances in this frame (see ensure_buildings)."""
    out = [(f'building/{f.stem}', np.asarray(ps._reduced(f, 'L')) > 127)
           for f in sorted((pathlib.Path(run) / 'derived' / 'masks' / 'building' / camera).glob(f'{step}_*.jpg'))]
    seg = ps.segmentation(run)
    for d in sorted((seg / camera).iterdir()) if seg and (seg / camera).is_dir() else []:
        f = d / f'{step}_{d.name}_mask.jpg'
        if d.is_dir() and d.name.rsplit('_', 1)[0] in INSTANCE_PROMPTS and f.is_file():
            out.append((d.name, np.asarray(ps._reduced(f, 'L')) > 127))
    return out


def near_instances(run, f, step, shape, px, lidar, ground, todo, near):
    """Cells of the building instances nearer than MIN_FAR_M (bool, shape), each listed under `near` where it still
    has far cells (`todo`). Per cell of the mask, the NEAR_DIR_MIN-th nearest of its LiDAR points ABOVE_GROUND_M or more
    above the ground; near when NEAR_DIR_SHARE or more of those cells are under MIN_FAR_M (range: their median) and, at
    that range, its top would stand NEAR_MIN_H_M or more above the ground."""
    pts, flat = lidar
    hz = pts[:, 2] - ground.z(pts[:, 0], pts[:, 1])
    rng = np.linalg.norm(pts[:, :2] - _centre(f)[:2], axis=1)
    out = np.zeros(shape, bool)
    for name, m in instances(run, f['camera'], step):
        cells = _at_grid(m, px)
        sel = np.isin(flat, np.flatnonzero(cells)) & (hz >= ABOVE_GROUND_M)
        if sel.sum() < MIN_POINTS:
            continue
        r = nearest_by_direction(flat[sel], rng[sel])
        if r is None:
            continue
        at = sel & (rng < MIN_FAR_M)
        rows, cols = np.nonzero(cells)
        top = _dirs(f, px[rows.min(), int(np.median(cols[rows == rows.min()]))][None])[0]
        rise = _centre(f)[2] - float(np.median(pts[at, 2] - hz[at])) + r * top[2] / max(np.linalg.norm(top[:2]), 1e-6)
        if rise < NEAR_MIN_H_M:
            continue
        out |= cells
        part = cells & todo
        if part.sum() >= MIN_CELLS:
            rows, cols = np.nonzero(part)
            near.append({'view': f'{f["camera"]}/{f["index"]:03d}', 'distance_m': round(r, 1), 'distance_source': 'lidar',
                         'box_px': [int(cols.min() * GRID_PX), int(rows.min() * GRID_PX), int((cols.max() + 1) * GRID_PX),
                                    int((rows.max() + 1) * GRID_PX)], 'cells': int(part.sum()), 'instance': name})
    return out


def on_path(block, path_xy, clear=PATH_CLEAR_M):
    """Whether a block's footprint (its front's ends and its back, depth_m behind) comes within `clear` of the drive's
    path (path_xy: dense ego positions)."""
    n = np.array(block['normal_xy'], float)
    along = np.array([-n[1], n[0]])
    xy = np.array(block['outline_world'], float)[:, :2]
    s = xy @ along
    a, b = xy[np.argmin(s)], xy[np.argmax(s)]
    quad = np.array([a, b, b - n * block['depth_m'], a - n * block['depth_m']])
    from matplotlib.path import Path
    if Path(quad).contains_points(path_xy).any():
        return True
    for p0, p1 in zip(quad, np.roll(quad, -1, axis=0)):
        d = p1 - p0
        t = np.clip(((path_xy - p0) @ d) / max(d @ d, 1e-9), 0, 1)
        if (np.linalg.norm(path_xy - (p0 + t[:, None] * d), axis=1) < clear).any():
            return True
    return False


def nearest_by_direction(cell, rng):
    """The range at which a building stands, looked at cell by cell (`cell`: each point's cell, `rng` its range): in each
    cell with NEAR_DIR_MIN or more points the NEAR_DIR_MIN-th nearest; the median of those under MIN_FAR_M when they are
    NEAR_DIR_SHARE or more of the cells, else None (far)."""
    order = np.lexsort((rng, cell))
    c, r = cell[order], rng[order]
    starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    counts = np.diff(np.r_[starts, len(c)])
    ok = counts >= NEAR_DIR_MIN
    if not ok.any():
        return None
    nearest = r[starts[ok] + NEAR_DIR_MIN - 1]
    close = nearest < MIN_FAR_M
    if close.mean() < NEAR_DIR_SHARE:
        return None
    return float(np.median(nearest[close]))


def candidates(run, f, step):
    """Cells above the horizon that are neither sky nor a near object: (shape, centres, candidate mask, sky mask, above)."""
    shape, px = _grid(f)
    sky = _at_grid(ps.mask(run, f['camera'], step, ('sky',)), px)
    near = _at_grid(ps.mask(run, f['camera'], step, NEAR), px)
    above = np.degrees(np.arcsin(np.clip(_dirs(f, px)[..., 2], -1, 1))) > HORIZON_DEG
    return shape, px, above & ~sky & ~near, sky & above, above


def triangulate(run, frames, f, region_px):
    """SIFT features of frame f inside region_px (bool at full resolution) triangulated with keyframes at least
    MIN_BASE_M of travel away: TRI_PER_SIDE before and after in the same camera, and the nearest before and after in each
    camera whose axis is within NEIGHBOUR_AXIS_DEG of this one's: [(u, v, range_m)]."""
    import cv2
    cam, i = f['camera'], f['index']
    c0 = _centre(f)
    axis = f['R'][2]
    partners = []
    for other in frames.order:
        g0 = next((frames.frames[k] for k in frames.frames if k[0] == other), None)
        if g0 is None or (other != cam and np.degrees(np.arccos(np.clip(g0['R'][2] @ axis, -1, 1))) > NEIGHBOUR_AXIS_DEG):
            continue
        others = sorted(k[1] for k in frames.frames if k[0] == other and (other != cam or k[1] != i))
        for side in (1, -1):
            found = 0
            for j in sorted((j for j in others if (j - i) * side > 0 or (other != cam and j == i and side == 1)), key=lambda j: abs(j - i)):
                if np.linalg.norm(_centre(frames.frames[(other, j)]) - c0) >= MIN_BASE_M:
                    partners.append((other, j))
                    found += 1
                    if found >= (TRI_PER_SIDE if other == cam else 1):
                        break
    if not partners:
        return np.zeros((0, 3))
    sift = cv2.SIFT_create(nfeatures=4000)
    img = cv2.imread(str(run / 'data' / f['filename']), cv2.IMREAD_GRAYSCALE)
    k0, d0 = sift.detectAndCompute(img, region_px.astype(np.uint8) * 255)
    if d0 is None or len(k0) < 2:
        return np.zeros((0, 3))
    out = []
    for key in partners:
        g = frames.frames[key]
        k1, d1 = sift.detectAndCompute(cv2.imread(str(run / 'data' / g['filename']), cv2.IMREAD_GRAYSCALE), None)
        if d1 is None or len(k1) < 2:
            continue
        good = [a for a, b in cv2.BFMatcher().knnMatch(d0, d1, k=2) if a.distance < 0.8 * b.distance]
        if len(good) < 2:
            continue
        p0 = np.float64([k0[a.queryIdx].pt for a in good])
        p1 = np.float64([k1[a.trainIdx].pt for a in good])
        R = g['R'] @ f['R'].T
        t = g['T'] - R @ f['T']
        F = np.linalg.inv(g['Kmat']).T @ np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R @ np.linalg.inv(f['Kmat'])
        h0, h1 = np.c_[p0, np.ones(len(p0))], np.c_[p1, np.ones(len(p1))]
        l1, l0 = h0 @ F.T, h1 @ F
        sampson = np.sum(h1 * l1, 1) ** 2 / (l1[:, 0] ** 2 + l1[:, 1] ** 2 + l0[:, 0] ** 2 + l0[:, 1] ** 2)
        ok = sampson < EPI_PX ** 2
        if ok.sum() < 2:
            continue
        X = cv2.triangulatePoints(f['Kmat'] @ np.c_[f['R'], f['T']], g['Kmat'] @ np.c_[g['R'], g['T']], p0[ok].T, p1[ok].T)
        X = (X[:3] / X[3]).T
        a, b = X - c0, X - _centre(g)
        par = np.degrees(np.arccos(np.clip(np.sum(a * b, 1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)))
        rng = np.linalg.norm(a[:, :2], axis=1)
        keep = ((X @ f['R'].T + f['T'])[:, 2] > 1) & ((X @ g['R'].T + g['T'])[:, 2] > 1) & (par >= MIN_PARALLAX_DEG) & (rng < MAX_RANGE_M)
        out.append(np.c_[p0[ok][keep], rng[keep]])
    return np.concatenate(out) if out else np.zeros((0, 3))


def _simplify(pts):
    import cv2
    if len(pts) < 3:
        return pts
    s = cv2.approxPolyDP(np.float32(pts).reshape(-1, 1, 2), SIMPLIFY_PX, False).reshape(-1, 2)
    return s.astype(float)


def _faces(b):
    """The block's faces as world polygons: front, back and the sides."""
    front = np.array(b['outline_world'], float)
    back = front - np.r_[b['normal_xy'], 0.0] * b['depth_m']
    n = len(front)
    return [front, back] + [np.array([front[k], front[(k + 1) % n], back[(k + 1) % n], back[k]]) for k in range(n)]


def coverage(f, blocks, shape):
    """Cells of frame f the blocks cover (bool, shape)."""
    from PIL import Image, ImageDraw
    img = Image.new('1', (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(img)
    for b in blocks:
        for face in _faces(b):
            c = face @ f['R'].T + f['T']
            if (c[:, 2] < 0.5).any():
                continue
            q = c @ f['Kmat'].T
            uv = q[:, :2] / q[:, 2:3] / GRID_PX
            if np.all(uv[:, 0] < -50) or np.all(uv[:, 0] > shape[1] + 50) or np.all(uv[:, 1] < -50) or np.all(uv[:, 1] > shape[0] + 50):
                continue
            d.polygon([tuple(p) for p in uv], fill=1)
    return np.array(img, bool)


def lidar_cells(f, points, shape):
    """The fused static LiDAR points in front of the camera that fall in the frame: (points, flat cell index)."""
    c = points @ f['R'].T + f['T']
    front = c[:, 2] > 1
    q = c[front] @ f['Kmat'].T
    uv = q[:, :2] / q[:, 2:3]
    col, row = np.floor(uv[:, 0] / GRID_PX).astype(int), np.floor(uv[:, 1] / GRID_PX).astype(int)
    ok = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    return points[front][ok], row[ok] * shape[1] + col[ok]


def nearest_surface(r):
    """The nearest dense surface among ranges r: the first window NEAREST_WINDOW (a share of its range) deep holding
    MIN_POINTS or more of them and at least NEAREST_SHARE; its median (else the median of all)."""
    r = np.sort(np.asarray(r, float))
    j = np.searchsorted(r, r * (1 + NEAREST_WINDOW), 'right')
    ok = np.nonzero(j - np.arange(len(r)) >= max(MIN_POINTS, NEAREST_SHARE * len(r)))[0]
    return float(np.median(r[ok[0]:j[ok[0]]])) if len(ok) else float(np.median(r))


def _band_ranges(cells, shape, tri, lidar, built_below, cam_xy, assumed_m=ASSUMED_M):
    """Per column band of a region: [first column, range, source, points]."""
    rows, cols = cells
    tri_flat = (tri[:, 1] // GRID_PX).astype(int) * shape[1] + (tri[:, 0] // GRID_PX).astype(int)
    bands = []
    for c0 in range(cols.min(), cols.max() + 1, BAND_PX // GRID_PX):
        sel = (cols >= c0) & (cols < c0 + BAND_PX // GRID_PX)
        if not sel.any():
            continue
        flat = rows[sel] * shape[1] + cols[sel]
        lp = lidar[0][np.isin(lidar[1], flat)]
        tp = tri[np.isin(tri_flat, flat), 2]
        if len(lp) >= MIN_POINTS:
            bands.append([c0, nearest_surface(np.linalg.norm(lp[:, :2] - cam_xy, axis=1)), 'lidar', len(lp)])
        elif len(tp) >= MIN_TRI:
            bands.append([c0, float(np.median(tp)), 'triangulated', len(tp)])
        else:
            bands.append([c0, None, None, len(tp)])
    measured = [b for b in bands if b[1] is not None]
    for b in bands:
        if b[1] is None and measured:
            near = min(measured, key=lambda m: abs(m[0] - b[0]))
            b[1], b[2] = near[1], near[2] + '_neighbour'
        elif b[1] is None:
            hits = [d for d in built_below if d >= 0]
            b[1], b[2] = (float(np.median(hits)) + ASSUMED_BEHIND_M, 'assumed_behind') if hits else (assumed_m, 'assumed')
    return bands


def skyline_edges(sky, above):
    """Cells on a view's sky line (sky above, not sky below), widened by one cell."""
    from scipy.ndimage import binary_dilation
    edge = np.zeros(sky.shape, bool)
    step = sky[:-1] & above[1:] & ~sky[1:]
    edge[:-1] |= step
    edge[1:] |= step
    return binary_dilation(edge)


def _silhouette(f, line, h, partners):
    """(range, score) at which the top outline `line` (pixels of f) falls on the partners' sky lines, or None."""
    dense = []
    for a, b in zip(line, line[1:]):
        n = max(1, int(np.linalg.norm(b - a) // GRID_PX))
        dense += [a + (b - a) * k / n for k in range(n)]
    dense = np.array(dense + [line[-1]])
    d = _dirs(f, dense)
    dh = d[:, :2] @ h
    if (dh <= 1e-3).any() or not partners:
        return None
    cam = _centre(f)
    scores = []
    for rng in SIL_RANGES:
        pts = cam + d * (rng / dh)[:, None]
        hit = tot = 0
        for g, edge in partners:
            q = pts @ g['R'].T + g['T']
            q = q[q[:, 2] > 1] @ g['Kmat'].T
            uv = q[:, :2] / q[:, 2:3]
            c, r = (uv[:, 0] // GRID_PX).astype(int), (uv[:, 1] // GRID_PX).astype(int)
            inside = (c >= 0) & (c < edge.shape[1]) & (r >= 0) & (r < edge.shape[0])
            tot += int(inside.sum())
            hit += int(edge[r[inside], c[inside]].sum())
        scores.append(hit / tot if tot >= 5 else 0.0)
    scores = np.array(scores)
    k = int(scores.argmax())
    if scores[k] < SIL_MIN_SCORE or scores[k] - max(scores[0], scores[-1]) < SIL_MARGIN:
        return None
    shift = 0.0
    for g, edge in partners:
        uv = []
        for rng in (SIL_RANGES[k], 2 * SIL_RANGES[k]):
            q = (cam + d * (rng / dh)[:, None]) @ g['R'].T + g['T']
            if (q[:, 2] <= 1).any():
                break
            q = q @ g['Kmat'].T
            uv.append(q[:, :2] / q[:, 2:3])
        if len(uv) == 2:
            shift = max(shift, float(np.median(np.linalg.norm(uv[0] - uv[1], axis=1))))
    if shift < SIL_SHIFT_PX:
        return None
    return float(SIL_RANGES[k]), float(scores[k])


def _edge_px(cs, rows, bottom=False):
    """The pixel polyline along the top (or, right to left, the bottom) edge of columns cs at rows."""
    line = []
    for c, r in zip(cs, rows):
        y = (r + 1) * GRID_PX if bottom else r * GRID_PX
        line += [(c * GRID_PX, y), ((c + 1) * GRID_PX, y)]
    line = _simplify(np.array(line, float))
    return line[::-1] if bottom else line


def _blocks_of_region(run, f, cells, bands, photo, ground, start_id, near, partners=(), albedo=None, beside_near=False,
                      adjacent=None, single=None, hang=False, kind='block', instance=None, depth=None):
    """The region's bands merged by range into blocks (parts nearer than MIN_FAR_M appended to `near` instead; beside a
    near building, a part whose range stays assumed is counted in `adjacent`, not made a block). `single`: one block
    for the whole part (a building: True, or its (range, source)); `hang`: its outline's bottom follows the part's own
    lowest cells (a deck, what stands on one), not the ground."""
    rows, cols = cells
    chunks = []
    if single:
        chunks = [list(bands)]
    else:
        for b in bands:
            if chunks and abs(b[1] - chunks[-1][-1][1]) <= MERGE_SHARE * max(b[1], chunks[-1][-1][1]) and b[2].split('_')[0] == chunks[-1][-1][2].split('_')[0]:
                chunks[-1].append(b)
            else:
                chunks.append([b])
    cam = _centre(f)
    out = []
    for chunk in chunks:
        c_lo, c_hi = chunk[0][0], chunk[-1][0] + BAND_PX // GRID_PX
        sel = (cols >= c_lo) & (cols < c_hi)
        if sel.sum() < 4:
            continue
        if isinstance(single, tuple):
            rng, source = single
        else:
            meas = [b for b in chunk if b[2] in ('lidar', 'triangulated')]
            use = meas or chunk
            rng, source = float(np.median([b[1] for b in use])), use[0][2]
        cs = np.unique(cols[sel])
        top = np.array([rows[sel][cols[sel] == c].min() for c in cs])
        line = _edge_px(cs, top)
        mid = _dirs(f, np.array([[(cs.min() + cs.max() + 1) / 2 * GRID_PX, np.mean(top) * GRID_PX]]))[0]
        h = mid[:2] / max(np.linalg.norm(mid[:2]), 1e-6)
        sil = None
        if source not in ('lidar', 'triangulated', 'deck'):
            sil = _silhouette(f, line, h, partners)
            if sil:
                rng, source = sil[0], 'silhouette'
        if beside_near and source.startswith('assumed'):
            if adjacent is not None:
                adjacent.append(int(sel.sum()))
            continue
        if rng < MIN_FAR_M:
            near.append({'view': f'{f["camera"]}/{f["index"]:03d}', 'distance_m': round(rng, 1), 'distance_source': source,
                         'box_px': [int(cols[sel].min() * GRID_PX), int(rows[sel].min() * GRID_PX),
                                    int((cols[sel].max() + 1) * GRID_PX), int((rows[sel].max() + 1) * GRID_PX)],
                         'cells': int(sel.sum())})
            continue
        d = _dirs(f, line)
        dh = d[:, :2] @ h
        if (dh <= 1e-3).any():
            continue
        pts = cam + d * (rng / dh)[:, None]
        if hang:
            bottom = np.array([rows[sel][cols[sel] == c].max() for c in cs])
            db = _dirs(f, _edge_px(cs, bottom, bottom=True))
            dbh = db[:, :2] @ h
            if (dbh <= 1e-3).any():
                continue
            low = cam + db * (rng / dbh)[:, None]
            outline, base = pts.tolist() + low.tolist(), float(low[:, 2].min())
        else:
            ends = [pts[0], pts[-1]]
            zg = [float(ground.z(np.array([p[0]]), np.array([p[1]]))[0]) - 0.5 for p in ends]
            if (pts[:, 2] <= max(zg) + 1).all():
                continue
            outline, base = [[*ends[0][:2], zg[0]], *pts.tolist(), [*ends[1][:2], zg[1]]], min(zg)
        width = float(np.linalg.norm(pts[-1][:2] - pts[0][:2]))
        colour = np.median(photo[np.clip(rows[sel] * GRID_PX // ps.STEP, 0, photo.shape[0] - 1),
                                 np.clip(cols[sel] * GRID_PX // ps.STEP, 0, photo.shape[1] - 1)], 0)
        side = colour * SIDE_SHADE
        if albedo:
            colour, side = albedo(colour, -h, f)
        n = sum(b[3] for b in chunk)
        out.append({'id': f'far_{start_id + len(out) + 1:02d}', 'view': f'{f["camera"]}/{f["index"]:03d}', 'kind': kind,
                    'instance': instance,
                    'outline_world': [[round(x, 2) for x in p] for p in outline], 'normal_xy': [round(-h[0], 5), round(-h[1], 5)],
                    'depth_m': round(float(depth if depth else np.clip(DEPTH_SHARE * width, *DEPTH_RANGE_M)), 1), 'width_m': round(width, 1),
                    'height_m': round(float(pts[:, 2].max() - base), 1), 'base_z': round(base, 2), 'distance_m': round(rng, 1),
                    'distance_source': source, 'points': int(n), 'silhouette_score': round(sil[1], 3) if sil else None,
                    'band_ranges_m': [round(b[1], 1) for b in chunk],
                    'color': [round(float(min(x, 1.0)), 4) for x in colour], 'side_color': [round(float(min(x, 1.0)), 4) for x in side],
                    'evidence': {'outline': 'photo pixels neither sky (SAM3) nor built nor a near object'
                                            + (f', inside SAM3\'s {instance}' if instance else ''),
                                 'distance': source, 'depth': 'assumed',
                                 'color': 'albedo: the front\'s photo pixels after the photo\'s gains and the light on a vertical face'
                                          if albedo else 'median of the front\'s photo pixels',
                                 'side_color': 'assumed: dark neutral grey (unseen)' if albedo else f'assumed: {SIDE_SHADE} of the front'},
                    '_cells': (rows[sel], cols[sel])})
    return out


def _parts(region, shape, buildings, bridges):
    """A far region split into (kind, cells, name): `deck` inside a bridge mask, `on_deck` (far cells standing right on
    a deck: a truss), `building` inside a building instance, `rest`; parts under MIN_CELLS dropped."""
    from scipy.ndimage import label
    todo = np.zeros(shape, bool)
    todo[region] = True
    out, decks = [], []
    for kind, masks in (('deck', bridges), ('building', buildings)):
        for name, m in masks:
            part = todo & m
            if part.sum() >= MIN_CELLS:
                out.append((kind, np.nonzero(part), name))
                todo &= ~part
                if kind == 'deck':
                    decks.append((name, part))
    lab, n = label(todo, structure=np.ones((3, 3)))
    for k in range(1, n + 1):
        cells = np.nonzero(lab == k)
        if len(cells[0]) < MIN_CELLS:
            continue
        kind, name = 'rest', None
        for dname, dpart in decks:
            dcols = np.unique(np.nonzero(dpart)[1])
            if np.isin(np.unique(cells[1]), dcols).mean() >= 0.5:
                dtop = {c: np.nonzero(dpart[:, c])[0].min() for c in dcols}
                gaps = [dtop[c] - cells[0][cells[1] == c].max() for c in np.unique(cells[1]) if c in dtop]
                if gaps and np.median(gaps) <= 3:
                    kind, name = 'on_deck', dname
                    break
        out.append((kind, cells, name))
    order = {'deck': 0, 'on_deck': 1, 'building': 2, 'rest': 3}
    return sorted(out, key=lambda x: order[x[0]])


def _instance_range(f, mask_cells, lidar, ground, shape):
    """The LiDAR's range of a far building instance (nearest_surface of its points ABOVE_GROUND_M up), or None."""
    pts, flat = lidar
    sel = np.isin(flat, np.flatnonzero(mask_cells))
    if sel.sum() < MIN_POINTS:
        return None
    sel &= pts[:, 2] - ground.z(pts[:, 0], pts[:, 1]) >= ABOVE_GROUND_M
    if sel.sum() < MIN_POINTS:
        return None
    r = nearest_surface(np.linalg.norm(pts[sel, :2] - _centre(f)[:2], axis=1))
    return r if r >= MIN_FAR_M else None


def _albedo(run, gains):
    """(front, sides) colour from a block's photo median, its outward normal (xy) and frame: measured_colors."""
    from toolkit import camera_gains, measured_colors as mc
    gain = camera_gains.load(run, gains) if gains else (lambda cam, frame: np.ones(3))
    light = mc.Light(None)

    def albedo(rgb, normal_xy, f):
        n = np.array([[normal_xy[0], normal_xy[1], 0.0]])
        a = np.asarray(rgb, float) / gain(f['camera'], f['index']) / light.factor(n, True, 1.0)[0]
        return a, np.array(mc.unseen_color(a))
    return albedo


def far_context(run_dir, blend, out_rel, indices=None, cameras=None, check_indices=None, gains=None):
    from scipy.ndimage import label
    from toolkit import skyline as sk
    from toolkit.look import Frames
    from toolkit.sidewalks import Ground
    run = pathlib.Path(run_dir).resolve()
    spec = json.loads((run / 'derived' / 'cameras' / 'camera_specs_v001.json').read_text())
    n = min(len(c['frames']) for c in spec['cameras'].values())
    indices = list(indices) if indices else quarter_frames(n)
    check_indices = list(check_indices) if check_indices else sorted({(a + b) // 2 for a, b in zip(indices, indices[1:])} - set(indices))
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('fix', 'far_context_start', blend=blend, out=out_rel, frames=indices, check_frames=check_indices, cameras=cameras)
    try:
        out = run / out_rel
        sheet_path = out.with_suffix('.jpg')
        cut_dir = out.with_name(out.stem + '_cutouts')
        if out.exists() or sheet_path.exists() or cut_dir.exists():
            raise FarContextError(f'{out_rel} exists; never overwritten: choose a new version')
        if not (run / blend).is_file():
            raise FarContextError(f'{blend} not found')
        frames = Frames(run)
        cams = [c for c in frames.order if not cameras or c in cameras]
        steps = {(c, f['index']): s for c, f, s in ps.keyframes(run)}
        views = [(c, i) for c in cams for i in indices if (c, i) in steps]
        checks = [(c, i) for c in cams for i in check_indices if (c, i) in steps]
        if not views:
            raise FarContextError('no chosen keyframe has outdoor3D masks')
        ensure_sky(run, views + checks)
        ensure_buildings(run, views + checks)
        ensure_bridges(run, views)
        prep = {}
        for key in views + checks:
            f = frames.frames[key]
            prep[key] = (f, *candidates(run, f, steps[key]))
        jobs = [{'camera': c, 'frame': i, 'blender_frame': prep[(c, i)][0]['blender_frame'], 'world_from_cv': prep[(c, i)][0]['world_from_cv'],
                 'K': prep[(c, i)][0]['K'], 'pixels': prep[(c, i)][2][prep[(c, i)][3]].round(1).tolist()} for c, i in views + checks]
        hits = {(r['camera'], r['frame']): np.array(r['distance_m'], float) for r in sk._cast(run, blend, jobs)}
        points = np.load(run / 'derived/geometry/static_fused_v001.npz')['points']
        ground = Ground(run)
        from toolkit.runtime import feature_enabled
        albedo = _albedo(run, gains) if feature_enabled('measured_colors', run) and gains else None
        far, built = {}, {}
        for key in views + checks:
            f, shape, px, cand, sky, above = prep[key]
            m = np.zeros(shape, bool)
            dist = np.full(shape, -1.0)
            dist[cand] = hits[key]
            m[cand] = hits[key] < 0
            far[key], built[key] = m, dist
        edges = {k: skyline_edges(prep[k][4], prep[k][5]) for k in views}
        blocks, near, per_view, front_views, dropped_path = [], [], [], {}, []
        # every block checked once all views are made, before any is finalized; never in `near`
        check = skyline_far.checker(run, *skyline_far.recipe_files(run, blend)) if skyline_far.enabled(run) else None
        refused, check_s = [], 0.0
        w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
        ego = np.array([[q['x'], q['y']] if isinstance(q, dict) else q[:2] for q in w['ego_path_local']], float)
        path_xy = np.concatenate([np.linspace(p0, p1, max(2, int(np.linalg.norm(p1 - p0) / 0.5)), endpoint=False)
                                  for p0, p1 in zip(ego[:-1], ego[1:])] + [ego[-1:]])
        for key in views:
            f, shape, px, cand, sky, above = prep[key]
            covered = coverage(f, blocks, shape) if blocks else np.zeros(shape, bool)
            todo = far[key] & ~covered
            lidar = lidar_cells(f, points, shape)
            from scipy.ndimage import binary_dilation
            near_b = near_instances(run, f, steps[key], shape, px, lidar, ground, todo, near)
            near_b = binary_dilation(near_b, iterations=NEAR_GROW) if near_b.any() else near_b
            beside = binary_dilation(near_b, iterations=2) if near_b.any() else near_b
            near_cells = int((todo & near_b).sum())
            todo &= ~near_b
            lab, nreg = label(todo, structure=np.ones((3, 3)))
            regions = [np.nonzero(lab == k) for k in range(1, nreg + 1)]
            regions = [r for r in regions if len(r[0]) >= MIN_CELLS]
            row = {'camera': key[0], 'frame': key[1], 'candidate_cells': int(cand.sum()), 'far_cells': int(far[key].sum()),
                   'covered_by_earlier_blocks': int((far[key] & covered).sum()), 'near_building_cells': near_cells,
                   'near_adjacent_cells': 0, 'regions': len(regions), 'blocks': 0}
            if regions:
                full = np.zeros((f['height'], f['width']), bool)
                for r in regions:
                    for rr, cc in zip(*r):
                        full[rr * GRID_PX:(rr + 1) * GRID_PX, cc * GRID_PX:(cc + 1) * GRID_PX] = True
                tri = triangulate(run, frames, f, full)
                photo = ps.photo(run, f)
                row['triangulated_points'] = int(len(tri))
                horiz = np.linalg.norm(_dirs(f, np.array([[f['width'] / 2, f['height'] / 2]]))[0][:2])
                bmasks = [(nm, _at_grid(m, px)) for nm, m in instances(run, f['camera'], steps[key])]
                dmasks = [(nm, _at_grid(m, px)) for nm, m in ff.instance_masks(run, f['camera'], steps[key], 'bridge')]
                partners = [(prep[k][0], edges[k]) for k in views if k != key
                            and np.linalg.norm(_centre(prep[k][0]) - _centre(f)) >= MIN_BASE_M]
                made, decks = [], {}
                for r in regions:
                    parts = _parts(r, shape, bmasks, dmasks)
                    for kind, part, name in parts:
                        below = [built[key][min(shape[0] - 1, part[0][part[1] == c].max() + 1):min(shape[0], part[0][part[1] == c].max() + 7), c]
                                 for c in np.unique(part[1])]
                        below = np.concatenate(below) if below else np.zeros(0)
                        measured = [b['distance_m'] for b in blocks + made if b['distance_source'] in ('lidar', 'triangulated', 'silhouette')]
                        bands = _band_ranges(part, shape, tri, lidar, np.where(below >= 0, below * horiz, -1), _centre(f)[:2],
                                             float(np.median(measured)) if measured else ASSUMED_M)
                        single, hang, depth = None, False, None
                        if kind == 'building':
                            whole = dict(bmasks)[name]
                            r_inst = _instance_range(f, whole, lidar, ground, shape)
                            single = (r_inst, 'lidar') if r_inst else True
                        elif kind == 'deck':
                            # the deck and what stands on it share one range: measured over both (a truss has the features)
                            both = [q for k2, q, n2 in parts if n2 == name]
                            union = (np.concatenate([q[0] for q in both]), np.concatenate([q[1] for q in both]))
                            ub = [b for b in _band_ranges(union, shape, tri, lidar, np.where(below >= 0, below * horiz, -1),
                                                          _centre(f)[:2], float(np.median(measured)) if measured else ASSUMED_M)
                                  if b[2] in ('lidar', 'triangulated')]
                            single = (float(np.median([b[1] for b in ub])), ub[0][2]) if ub else True
                            hang, depth = True, ff.DECK_DEPTH_M
                        elif kind == 'on_deck':
                            if name not in decks:
                                kind = 'rest'
                            else:
                                single, hang, depth = (decks[name]['distance_m'], 'deck'), True, ff.TRUSS_DEPTH_M
                        adjacent = []
                        new = _blocks_of_region(run, f, part, bands, photo, ground, len(blocks) + len(made), near, partners, albedo,
                                                beside[part].any(), adjacent, single=single, hang=hang,
                                                kind={'rest': 'block'}.get(kind, kind), instance=name, depth=depth)
                        row['near_adjacent_cells'] += sum(adjacent)
                        if not hang:  # a hanging part (a deck, what stands on it) may span a road; a block standing on one may not
                            for b in [b for b in new if on_path(b, path_xy)]:
                                dropped_path.append({'id': b['id'], 'view': b['view'], 'distance_m': b['distance_m'],
                                                     'reason': f'stands on the drive\'s path (within {PATH_CLEAR_M:g} m)'})
                                new.remove(b)
                        if kind == 'deck' and new:
                            decks[name] = new[0]
                            new += _piers(run, f, new[0], part)
                        made += new
                front_views[key] = made
                blocks += made
                row['blocks'] += len(made)
            per_view.append(row)
        if check:
            t_check = time.time()
            blocks, refused = skyline_far.keep_far(check, blocks)
            check_s = time.time() - t_check
            for row in per_view:
                row['skyline_refused'] = sum(r['view'] == f'{row["camera"]}/{row["frame"]:03d}' for r in refused)
        far_checks = {}
        for key in checks:
            f, shape, px, cand, sky, above = prep[key]
            pts, flat = lidar_cells(f, points, shape)
            depth = (pts @ f['R'].T + f['T'])[:, 2]
            near_cells = np.zeros(shape[0] * shape[1], bool)
            near_cells[flat[depth < MIN_FAR_M]] = True
            from scipy.ndimage import binary_dilation
            near_b = near_instances(run, f, steps[key], shape, px, (pts, flat), ground, far[key], [])
            far_checks[key] = far[key] & ~binary_dilation(near_cells.reshape(shape) | near_b, iterations=2)
        # a block whose range stays assumed is kept only if the check views do not put it on sky
        dropped = list(dropped_path)
        for b in [b for b in blocks if b['distance_source'].startswith('assumed')]:
            on = tot = 0
            for key in checks:
                f, shape, px, cand, sky, above = prep[key]
                cov = coverage(f, [b], shape) & above
                on, tot = on + int((cov & sky).sum()), tot + int(cov.sum())
            if tot and on / tot > ASSUMED_SKY_MAX:
                dropped.append({'id': b['id'], 'view': b['view'], 'distance_m': b['distance_m'], 'on_sky_share': round(on / tot, 3),
                                'reason': 'assumed range, on sky in the check views'})
        blocks = [b for b in blocks if b['id'] not in {d['id'] for d in dropped}]
        check_rows = []
        for key in checks:
            f, shape, px, cand, sky, above = prep[key]
            cov, far_c = coverage(f, blocks, shape), far_checks[key]
            denom = (cov & above).sum()
            check_rows.append({'camera': key[0], 'frame': key[1], 'far_cells': int(far_c.sum()), 'covered_cells': int((cov & far_c).sum()),
                               'covered_share': round(float((cov & far_c).sum() / max(far_c.sum(), 1)), 3),
                               'block_cells': int(denom), 'block_cells_on_sky': int((cov & sky).sum()),
                               'on_sky_share': round(float((cov & sky).sum() / max(denom, 1)), 3)})
        # cut-outs: where the view a block was found in sees sky inside its front (no photo pixels on the front)
        keep = {b['id'] for b in blocks}
        for key, made in front_views.items():
            made = [b for b in made if b['id'] in keep and b['kind'] != 'pier']
            if not made:
                continue
            f = prep[key][0]
            sky_full = ff.full_mask(run, f['camera'], steps[key], ('sky',), (f['height'], f['width']))
            for b in made:
                cut = ff.front_cutout(run, f, b, sky_full, cut_dir / f'{b["id"]}.png')
                if cut:
                    b.update(cut)
                    b['evidence']['cutout'] = 'transparent where its photo sees sky inside the front (SAM3); no photo pixels'
        textures = None
        if feature_enabled(far_textures.FEATURE, run):
            textures = far_textures.textures(run, blocks, out_rel)
        for b in blocks:
            b.pop('_cells', None)
        summary = {'views': len(per_view), 'blocks': len(blocks), 'near_misses': len(near),
                   'by_kind': {k: sum(b['kind'] == k for b in blocks) for k in sorted({b['kind'] for b in blocks})},
                   'cutouts': sum(1 for b in blocks if b.get('cutout')), 'dropped_assumed_on_sky': len(dropped) - len(dropped_path),
                   'dropped_on_path': len(dropped_path),
                   'by_distance_source': {s: sum(b['distance_source'] == s for b in blocks) for s in sorted({b['distance_source'] for b in blocks})},
                   'check_views': len(check_rows),
                   'check_covered_share': round(sum(c['covered_cells'] for c in check_rows) / max(sum(c['far_cells'] for c in check_rows), 1), 3),
                   'check_on_sky_share': round(sum(c['block_cells_on_sky'] for c in check_rows) / max(sum(c['block_cells'] for c in check_rows), 1), 3)}
        out.parent.mkdir(parents=True, exist_ok=True)
        _sheet(run, prep, views, checks, far, blocks, sheet_path)
        report = {'producer': PRODUCER, 'blend': blend, 'gains': gains, 'method': __doc__.split('\n\n')[1].replace('\n', ' '),
                  'summary': summary, 'blocks': blocks, 'near': near, 'dropped': dropped, 'views': per_view, 'check': check_rows,
                  'sheet': sheet_path.name}
        if textures is not None:
            report['textures'] = textures
            summary.update(textured_fronts=textures['fronts'], faces_from_photos=textures['faces_from_photos'])
        if check:
            summary.update(skyline_refused=len(refused), skyline_check_s=round(check_s, 1))
            report['skyline'] = {'rules': skyline_far.rules(), 'refused': refused, 'seconds': round(check_s, 1)}
        _review_parts(run, report, out)
        write_new_json(out, report)
        log('fix', 'far_context_complete', out=out_rel, **{k: v for k, v in summary.items() if k not in ('by_distance_source', 'by_kind')})
        return report
    except Exception as e:
        log('fix', 'far_context_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def _review_parts(run, report, out):
    """With the feature stage_review: the report's flags and its compact review sheet (toolkit/review.py)."""
    from toolkit import review
    from toolkit.runtime import feature_enabled
    if feature_enabled(review.FEATURE, run):
        report['flags'] = review.flags_far(run, report)
        p = out.with_name(out.stem + '_review.jpg')
        report['review_sheet'] = p.name if review.review_sheet('far_context', run, report, p) else None


def correct(run_dir, src_rel, out_rel, drop=(), near_ids=()):
    """A reviewer's correction: a new far context file from `src_rel` without the blocks `drop`, and with the blocks
    `near_ids` moved to `near` (something nearer the build misses); corrected_from names the source."""
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    out = run / out_rel
    if out.exists():
        raise FarContextError(f'{out_rel} exists; never overwritten: choose a new version')
    rep = json.loads((run / src_rel).read_text())
    ids = {b['id'] for b in rep['blocks']}
    unknown = sorted((set(drop) | set(near_ids)) - ids)
    if unknown:
        raise FarContextError(f'no such blocks in {src_rel}: {unknown}')
    for b in rep['blocks']:
        if b['id'] in near_ids:
            rep['near'].append({'view': b['view'], 'distance_m': b['distance_m'], 'distance_source': 'review',
                                'from_block': b['id'], 'cells': None, 'box_px': None})
    gone = set(drop) | set(near_ids)
    rep['blocks'] = [b for b in rep['blocks'] if b['id'] not in gone]
    rep['corrected_from'] = src_rel
    rep['corrections'] = {'dropped': sorted(drop), 'to_near': sorted(near_ids)}
    s = rep['summary']
    s.update(blocks=len(rep['blocks']), near_misses=len(rep['near']), cutouts=sum(1 for b in rep['blocks'] if b.get('cutout')),
             by_distance_source={k: sum(b['distance_source'] == k for b in rep['blocks']) for k in sorted({b['distance_source'] for b in rep['blocks']})},
             by_kind={k: sum(b.get('kind') == k for b in rep['blocks']) for k in sorted({b.get('kind', 'block') for b in rep['blocks']})})
    out.parent.mkdir(parents=True, exist_ok=True)
    _review_parts(run, rep, out)
    write_new_json(out, rep)
    log('fix', 'far_context_corrected', src=src_rel, out=out_rel, dropped=sorted(drop), to_near=sorted(near_ids))
    return rep


def _sheet(run, prep, views, checks, far, blocks, path):
    """Detection views: far pixels red, blocks' outlines yellow with id and distance; check views: blocks green,
    uncovered far pixels red, blocks on sky magenta."""
    from PIL import Image, ImageDraw
    from toolkit.look import _source
    tiles = []
    for key in views + checks:
        f, shape, px, cand, sky, above = prep[key]
        img = _source(run, f).convert('RGB')
        d = ImageDraw.Draw(img, 'RGBA')
        cov = coverage(f, blocks, shape) if key in checks else np.zeros(shape, bool)
        for (r, c) in zip(*np.nonzero(far[key] | cov)):
            colour = ((40, 200, 60, 110) if far[key][r, c] else (230, 40, 230, 110)) if cov[r, c] else (230, 40, 40, 110)
            d.rectangle([c * GRID_PX, r * GRID_PX, (c + 1) * GRID_PX, (r + 1) * GRID_PX], fill=colour)
        if key in views:
            for b in blocks:
                q = np.array(b['outline_world']) @ f['R'].T + f['T']
                if (q[:, 2] < 0.5).any():
                    continue
                uv = (q @ f['Kmat'].T)[:, :2] / (q @ f['Kmat'].T)[:, 2:3]
                if b['view'] == f'{f["camera"]}/{f["index"]:03d}':
                    d.line([tuple(p) for p in uv] + [tuple(uv[0])], fill=(255, 230, 0, 255), width=3)
                    d.text((uv[1][0] + 4, uv[1][1] + 4), f'{b["id"]} {b["distance_m"]:.0f} m {b["distance_source"]}', fill=(255, 255, 0, 255))
        d.text((10, 10), f'{f["camera"]}/{f["index"]:03d}' + (' check' if key in checks else ''), fill=(255, 255, 255, 255))
        tiles.append(img.resize((800, round(800 * img.size[1] / img.size[0]))))
    if not tiles:
        return None
    cols = 3
    sheet = Image.new('RGB', (cols * 800, ((len(tiles) + cols - 1) // cols) * tiles[0].size[1]), 'black')
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 800, (i // cols) * t.size[1]))
    sheet.save(path, quality=85)
    return path


def lines(report, out_rel):
    s = report['summary']
    src = ', '.join(f'{k} {v}' for k, v in s['by_distance_source'].items())
    out = [f'flags: {len(report.get("flags", []))} ({sum(x["level"] == "check" for x in report.get("flags", []))} to check) '
           f'-> review sheet {report.get("review_sheet")}; review: astra review --file {out_rel} ...'] if 'flags' in report else []
    out += [f'{s["views"]} views: {s["blocks"]} far blocks ({src}) -> {out_rel} (+ .jpg sheet: far pixels red, blocks yellow; '
           f'check views: covered green, missed red, on sky magenta)',
           f'check at {s["check_views"]} other views: blocks cover {s["check_covered_share"]:.0%} of the far pixels, '
           f'{s["check_on_sky_share"]:.0%} of their pixels above the horizon on sky',
           f'kinds {s.get("by_kind")}; fronts in colours chosen from their pixels, {s.get("cutouts")} with the sky cut out (masks next to the JSON); '
           f'{s.get("dropped_assumed_on_sky")} blocks of assumed range dropped (on sky in the check views), '
           f'{s.get("dropped_on_path")} not made (standing on the drive\'s path)',
           *([f'textures: {s["textured_fronts"]} fronts from '
              f'their photo\'s pixels, {s["faces_from_photos"]} sides from photos; the build puts them on'] if 'textured_fronts' in s else []),
           f'{s["near_misses"]} parts nearer than {MIN_FAR_M:g} m the build misses (`near`: view, pixel box, range): build '
           'them as buildings or objects, not far context',
           'name it in the recipe as "far_context" and build again; biggest blocks first:']
    for b in sorted(report['blocks'], key=lambda b: -b['width_m'] * b['height_m'])[:8]:
        out.append(f'  {b["id"]} ({b["view"]}): {b["width_m"]:g} m wide, {b["height_m"]:g} m high, {b["distance_m"]:g} m away '
                   f'({b["distance_source"]}, {b["points"]} points)')
    if len(report['blocks']) > 8:
        out.append(f'  ... {len(report["blocks"]) - 8} more in the JSON')
    return out
