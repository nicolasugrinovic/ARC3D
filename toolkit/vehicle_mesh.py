"""vehicle-mesh: SAM3D asset meshes -> metric vehicle meshes for the build, written into a new vehicle spec version.

    python -m toolkit.vehicle_mesh --run RUN_DIR --spec derived/agents/vehicle_specs_v001.json
                                   --out derived/agents/vehicle_specs_v002.json [--workers 8]

For every vehicle in the spec that has `asset_glb` (a SAM3D asset.glb, found with the sam3d skill):
  1. load it; decimate to <= `max_faces` faces (default 40,000; quadric), colours from the nearest source vertex; if
     decimation fails, use `asset_low10.glb` next to it
  2. glTF Y-up -> vehicle frame (length along x, up along z); scale each axis to `dimensions_lwh_m`; base at z = 0
  3. front direction: `front_sign` (+1 / -1) if the spec gives it, else the sign whose silhouette (400x225) overlaps the
     vehicle's source mask (`source_mask_path`) best, seen through the exact camera of `source_sample_data_token`, with
     the vehicle at its pose nearest `source_timestamp`. Within 0.02 IoU (e.g. a pure side view) the choice is reported as
     ambiguous: look at the overlay and set `front_sign`.
     With the feature `asset_front`: the asset's own frame decides. SAM3D builds every vehicle with its nose at the +Z
     end of its glb (measured on cars, trucks, construction vehicles, bicycles, a scooter), so that end goes forward
     (+1), whatever one photo's silhouette says.
     A vehicle without a clear nose (a trailer, or a mesh whose length does not lie along glb Z) is reported as
     ambiguous, the silhouette's pick provisional, for the agent to set `front_sign`; -1 on any other vehicle is refused
  4. save derived/agents/metric_meshes_<out version>/<instance_token>_<out version>.npz (vertices float32, faces int32,
     colors uint8) and an overlay image of the chosen fit (red: mesh only, green: mask only, blue: both)
With the feature `vehicle_texture_bake` the colour detail of the full asset (about 400k faces, colour per vertex)
survives the decimation: the decimated mesh gets UVs (xatlas) and a texture in which each texel takes the colour of the
source vertex nearest its 3D point (`<instance_token>_<out version>_albedo.png`; the npz gains `uv` and `texture`).
Vehicles that come within NEAR_M of a camera get NEAR_FACES faces and a NEAR_TEXTURE px texture unless the spec gives
`max_faces`.
The out spec is the input spec plus `metric_mesh_path` and `fit` for every meshed vehicle; vehicles without
`asset_glb` are copied unchanged (procedural fallback). Never overwrites.

With the feature `vehicle_fronts`: the mesh is laid along its longer horizontal axis (glb Z, or glb X), and `front_sign`
is accepted either way on every vehicle: the nose rule and the silhouette only make a provisional pick. One compact
sheet, derived/agents/fronts_<out version>.jpg, shows every SAM3D vehicle in the FRONT_VIEWS photos that see it largest:
the photo crop, the vehicle as built and turned round (its metric mesh painted face by face in its colours, back to
front, over the photo), for the agent to check every row and set `front_sign`.

Asset matching, acceptance and static/dynamic decisions are the agent's judgement and stay in the agent's spec.
"""
import argparse
import json
import math
import os
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from toolkit.runtime import RunLog, configure_cache, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.vehicle_mesh'
GLTF_TO_VEHICLE = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)  # glTF Y-up, canonical long axis Z
GLTF_X_TO_VEHICLE = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # an asset whose length lies along glb X
FRONTS_FEATURE = 'vehicle_fronts'
FRONT_VIEWS, FRONT_MIN_PX, FRONT_TILE_H = 3, 48, 170  # views per vehicle on the sheet, the least box height, tile height
MAX_FACES = 40000
SIL = (400, 225)
AMBIGUOUS_IOU = 0.02  # a front choice closer than this (e.g. a pure side view) is flagged for the agent to decide
BAKE_FEATURE = 'vehicle_texture_bake'
FRONT_FEATURE = 'asset_front'
ASSET_CHOICE = 'asset: SAM3D builds every vehicle with its nose at the +Z end of its mesh'
NEAR_M, NEAR_FACES, NEAR_TEXTURE, TEXTURE = 12.0, 80000, 2048, 1024  # face and texture budget by distance to a camera


class VehicleMeshError(RuntimeError):
    pass


def raster(v, f, cam, K):
    """Filled silhouette of triangles (v world points, f faces) at 400x225 (vehicle_mesh_fit_v001.raster)."""
    import cv2
    vc = (np.c_[v, np.ones(len(v))] @ cam.T)[:, :3]
    good = np.all(vc[f, 2] > .15, axis=1)
    q = vc @ K.T
    uv = np.clip(q[:, :2] / np.maximum(q[:, 2:], .001), -10000, 10000)
    polys = np.rint(uv[f[good]]).astype(np.int32)
    im = np.zeros((SIL[1], SIL[0]), np.uint8)
    for chunk in np.array_split(polys, max(1, len(polys) // 20000)):
        cv2.fillPoly(im, list(chunk), 255)
    return im > 0


def load_mesh(glb, max_faces=MAX_FACES, keep_source=False):
    """Decimated mesh with source vertex colours (vehicle_mesh_fit_v001's rule). Returns (mesh, source faces,
    decimation note), plus the full source mesh when keep_source."""
    import scipy.spatial
    import trimesh
    mesh = trimesh.load(glb, force='scene').to_geometry()
    source = mesh
    initial = len(mesh.faces)
    note = 'original'
    try:
        reduced = mesh.simplify_quadric_decimation(face_count=min(initial, max_faces))
        _, nn = scipy.spatial.cKDTree(mesh.vertices).query(reduced.vertices)
        reduced.visual = trimesh.visual.ColorVisuals(mesh=reduced, vertex_colors=np.asarray(mesh.visual.vertex_colors)[nn])
        mesh, note = reduced, f'independent quadric to <={max_faces} faces, nearest source vertex color'
    except Exception as e:
        low = pathlib.Path(glb).parent / 'asset_low10.glb'
        if not low.exists():
            raise
        mesh = trimesh.load(low, force='scene').to_geometry()
        note = 'approved existing asset_low10 geometry; original unavailable decimator: ' + str(e)
    return (mesh, initial, note, source) if keep_source else (mesh, initial, note)


def bake_texture(source, mesh, size):
    """The full source mesh's vertex colours baked into a texture on the decimated `mesh`: UVs from xatlas, each covered
    texel the colour of the source vertex nearest its 3D point, 4 px of padding around the charts. Returns (vertex map
    into mesh.vertices, faces, uv (n, 2) with v up, RGB image (size, size, 3) with row 0 at the top, covered share)."""
    import cv2
    import scipy.spatial
    import xatlas
    vmap, faces, uv = xatlas.parametrize(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32))
    verts, px = np.asarray(mesh.vertices)[vmap], uv * (size - 1)
    ids = np.zeros((size, size, 3), np.uint8)  # triangle number + 1 in 24 bits
    for i, tri in enumerate(faces):
        k = i + 1
        cv2.fillPoly(ids, [np.round(px[tri] * 16).astype(np.int32)], (k & 255, (k >> 8) & 255, k >> 16), cv2.LINE_8, 4)
    tid = ids[..., 0].astype(np.int64) | ids[..., 1].astype(np.int64) << 8 | ids[..., 2].astype(np.int64) << 16
    ys, xs = np.nonzero(tid)
    tri = faces[tid[ys, xs] - 1]
    a, b, c = px[tri[:, 0]], px[tri[:, 1]], px[tri[:, 2]]
    v0, v1, v2 = b - a, c - a, np.stack([xs, ys], 1) - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    w1, w2 = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    w = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    _, nn = scipy.spatial.cKDTree(source.vertices).query((verts[tri] * w[:, :, None]).sum(1), workers=4)
    img = np.zeros((size, size, 3), np.uint8)
    img[ys, xs] = np.asarray(source.visual.vertex_colors)[nn, :3]
    mask = (tid > 0).astype(np.uint8)
    covered = float(mask.mean())
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(4):  # padding, so filtering at chart edges does not pull in black
        grown = cv2.dilate(mask, kernel)
        ring = (grown == 1) & (mask == 0)
        img[ring] = cv2.dilate(img, kernel)[ring]
        mask = grown
    return vmap, faces.astype(np.int32), uv.astype(np.float32), img[::-1], covered


def _near_camera(item, cams):
    """Closest distance (m) from the vehicle's poses to any camera centre."""
    centres = np.array([np.array(f['world_from_cv'])[:3, 3] for c in cams['cameras'].values() for f in c['frames']])
    poses = np.array([p['location'][:2] for p in item['poses']])
    return float(np.sqrt(((poses[:, None, :] - centres[None, :, :2]) ** 2).sum(-1)).min())


def _frame(cams, token):
    for name, c in cams['cameras'].items():
        for f in c['frames']:
            if f['sample_data_token'] == token:
                return name, f
    raise VehicleMeshError(f'no camera frame with sample_data_token {token}')


def no_clear_nose(item, ext):
    """Why the asset's frame gives no nose (None when it does); `ext`: the mesh's extent along (glb Z, glb X, glb Y)."""
    if 'trailer' in str(item.get('category', '')):
        return 'a trailer'
    if ext[0] < ext[1]:
        return "its length does not lie along the asset's Z"
    return None


def fit_one(run, item, cams, out_dir, version, bake=False, asset_front=False, fronts=False):
    """Mesh one vehicle. Returns (metric_mesh_path, fit dict)."""
    from PIL import Image
    near = _near_camera(item, cams) if bake else None
    max_faces, size = MAX_FACES, TEXTURE
    if bake and near < NEAR_M:
        max_faces, size = NEAR_FACES, NEAR_TEXTURE
    loaded = load_mesh(str(pathlib.Path(run) / item['asset_glb']),  # a relative path is in the project
                       int(item.get('max_faces', max_faces)), keep_source=bake)
    mesh, initial, note = loaded[:3]
    baked = bake_texture(loaded[3], mesh, size) if bake else None
    dims = np.array(item['dimensions_lwh_m'], float)
    h = dims[2]
    rotation = GLTF_TO_VEHICLE
    canonical = np.asarray(mesh.vertices) @ rotation.T
    ext = canonical.max(axis=0) - canonical.min(axis=0)
    unclear = no_clear_nose(item, ext) if asset_front else None  # the nose rule, on the asset's own Z
    if fronts and ext[1] > ext[0]:  # the length along the longer horizontal axis (glb X)
        rotation = GLTF_X_TO_VEHICLE
        canonical = np.asarray(mesh.vertices) @ rotation.T
        ext = canonical.max(axis=0) - canonical.min(axis=0)
    center = (canonical.min(axis=0) + canonical.max(axis=0)) / 2
    canonical = (canonical - center) * dims / np.maximum(ext, 1e-6)
    canonical[:, 2] += h / 2
    faces = np.asarray(mesh.faces)

    ious, choice = {}, 'given'
    sign = item.get('front_sign')
    view = None
    if asset_front and not unclear:
        if sign == -1 and not fronts:
            raise VehicleMeshError(f'{item["object_name"]}: front_sign -1 refused: SAM3D builds every vehicle with its nose at '
                                   'the +Z end of its mesh, and this one has a clear nose. Drop front_sign; set it only for '
                                   'the vehicles reported under front_ambiguous')
        if fronts and sign in (1, -1):
            choice = 'given'
        else:
            sign, choice = 1, ASSET_CHOICE + ('; provisional: check the fronts sheet' if fronts else '')
    if item.get('source_mask_path') and item.get('source_sample_data_token'):
        camera, frame = _frame(cams, item['source_sample_data_token'])
        ts = item.get('source_timestamp', frame['timestamp_us'])
        pose = min(item['poses'], key=lambda p: abs(p['timestamp_us'] - ts))
        z = pose['annotation_center_z'] - h / 2 if 'annotation_center_z' in pose else pose['location'][2]
        c, s = math.cos(pose['yaw']), math.sin(pose['yaw'])
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        at = np.array([pose['location'][0], pose['location'][1], z])
        cam = np.linalg.inv(np.array(frame['world_from_cv']))
        K = np.array(frame['K'], float) / (cams['cameras'][camera]['width'] / SIL[0])  # photo pixels -> the silhouette grid
        K[2, 2] = 1
        mask_path = pathlib.Path(item['source_mask_path'])
        mask_path = mask_path if mask_path.is_absolute() else run / mask_path
        mask = np.array(Image.open(mask_path).convert('L').resize(SIL, Image.Resampling.NEAREST)) > 127
        sil = {}
        for flip in (1, -1):
            vv = canonical.copy()
            vv[:, :2] *= flip
            sil[flip] = raster(vv @ rot.T + at, faces, cam, K)
            ious[flip] = float((sil[flip] & mask).sum() / max(1, (sil[flip] | mask).sum()))
        if sign is None:
            sign = max(ious, key=ious.get)
            choice = (f'ambiguous: no clear nose ({unclear}); the silhouette pick is provisional: set front_sign after '
                      'looking at the overlay' if unclear else
                      'ambiguous: both directions within %.2f IoU; set front_sign after looking at the overlay' % AMBIGUOUS_IOU
                      if abs(ious[1] - ious[-1]) < AMBIGUOUS_IOU else 'auto: higher silhouette IoU against the source mask')
        view = (camera, frame, mask, sil[sign])
    if sign not in (1, -1):
        raise VehicleMeshError(f'{item["object_name"]}: no front_sign and no source mask to choose one')
    canonical[:, :2] *= sign
    out = out_dir / f'{item["instance_token"]}_{version}.npz'
    colors = np.asarray(mesh.visual.vertex_colors, dtype=np.uint8)
    extra, texture = {}, None
    if baked:
        vmap, faces, uv, img, covered = baked
        canonical, colors = canonical[vmap], colors[vmap]
        tex = out_dir / f'{item["instance_token"]}_{version}_albedo.png'
        Image.fromarray(img).save(tex)
        extra = {'uv': uv, 'texture': np.array(str(tex.relative_to(run)))}
        texture = {'path': str(tex.relative_to(run)), 'size_px': size, 'covered_share': round(covered, 3),
                   'nearest_camera_m': round(near, 1), 'source_vertices': len(loaded[3].vertices),
                   'method': 'xatlas UVs; each texel the colour of the source vertex nearest its 3D point'}
    np.savez_compressed(out, vertices=np.asarray(canonical, dtype=np.float32), faces=np.asarray(faces, dtype=np.int32),
                        colors=colors, **extra)
    fit = {'source_glb': str(item['asset_glb']), 'scale_per_axis_lwh': (dims / np.maximum(ext, 1e-6)).tolist(),
           'scale_reason': 'independent per-axis fit to the spec dimensions_lwh_m', 'front_sign': int(sign),
           'front_choice': choice, 'canonical_gltf_to_vehicle_rotation': rotation.tolist(),
           **({'length_axis': 'glb X' if rotation is GLTF_X_TO_VEHICLE else 'glb Z', 'front_checked': item.get('front_sign') in (1, -1)}
              if fronts else {}),
           'source_mesh_faces': initial, 'final_mesh_faces': len(faces), 'decimation': note, 'producer': PRODUCER}
    if texture:
        fit['texture'] = texture
    if view:
        camera, frame, mask, bm = view
        fit.update(silhouette_iou_400x225={'front_sign_+1': ious[1], 'front_sign_-1': ious[-1]}, silhouette_camera=camera,
                   silhouette_frame_index=frame['index'],
                   outline_caveat='amodal metric mesh silhouette versus a possibly occluded segmentation mask')
        src = run / 'data' / frame['filename']
        if src.is_file():
            proof = np.asarray(Image.open(src).convert('RGB').resize(SIL)).copy()
            proof[bm & ~mask] = [255, 70, 70]
            proof[mask & ~bm] = [60, 255, 80]
            proof[bm & mask] = (proof[bm & mask] * .5 + np.array([40, 110, 255]) * .5).astype(np.uint8)
            Image.fromarray(proof).save(out_dir / f'{item["object_name"]}_fit_{version}.jpg')
    return str(out.relative_to(run)), fit


def _pose_at(item, ts):
    """(location, yaw) of a vehicle at a time: its pose nearest it (a parked one: its middle pose)."""
    poses = item['poses'] if not item.get('static') else [item['poses'][len(item['poses']) // 2]]
    p = min(poses, key=lambda q: abs(q['timestamp_us'] - ts))
    h = float(item['dimensions_lwh_m'][2])
    z = p['annotation_center_z'] - h / 2 if 'annotation_center_z' in p else p['location'][2]
    return np.array([p['location'][0], p['location'][1], z], float), float(p['yaw'])


def _views(item, cams, n=FRONT_VIEWS):
    """Up to n (camera, frame, crop box) where the vehicle's box is in front, mostly inside the photo and largest."""
    L, W, H = (float(x) for x in item['dimensions_lwh_m'])
    corners = np.array([[x, y, z] for x in (-L / 2, L / 2) for y in (-W / 2, W / 2) for z in (0, H)])
    found = []
    for name, cam in cams['cameras'].items():
        for f in cam['frames']:
            if not f.get('filename'):
                continue
            at, yaw = _pose_at(item, f['timestamp_us'])
            c, s = math.cos(yaw), math.sin(yaw)
            world = corners @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + at
            M = np.linalg.inv(np.array(f['world_from_cv'], float))
            cc = world @ M[:3, :3].T + M[:3, 3]
            if (cc[:, 2] < 1.0).any():
                continue
            uv = (cc[:, :2] / cc[:, 2:]) @ np.array(f['K'], float)[:2, :2].T + np.array(f['K'], float)[:2, 2]
            x0, y0 = uv.min(0)
            x1, y1 = uv.max(0)
            inside = (min(x1, cam['width']) - max(x0, 0)) * (min(y1, cam['height']) - max(y0, 0)) / max((x1 - x0) * (y1 - y0), 1)
            if y1 - y0 < FRONT_MIN_PX or inside < 0.85:
                continue
            m = 0.25 * max(x1 - x0, y1 - y0)
            box = (int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(cam['width'], x1 + m)), int(min(cam['height'], y1 + m)))
            found.append(((x1 - x0) * (y1 - y0), name, f, box))
    found.sort(key=lambda r: -r[0])
    picked = []
    for _, name, f, box in found:
        if all(name != n2 or abs(f['index'] - f2['index']) >= 3 for n2, f2, _ in picked):
            picked.append((name, f, box))
        if len(picked) == n:
            break
    return picked


def _paint(photo, v_world, faces, colors, frame, box):
    """The mesh painted over a photo crop face by face, back to front, each face its vertices' mean colour shaded by its
    slope to a light from above (enough to tell a grille from tail lights)."""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = box
    S = 2  # drawn at twice the size, then halved
    M = np.linalg.inv(np.array(frame['world_from_cv'], float))
    K = np.array(frame['K'], float)
    cc = v_world @ M[:3, :3].T + M[:3, 3]
    uv = (cc[:, :2] / np.maximum(cc[:, 2:], 1e-3)) @ K[:2, :2].T + K[:2, 2]
    uv = (uv - [x0, y0]) * S
    tri = v_world[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    light = np.array([0.3, -0.4, 0.85]) / np.linalg.norm([0.3, -0.4, 0.85])
    shade = 0.5 + 0.5 * np.abs(n @ light)
    col = (colors[faces][:, :, :3].astype(float).mean(1) * shade[:, None]).clip(0, 255).astype(np.uint8)
    depth = cc[faces, 2].mean(1)
    ok = (cc[faces, 2] > 0.3).all(1)
    p = uv[faces]
    area = np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    keep = np.flatnonzero(ok & (area > 0.05))
    keep = keep[np.argsort(-depth[keep])]
    w, h = (x1 - x0) * S, (y1 - y0) * S
    layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for k in keep:
        d.polygon([tuple(q) for q in p[k]], fill=(*col[k], 255))
    layer = layer.resize((x1 - x0, y1 - y0), Image.Resampling.BOX)
    base = photo.crop(box).convert('RGBA')
    base.alpha_composite(layer)
    return base.convert('RGB')


def fronts_sheet(run, fits, cams, path):
    """One sheet: per SAM3D vehicle a row of its largest views, each the photo crop, the vehicle as built and turned round.
    Returns the number of rows."""
    from PIL import Image, ImageDraw
    rows = []
    for v in fits:
        views = _views(v, cams)
        if not views:
            continue
        mesh = np.load(run / v['metric_mesh_path'])
        verts, faces, colors = mesh['vertices'].astype(float), mesh['faces'], mesh['colors']
        if colors.shape[0] != verts.shape[0]:
            colors = np.full((len(verts), 3), 150, np.uint8)
        tiles = []
        for name, f, box in views:
            photo = Image.open(run / 'data' / f['filename']).convert('RGB')
            at, yaw = _pose_at(v, f['timestamp_us'])
            c, s = math.cos(yaw), math.sin(yaw)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            built = verts @ R.T + at
            turned = (verts * [-1, -1, 1]) @ R.T + at
            for label, im in ((f'{name[4:]} {f["index"]}', photo.crop(box)), ('as built', _paint(photo, built, faces, colors, f, box)),
                              ('turned round', _paint(photo, turned, faces, colors, f, box))):
                im = im.resize((max(1, int(im.width * FRONT_TILE_H / im.height)), FRONT_TILE_H))
                t = Image.new('RGB', (im.width, FRONT_TILE_H + 16), (25, 25, 25))
                t.paste(im, (0, 16))
                ImageDraw.Draw(t).text((3, 2), label, fill=(120, 255, 120) if label == 'as built' else (235, 235, 235))
                tiles.append(t)
            tiles.append(Image.new('RGB', (10, FRONT_TILE_H + 16), (0, 0, 0)))
        fit = v['fit']
        head = (f'{v["object_name"]}  built nose {"+" if fit["front_sign"] > 0 else "-"}{fit.get("length_axis", "glb Z")[-1]}  '
                f'front_sign {"set" if fit.get("front_checked") else "not set (provisional)"}')
        w = sum(t.width for t in tiles)
        row = Image.new('RGB', (max(w, 400), FRONT_TILE_H + 36), (0, 0, 0))
        ImageDraw.Draw(row).text((4, 3), head, fill=(255, 220, 120))
        x = 0
        for t in tiles:
            row.paste(t, (x, 20))
            x += t.width
        rows.append(row)
    if not rows:
        return 0
    sheet = Image.new('RGB', (max(r.width for r in rows), sum(r.height + 4 for r in rows)), (0, 0, 0))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 4
    sheet.save(path, quality=85)
    return len(rows)


def _worker(args):
    run, item, cams, out_dir, version, bake, asset_front, fronts = args
    try:
        return item['object_name'], fit_one(run, item, cams, out_dir, version, bake, asset_front, fronts), None
    except Exception as e:
        return item['object_name'], None, f'{type(e).__name__}: {e}'


def vehicle_mesh(run_dir, spec, out, workers=8):
    run = pathlib.Path(run_dir).resolve()
    configure_cache()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    out_path = run / out
    version = out_path.stem.rsplit('_', 1)[-1]
    out_dir = run / 'derived' / 'agents' / f'metric_meshes_{version}'
    log('specs', 'vehicle_mesh_start', spec=spec, out=out, workers=workers)
    try:
        if out_path.exists() or out_dir.exists():
            raise VehicleMeshError(f'{out_path} or {out_dir} exists; never overwrite: choose a new --out version')
        data = json.loads((run / spec).read_text())
        cams = json.loads((run / 'derived' / 'cameras' / 'camera_specs_v001.json').read_text())
        todo = [v for v in data['vehicles'] if v.get('asset_glb')]
        out_dir.mkdir(parents=True)
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo) or 1))) as pool:
            bake, front, fronts = feature_enabled(BAKE_FEATURE, run), feature_enabled(FRONT_FEATURE, run), feature_enabled(FRONTS_FEATURE, run)
            results = {name: (res, err) for name, res, err in pool.map(_worker, [(run, v, cams, out_dir, version, bake, front, fronts)
                                                                                for v in todo])}
        failed = {n: err for n, (res, err) in results.items() if err}
        if failed:
            raise VehicleMeshError(f'{len(failed)} vehicle(s) failed: {dict(list(failed.items())[:5])}')
        for v in data['vehicles']:
            if v['object_name'] in results:
                v['metric_mesh_path'], v['fit'] = results[v['object_name']][0]
        data['producer_vehicle_mesh'] = PRODUCER
        write_new_json(out_path, data)
        fits = [v for v in data['vehicles'] if v['object_name'] in results]
        summary = {'out': out, 'meshes': len(todo), 'procedural': len(data['vehicles']) - len(todo),
                   'front_given': sum(v['fit']['front_choice'] == 'given' for v in fits),
                   'front_auto': sum(v['fit']['front_choice'].startswith('auto') for v in fits),
                   **({'front_asset': sum(v['fit']['front_choice'].startswith('asset') for v in fits)}
                      if feature_enabled(FRONT_FEATURE, run) else {}),
                   'front_ambiguous': [v['object_name'] for v in fits if v['fit']['front_choice'].startswith('ambiguous')]}
        if feature_enabled(FRONTS_FEATURE, run):  # every SAM3D vehicle both ways, for the agent
            sheet = run / 'derived' / 'agents' / f'fronts_{version}.jpg'
            rows = fronts_sheet(run, fits, cams, sheet)
            summary.update(fronts_sheet=str(sheet.relative_to(run)), fronts_rows=rows,
                           length_along_x=[v['object_name'] for v in fits if v['fit'].get('length_axis') == 'glb X'],
                           front_unchecked=[v['object_name'] for v in fits if not v['fit'].get('front_checked')],
                           next='check every row of the fronts sheet; set front_sign (+1 or -1) on every vehicle you checked, '
                                'the other sign where the photos show its other end; run again into a new version')
        log('specs', 'vehicle_mesh_complete', **summary)
        return summary
    except Exception as e:
        log('specs', 'vehicle_mesh_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='SAM3D asset meshes -> metric vehicle meshes, into a new vehicle spec version')
    ap.add_argument('--run', required=True)
    ap.add_argument('--spec', required=True, help='your vehicle spec, relative to the run folder')
    ap.add_argument('--out', required=True, help='the new spec version to write, e.g. derived/agents/vehicle_specs_v002.json')
    ap.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(vehicle_mesh(a.run, a.spec, a.out, a.workers), indent=2))


if __name__ == '__main__':
    main()
