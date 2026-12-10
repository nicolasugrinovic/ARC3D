"""far_textures: the far blocks' textures from the photos (feature far_textures), as simple as possible: the photos'
pixels as they are.

Without the feature, a far block has one front colour. astra skyline calls textures() on the blocks it keeps, after
their cut-outs; the build puts them on (apply_far_context_v002).

  front     the photo's facade pixels: the front's box in
            the photo it was found in (the same uv as its cut-out, which keeps sky out); where a near object covers it,
            a measured facade fills: from the front's pixels free of sky and near objects:
            the repeat of the front's lightness down its rows (floors) and across its columns, found strip by strip (a
            front holds wings out of phase, sky and things in front of it) and taken where two strips agree
            (_strip_repeats; in pixels: far blocks often stand at an assumed range), each period's dark share the
            window's size; drawn as an image in the front's photo box (the same uv as its cut-out): a window grid, window
            bands, vertical strips or plain wall, in the wall's (the lighter half) and the glass's (the darkest GLASS_P)
            colours.
  sides     once extruded, each other vertical face copies the photo pixels of the keyframe that sees it largest (the
            camera on its outer side, every corner in front), rectified onto the face; texels on sky, a near object or
            behind a nearer LiDAR surface (OCCLUDED_M) take the median of the face's clear ones; a face no photo sees
            takes the front's facade, a roof the wall colour (assumed).
Colours stay in the photos' exposure (as astra colors --patch): the build divides by 2^exposure_offset.
"""
import math
import pathlib

import numpy as np

from toolkit import photo_stats as ps
from toolkit.skyline_far import solid

FEATURE = 'far_textures'
EVERY = 2
STEP = ps.STEP
GLASS_P = 25
AC_MIN, AC_PROMINENCE = 0.0, 0.3
MIN_PERIOD_PX, MIN_REPEATS, STRIP_MIN_PX, DETREND_PX, REPEAT_AGREE = 4, 3, 8, 31, 0.15
OCCLUDED_M = 5.0
FACE_MIN_PX = 150      # a face's projection must cover this many photo pixels to copy them
TEX_MAX = 512
NEAR = tuple(o for o in ps.OBJECTS if o not in ('building', 'wall', 'house'))


def _photo(run, f):
    """Photo f as sRGB uint8."""
    from PIL import Image
    return np.asarray(Image.open(pathlib.Path(run) / 'data' / f['filename']).convert('RGB'))


def _lab(rgb):
    import cv2
    a = np.asarray(rgb, np.float32).reshape(1, -1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def _strip_repeats(L, clear, axis):
    """Per strip of the front (a tenth of it wide, STRIP_MIN_PX at least) along `axis` (1: down the rows, the strips
    side by side; 0: across the columns), the repeat of its mean lightness: [(period, prominence, the darkest offset,
    the dark share of a period)]. A strip counts where most of its pixels are clear; its slow trend (a DETREND_PX
    moving average) is taken out; a repeat is the shortest local autocorrelation peak (AC_MIN or more, AC_PROMINENCE
    above the lowest before it, MIN_PERIOD_PX or more apart, MIN_REPEATS times along the strip) whose double is a peak
    too."""
    from scipy.ndimage import uniform_filter1d
    A, C = (L, clear) if axis == 1 else (L.T, clear.T)
    n, m = A.shape
    sw = max(STRIP_MIN_PX, m // 10)
    out = []
    for x0 in range(0, m - sw + 1, sw):
        c, a = C[:, x0:x0 + sw], A[:, x0:x0 + sw]
        cnt = c.sum(1)
        ok = cnt >= sw * 0.6
        hi = int(ok.sum() // MIN_REPEATS)
        if ok.mean() < 0.5 or hi <= MIN_PERIOD_PX:
            continue
        prof = (a * c).sum(1) / np.maximum(cnt, 1)
        idx = np.flatnonzero(ok)
        prof = np.interp(np.arange(n), idx, prof[idx])
        x = prof - uniform_filter1d(prof, size=min(DETREND_PX, (n // 2) * 2 - 1), mode='nearest')
        x = x - x.mean()
        if x.std() < 0.5:  # under half a unit of lightness: no pattern
            continue
        ac = np.correlate(x, x, 'full')[n - 1:]
        ac = ac / ac[0]
        local = [k for k in range(MIN_PERIOD_PX, n - 2) if ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1]
                 and ac[k] >= AC_MIN and ac[k] - ac[1:k].min() >= AC_PROMINENCE]
        # the fundamental: the shortest peak whose double is a peak too (a repeat's harmonics; the slow parts of a strip,
        # its roofline and ground, keep the autocorrelation itself low)
        fund = [k for k in local if k <= hi and any(abs(q - 2 * k) <= max(2, 0.1 * k) for q in local)]
        if not fund:
            continue
        k = fund[0]
        folded = np.array([x[q::k].mean() for q in range(k)])
        out.append((k, float(ac[k] - ac[1:k].min()), int(np.argmin(folded)),
                    float(np.clip((folded < (folded.max() + folded.min()) / 2).mean(), .15, .85))))
    return out


def _repeat(L, clear, axis):
    """The front's repeat along `axis`: the strongest strip's, where another strip repeats within REPEAT_AGREE of it;
    or None."""
    found = _strip_repeats(L, clear, axis)
    if not found:
        return None
    best = max(found, key=lambda r: r[1])
    agree = sum(abs(r[0] - best[0]) <= REPEAT_AGREE * best[0] for r in found)
    return best if agree >= 2 else None


def _photo_box(f, b):
    """The front's projection in photo f: (pixel outline (n, 2), box x0, y0, x1, y1) or None."""
    q = np.array(b['outline_world'], float) @ f['R'].T + f['T']
    if (q[:, 2] < 0.5).any():
        return None
    uv = (q @ f['Kmat'].T)[:, :2] / (q @ f['Kmat'].T)[:, 2:3]
    x0, y0 = int(np.floor(max(uv[:, 0].min(), 0))), int(np.floor(max(uv[:, 1].min(), 0)))
    x1, y1 = int(np.ceil(min(uv[:, 0].max(), f['width']))), int(np.ceil(min(uv[:, 1].max(), f['height'])))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return uv, (x0, y0, x1, y1)


def front_facade(run, f, step, b, out_png):
    """The measured facade of a block's front in photo f (see the module's doc): its fields, the image written."""
    from PIL import Image, ImageDraw
    from toolkit import far_fronts as ff
    box = _photo_box(f, b)
    if box is None:
        return None
    uv, (x0, y0, x1, y1) = box
    img = _photo(run, f)[y0:y1, x0:x1]
    poly = Image.new('1', (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(poly).polygon([(u - x0, v - y0) for u, v in uv], fill=1)
    inside = np.array(poly, bool)
    shape = (f['height'], f['width'])
    sky = ff.full_mask(run, f['camera'], step, ('sky',), shape)[y0:y1, x0:x1]
    covered = ff.full_mask(run, f['camera'], step, NEAR, shape)[y0:y1, x0:x1]
    clear = inside & ~sky & ~covered
    px = img[clear]
    out = {'measured_in': f'{f["camera"]}/{f["index"]:03d}', 'clear_px': int(len(px)), 'box_px': [x0, y0, x1, y1]}
    if len(px) < 30:
        out['kind'] = 'unmeasured'
        return out
    L = np.zeros(clear.shape)
    L[clear] = _lab(px)[:, 0]
    h_px, w_px = y1 - y0, x1 - x0
    m_per_px_y, m_per_px_x = b['height_m'] / max(h_px, 1), b['width_m'] / max(w_px, 1)
    # in pixels: far blocks often stand at an assumed range, so their metres cannot bound the search
    rows, cols = _repeat(L, clear, 1), _repeat(L, clear, 0)
    lum = L[clear]
    if rows or cols:
        wall = np.median(px[lum >= np.median(lum)], 0)
        glass = np.median(px[lum <= np.percentile(lum, GLASS_P)], 0)
        kind = 'windows' if rows and cols else 'window bands' if rows else 'vertical strips'
    else:
        wall = glass = np.median(px, 0)
        kind = 'plain'
    scale = min(2.0, TEX_MAX / max(w_px, h_px))
    W, H = max(8, round(w_px * scale)), max(8, round(h_px * scale))
    tex = Image.new('RGB', (W, H), tuple(int(v) for v in wall))
    d = ImageDraw.Draw(tex)
    g = tuple(int(v) for v in glass)

    def spans(period, n_px):
        k, _, phase, duty = period
        return [((c - k * duty / 2) * scale, (c + k * duty / 2) * scale) for c in np.arange(phase % k, n_px + k, k)]
    ys = spans(rows, h_px) if rows else [(0, H)]
    xs = spans(cols, w_px) if cols else [(0, W)]
    if rows or cols:
        for ya, yb in ys:
            for xa, xb in xs:
                d.rectangle([xa, ya, xb, yb], fill=g)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tex.save(out_png)
    # the front itself: the photo's pixels, the measured facade where something nearer covers it
    photo = np.asarray(Image.fromarray(img).resize((W, H), Image.BILINEAR)).copy()
    fill = np.asarray(Image.fromarray((inside & covered).astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
    photo[fill] = np.asarray(tex)[fill]
    photo_png = out_png.with_name(out_png.stem + '_photo.png')
    Image.fromarray(photo).save(photo_png)
    out.update(photo_png=str(photo_png.relative_to(run)), photo_filled_share=round(float((inside & covered).sum() / max(inside.sum(), 1)), 3))
    out.update(kind=kind, png=str(out_png.relative_to(run)), wall_srgb=wall.round(1).tolist(), glass_srgb=glass.round(1).tolist(),
               floor_m=round(rows[0] * m_per_px_y, 2) if rows else None, column_m=round(cols[0] * m_per_px_x, 2) if cols else None,
               window_share=round((rows[3] if rows else 1) * (cols[3] if cols else 1), 3) if rows or cols else 0.0,
               grid_strength=round(max([x[1] for x in (rows, cols) if x] or [0]), 3))
    return out


def _zbuffer(f, points, shape):
    """The nearest fused static LiDAR return per STEP cell of frame f (inf where none)."""
    c = points @ f['R'].T + f['T']
    front = c[:, 2] > 1
    q = c[front] @ f['Kmat'].T
    uv = q[:, :2] / q[:, 2:3] / STEP
    col, row = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    ok = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    z = np.full(shape, np.inf)
    np.minimum.at(z, (row[ok], col[ok]), c[front][ok, 2])
    return z


def side_faces(run, b, frames, keys, points, out_dir, facade_png=None, wall=None):
    """Each face but the front: photo pixels from the keyframe that sees it largest, else the front's facade (vertical) or
    the wall colour (roof); [{face, source, png | srgb, uv {vertex: [u, v]}, clear_share}]."""
    import cv2
    from PIL import Image
    verts, faces = solid(b)
    centre = verts.mean(0)
    out = []
    for i, face in enumerate(faces[1:], start=1):
        P = verts[face]
        normal = np.cross(P[1] - P[0], P[-1] - P[0])
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        if normal @ (P.mean(0) - centre) < 0:
            normal = -normal  # outward
        if i == 1:
            normal = -np.array([*b['normal_xy'], 0.0])
        if abs(normal[2]) > 0.7:
            out.append({'face': i, 'source': 'wall colour (assumed: a roof or base)', 'srgb': wall})
            continue
        best = None
        corners = P if len(face) == 4 else None
        for key in keys if corners is not None else []:
            f, step = frames.frames[key[:2]], key[2]
            cam = -f['R'].T @ f['T']
            if (cam - P.mean(0)) @ normal <= 0:
                continue
            c = corners @ f['R'].T + f['T']
            if (c[:, 2] < 1.0).any():
                continue
            q = c @ f['Kmat'].T
            uv = q[:, :2] / q[:, 2:3]
            area = abs(cv2.contourArea(uv.astype(np.float32)))
            inside = (uv[:, 0] >= 0).all() and (uv[:, 0] < f['width']).all() and (uv[:, 1] >= 0).all() and (uv[:, 1] < f['height']).all()
            if area >= FACE_MIN_PX and inside and (best is None or area > best[0]):
                best = (area, f, step, uv, c[:, 2])
        if best is None:
            out.append({'face': i, 'source': "the front's facade (no photo sees it; assumed)", 'png': facade_png} if facade_png
                       else {'face': i, 'source': 'wall colour (no photo sees it; assumed)', 'srgb': wall})
            continue
        area, f, step, uv, depth = best
        side = max(np.linalg.norm(corners[1] - corners[0]), 1e-3), max(np.linalg.norm(corners[3] - corners[0]), 1e-3)
        k = math.sqrt(area) / max(math.sqrt(side[0] * side[1]), 1e-3)
        tw, th = (int(np.clip(round(s * k), 8, TEX_MAX)) for s in side)
        a, bb = (np.arange(tw) + .5) / tw, (np.arange(th) + .5) / th
        U, V = np.meshgrid(a, bb)
        pts = (corners[0] * ((1 - U) * (1 - V))[..., None] + corners[1] * (U * (1 - V))[..., None]
               + corners[2] * (U * V)[..., None] + corners[3] * ((1 - U) * V)[..., None])
        c = pts.reshape(-1, 3) @ f['R'].T + f['T']
        q = c @ f['Kmat'].T
        px = (q[:, :2] / q[:, 2:3]).reshape(th, tw, 2).astype(np.float32)
        photo = _photo(run, f)
        tex = cv2.remap(photo, px[..., 0], px[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        shape = (f['height'] // STEP, f['width'] // STEP)
        bad = np.zeros(shape, bool)
        for prompts in (('sky',), NEAR):
            m = ps.mask(run, f['camera'], step, prompts)
            if m is not None:
                bad[:m.shape[0], :m.shape[1]] |= m[:shape[0], :shape[1]]
        zb = _zbuffer(f, points, shape) if points is not None else None
        ci = np.clip((px[..., 0] / STEP).astype(int), 0, shape[1] - 1)
        ri = np.clip((px[..., 1] / STEP).astype(int), 0, shape[0] - 1)
        invalid = bad[ri, ci]
        if zb is not None:
            invalid |= zb[ri, ci] < c[:, 2].reshape(th, tw) - OCCLUDED_M
        clear_share = float(1 - invalid.mean())
        fill = np.median(tex[~invalid], 0) if (~invalid).sum() >= 20 else np.asarray(wall if wall is not None else [128, 128, 128])
        tex[invalid] = fill
        png = out_dir / f'{b["id"]}_face{i}.png'
        png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(tex[::-1].astype(np.uint8)).save(png)  # rows bottom-up: v = 0 at the first corner's edge
        uvs = {face[0]: [0, 0], face[1]: [1, 0], face[2]: [1, 1], face[3]: [0, 1]}
        out.append({'face': i, 'source': f'photo {f["camera"]}/{f["index"]:03d}', 'png': str(png.relative_to(run)),
                    'uv': {str(v): uvs[v] for v in face}, 'clear_share': round(clear_share, 3), 'photo_px': int(area)})
    return out


def textures(run, blocks, out_rel, every=EVERY):
    """The measured facade on each block's front and the photos' pixels on its other faces (fields added in place)."""
    from toolkit.look import Frames
    run = pathlib.Path(run)
    frames = Frames(run)
    steps = {(c, fr['index']): s for c, fr, s in ps.keyframes(run)}
    keys = [(c, fr['index'], s) for c, fr, s in ps.keyframes(run, every)]
    fused = run / 'derived/geometry/static_fused_v001.npz'
    points = np.load(fused)['points'][::4] if fused.is_file() else None
    stem = pathlib.Path(out_rel)
    fronts, sides = run / stem.parent / f'{stem.stem}_fronts', run / stem.parent / f'{stem.stem}_sides'
    for b in blocks:
        cam, idx = b['view'].split('/')
        f = frames.frames[(cam, int(idx))]
        fac = front_facade(run, f, steps.get((cam, int(idx))), b, fronts / f'{b["id"]}.png')
        if fac:
            b['facade'] = fac
            box = _photo_box(f, b)
            if box and not b.get('uv'):
                uv, (x0, y0, x1, y1) = box
                b['uv'] = [[round(float((u - x0) / (x1 - x0)), 5), round(float(1 - (v - y0) / (y1 - y0)), 5)] for u, v in uv]
            b['evidence']['front'] = ('its photo\'s facade pixels, where something nearer covers them a '
                                      'facade measured from the clear pixels; sky cut out; in the photo\'s exposure')
        wall = [round(float(v), 1) for v in (fac or {}).get('wall_srgb', [128, 128, 128])]
        b['faces'] = side_faces(run, b, frames, keys, points, sides, (fac or {}).get('png'), wall)
        b['evidence']['sides'] = 'the photos\' pixels where a photo sees a face (rectified), else the front\'s facade (assumed)'
    return {'fronts': sum(1 for b in blocks if b.get('facade', {}).get('photo_png')),
            'by_front_kind': {k: sum(b.get('facade', {}).get('kind') == k for b in blocks) for k in ('windows', 'window bands', 'vertical strips', 'plain', 'unmeasured')},
            'faces_from_photos': sum(1 for b in blocks for x in b['faces'] if x['source'].startswith('photo')),
            'faces': sum(len(b['faces']) for b in blocks)}

