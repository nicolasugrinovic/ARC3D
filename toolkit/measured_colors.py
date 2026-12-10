"""measured_colors: the colour of any surface from the photos, as an albedo the neutral light renders as itself (feature
measured_colors).

A surface is given as world points on it (with their normals: a mesh's faces sampled, a polygon, LiDAR points) or as a
mask prompt (outdoor3D's or astra segment's). In every EVERY-th keyframe of every camera, its points are kept where they
are in view, the nearest static thing in their cell (a depth buffer of the fused static LiDAR, so a near building or
wall in front hides them), not on another object's mask (cars, people, trees, poles: OBJECTS, less the surface's own
class) and not on the sky (astra segment's sky masks, where present). Each kept pixel (a quarter-resolution value, the
mean of 4 x 4 photo pixels, linear RGB) is divided by its photo's gains (camera_gains: the reference camera's exposure
and white balance) and by the light its face gets against lit open ground (the neutral light's anchor): the sun on it
(astra sun's direction and energy) plus the sky it sees (half the sky for a wall, SKY_VISIBILITY of it at street level)
and the ground's bounce, so a wall that reads darker in the photos only because it gets less light is not built
darker. The median over all kept pixels is the albedo; with it the views and pixels used and the spread between views.
On this scale the lit road's own colour is its albedo (the neutral light shows lit open ground at its albedo), so the
road tile is scaled to it and every measured colour sits beside it. A face no camera sees takes a dark neutral grey
(UNSEEN_SHARE of the seen faces' luminance, assumed). No photo pixels are copied onto geometry.
"""
import json
import math
import pathlib

import numpy as np

from toolkit import photo_stats as ps

EVERY = 4
SKY_VISIBILITY = 0.6     # as toolkit/sun.py: the share of the sky open ground in a street sees (assumed)
GROUND_BOUNCE = 0.15     # the ground's albedo for the light a wall gets from below (assumed)
UNSEEN_SHARE = 0.35      # a face no camera sees: this share of the seen faces' luminance, grey (assumed)
MIN_PIXELS = 12          # fewer kept pixels in a view: the view does not count
CELL = 2                 # depth-buffer cell, quarter-resolution pixels


class Light:
    """The measured light (astra sun's file) or the default daylight: irradiance of a face against lit open ground."""

    def __init__(self, sun=None):
        if sun:
            self.energy, self.to_sun, self.sky = sun['sun_energy'], np.array(sun['direction_to_sun_world'], float), sun['world_strength']
        else:  # toolkit/defaults/appearance_v001.json's sun, seen from configure_render_v003
            self.energy, self.to_sun, self.sky = 0.8, np.array([0.2, -0.53, 0.8]) / np.linalg.norm([0.2, -0.53, 0.8]), 0.67
        self.anchor = self.energy * max(self.to_sun[2], 0) + math.pi * self.sky * SKY_VISIBILITY

    def factor(self, normals, lit=True, visibility=SKY_VISIBILITY):
        """(n,) irradiance of faces with these unit normals against lit open ground; `visibility`: the share of the sky
        the surface's level would see (SKY_VISIBILITY in a street, 1 for a far building in the open)."""
        n = np.atleast_2d(np.asarray(normals, float))
        sun = self.energy * np.clip(n @ self.to_sun, 0, None) * (1.0 if lit else 0.0)
        sky = math.pi * self.sky * visibility * (1 + n[:, 2]) / 2  # a level face sees `visibility` of the sky, a wall half that
        ground = GROUND_BOUNCE * self.anchor * (1 - n[:, 2]) / 2
        return (sun + sky + ground) / self.anchor


class Views:
    """The keyframe photos, at a quarter of their resolution, with what hides what."""

    def __init__(self, run, gains=None, every=EVERY, cameras=None):
        self.run = pathlib.Path(run)
        self.cams = json.loads((self.run / 'derived/cameras/camera_specs_v001.json').read_text())
        self.gain = gains or (lambda cam, frame: np.ones(3))
        pts = np.load(self.run / 'derived/geometry/static_fused_v001.npz')['points'].astype(np.float64)
        rng = np.random.default_rng(0)
        self.buffer_points = pts[rng.choice(len(pts), min(150000, len(pts)), replace=False)]
        steps = {(c, f['index']): s for c, f, s in ps.keyframes(self.run)}
        self.views = [(cam, f, steps.get((cam, f['index'])))
                      for cam in (cameras or self.cams['camera_order']) for f in self.cams['cameras'][cam]['frames'][::every]]
        self._cache = {}

    def _setup(self, cam, f):
        key = (cam, f['index'])
        if key not in self._cache:
            spec = self.cams['cameras'][cam]
            W, H = spec['width'] // ps.STEP, spec['height'] // ps.STEP
            K, M = np.array(f['K']), np.linalg.inv(np.array(f['world_from_cv']))
            uv, z = self.project(K, M, self.buffer_points)
            ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            gw = W // CELL + 1
            depth = np.full((H // CELL + 1) * gw, np.inf)
            np.minimum.at(depth, (uv[ok, 1] // CELL).astype(int) * gw + (uv[ok, 0] // CELL).astype(int), z[ok])
            self._cache = {key: (W, H, K, M, depth, gw)}  # one view at a time keeps the memory flat
        return self._cache[key]

    @staticmethod
    def project(K, M, x):
        c = x @ M[:3, :3].T + M[:3, 3]
        uv = (c[:, :2] / np.maximum(c[:, 2:3], 1e-6)) @ K[:2, :2].T + K[:2, 2]
        return uv / ps.STEP, c[:, 2]

    def masks(self, cam, step, prompts):
        return ps.mask(self.run, cam, step, tuple(prompts)) if step is not None else None


def points_color(views, points, normals, light, own=(), behind_lidar=True, need_not_sky=True, lit=True, visibility=SKY_VISIBILITY):
    """Albedo [r, g, b] (linear) of a surface sampled at world `points` with unit `normals`, and how it was measured."""
    points, normals = np.asarray(points, float), np.asarray(normals, float)
    factor = light.factor(normals, lit, visibility) if light is not None else np.ones(len(points))  # None: the colour as seen
    per_view, values = [], []
    exclude = [p for p in ps.OBJECTS if p not in own]
    for cam, f, step in views.views:
        W, H, K, M, depth, gw = views._setup(cam, f)
        uv, z = views.project(K, M, points)
        centre = -M[:3, :3].T @ M[:3, 3]
        facing = np.sum(normals * (centre - points), 1) > 0
        ok = facing & (z > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        if ok.sum() < MIN_PIXELS:
            continue
        idx = np.flatnonzero(ok)
        cell = (uv[idx, 1] // CELL).astype(int) * gw + (uv[idx, 0] // CELL).astype(int)
        near = depth[cell]
        idx = idx[(z[idx] <= near * 1.05 + 0.3) | (~np.isfinite(near)) | (behind_lidar & (near > 60))]
        if len(idx) < MIN_PIXELS:
            continue
        u, v = uv[idx, 0].astype(int), uv[idx, 1].astype(int)
        hide = views.masks(cam, step, exclude)
        keep = np.ones(len(idx), bool) if hide is None else ~hide[v, u]
        if need_not_sky:
            sky = views.masks(cam, step, ('sky',))
            if sky is not None:
                keep &= ~sky[v, u]
        if keep.sum() < MIN_PIXELS:
            continue
        img = ps.photo(views.run, dict(f))
        rgb = img[v[keep], u[keep]] / views.gain(cam, f['index']) / factor[idx[keep], None]
        per_view.append({'camera': cam, 'frame': f['index'], 'pixels': int(keep.sum()), 'median': np.median(rgb, 0).round(4).tolist()})
        values.append(rgb)
    if not values:
        return None
    allv = np.concatenate(values)
    meds = np.array([p['median'] for p in per_view])
    spread = float(np.median(np.abs(np.log(np.maximum(meds.mean(1), 1e-5)) - np.log(max(np.median(meds.mean(1)), 1e-5)))))
    return {'albedo': np.median(allv, 0).round(4).tolist(), 'views': len(per_view), 'pixels': int(len(allv)),
            'spread_log_between_views': round(spread, 3), 'per_view': per_view}


def mask_color(views, prompts, light, normal=None, frames=None, lit=True):
    """Albedo of whatever a mask prompt covers (e.g. 'fence' for railings), with a vertical face toward each camera
    assumed when no normal is given."""
    values, per_view = [], []
    others = [p for p in ps.OBJECTS if p not in prompts]
    for cam, f, step in views.views:
        if step is None or (frames is not None and f['index'] not in frames):
            continue
        m = views.masks(cam, step, prompts)
        if m is None or m.sum() < MIN_PIXELS:
            continue
        hide = views.masks(cam, step, others)
        if hide is not None:
            m = m & ~hide
        if m.sum() < MIN_PIXELS:
            continue
        M = np.linalg.inv(np.array(f['world_from_cv']))
        if normal is None:  # a vertical face looking back at the camera
            fwd = M[:3, :3].T @ np.array([0, 0, 1.0])
            n = -np.array([fwd[0], fwd[1], 0]) / max(np.hypot(fwd[0], fwd[1]), 1e-6)
        else:
            n = np.asarray(normal, float)
        img = ps.photo(views.run, dict(f))
        rgb = img[m] / views.gain(cam, f['index']) / light.factor(n[None], lit)[0]
        per_view.append({'camera': cam, 'frame': f['index'], 'pixels': int(m.sum()), 'median': np.median(rgb, 0).round(4).tolist()})
        values.append(rgb)
    if not values:
        return None
    allv = np.concatenate(values)
    return {'albedo': np.median(allv, 0).round(4).tolist(), 'views': len(per_view), 'pixels': int(len(allv)), 'per_view': per_view}


def lit_road(views, light):
    """The lit road's albedo on this scale (it renders as itself): outdoor3D's road mask less objects, the lit class."""
    vals = []
    for cam, f, step in views.views:
        road = views.masks(cam, step, ('road',))
        if road is None:
            continue
        objects = views.masks(cam, step, ps.OBJECTS)
        sel = road & ~objects if objects is not None else road
        if sel.sum() < 400:
            continue
        img = ps.photo(views.run, dict(f))
        lum = ps.luminance(img)
        split = ps.road_split(lum[sel])
        shadows = split and split[0] / split[1] >= 1.3 and .1 <= split[2] <= .9  # else overcast: the whole road is lit
        lit_sel = sel & (lum >= split[3]) if shadows else sel
        vals.append(img[lit_sel] / views.gain(cam, f['index']))
    allv = np.concatenate(vals)
    return np.median(allv, 0) / light.factor(np.array([[0, 0, 1.0]]))[0]


def unseen_color(seen_albedo):
    """A face no camera sees: dark neutral grey at UNSEEN_SHARE of the seen faces' luminance (assumed)."""
    y = float(ps.luminance(np.asarray(seen_albedo, float))) * UNSEEN_SHARE
    return [round(y, 4)] * 3


def lab(lin):
    M = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
    xyz = np.asarray(lin, float) @ M.T / np.array([.95047, 1., 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def delta_e(render_linear, photo_linear, gain=None):
    """CIE76 colour difference of a render's median against the photo's, the camera's gain put back on the render."""
    r = np.asarray(render_linear, float) * (np.asarray(gain, float) if gain is not None else 1.0)
    return float(np.linalg.norm(lab(np.clip(r, 0, 1)) - lab(np.asarray(photo_linear, float))))


REGIONS = {'road': ('road',), 'rail': ('fence', 'barrier')}


def regions(run, names, render=None, gains=None, far_context=None, every=EVERY):
    """`astra colors --regions`: per region (road: outdoor3D's road mask; rail: fence and barrier masks; skyline: the far
    context blocks where SAM3 sees no sky), in every EVERY-th keyframe of every camera, the median photo colour after
    the photo's gains (linear: the reference camera's exposure) and, with a render, the same pixels' median there; the
    colour difference with the camera's gain put back on the render. Other objects' masks are left out of every region.
    Returns {region: {photo_linear, render_linear, mean_delta_e, views, per_view}}."""
    from PIL import Image
    from toolkit import far_context as fc
    from toolkit.look import Frames, render_path
    run = pathlib.Path(run)
    views = Views(run, gains, every)
    frames = Frames(run) if 'skyline' in names else None
    blocks = json.loads((run / far_context).read_text())['blocks'] if far_context else []
    out = {n: {'per_view': []} for n in names}
    for cam, f, step in views.views:
        if step is None:
            continue
        img = ps.photo(run, dict(f))
        H, W = img.shape[:2]
        rimg = None
        if render:
            path, _ = render_path(run, render, dict(f, camera=cam))
            if path is None:
                continue
            rimg = ps.linear(np.asarray(Image.open(path).convert('RGB').resize((W, H), Image.Resampling.BOX), float) / 255)
        g = views.gain(cam, f['index'])
        for name in names:
            if name == 'skyline':
                if not blocks:
                    continue
                fr = frames.frames[(cam, f['index'])]
                shape, px, cand, sky, above = fc.candidates(run, fr, step)
                cov = fc.coverage(fr, blocks, shape) & cand
                m = np.array(Image.fromarray(cov).resize((W, H), Image.Resampling.NEAREST), bool)
            else:
                m = views.masks(cam, step, REGIONS[name])
                if m is None:
                    continue
                hide = views.masks(cam, step, [o for o in ps.OBJECTS if o not in REGIONS[name]])
                if hide is not None:
                    m = m & ~hide
            if m.sum() < 100:
                continue
            row = {'camera': cam, 'frame': f['index'], 'pixels': int(m.sum()), 'photo_linear': (np.median(img[m], 0) / g).round(4).tolist()}
            if rimg is not None:
                row['render_linear'] = np.median(rimg[m], 0).round(4).tolist()
                row['delta_e'] = round(delta_e(row['render_linear'], np.median(img[m], 0), g), 2)
            out[name]['per_view'].append(row)
    for name, r in out.items():
        rows = r['per_view']
        r['views'] = len(rows)
        if rows:
            r['photo_linear'] = np.median([x['photo_linear'] for x in rows], 0).round(4).tolist()
            if render:
                r['render_linear'] = np.median([x['render_linear'] for x in rows], 0).round(4).tolist()
                r['mean_delta_e'] = round(float(np.mean([x['delta_e'] for x in rows])), 2)
                ratio = np.median([np.array(x['photo_linear']) / np.maximum(x['render_linear'], 1e-4) for x in rows], 0)
                r['photo_over_render'] = ratio.round(3).tolist()
    return out
