"""sun_image: the sun's direction from the photos and the LiDAR, never from the log's place and time (feature
image_sun: use as little of the logs' information as possible).
astra sun uses it with the feature on; its strength part (the lit/shadow road ratio, the scaling to the default
daylight) is unchanged.

Direction, in this order:
1. The sun's disc, where a camera sees it: in each photo the largest saturated blob of sky pixels (sky as astra sky
   finds it); its centre is the centre of the circle fitted to its edge away from the image border, so a glare cut by
   the frame keeps its centre. A disc is small in an unsaturated sky, round and its glare even around it (a bright
   overcast sky or a cloud is none of these), and its direction is the same in DISC_MIN_PHOTOS photos or more.
2. The shadows: in every IMAGE_EVERY-th keyframe photo the road (outdoor3D's road mask minus every object mask) is
   split into lit and shadowed pixels (photo_stats.road_split) and placed on the ground (RANGE_M from the camera, not
   within EGO_CLEAR_M of the ego car, whose own shadow the LiDAR cannot cast). What casts shadows is a height map of the
   LiDAR, per DSM_CELL_M cell the top above the ground: the fused static points plus that keyframe's own sweep (its
   parked and moving cars); a cell whose top reaches the LiDAR's upward field of view (a wall it sees only the foot of)
   counts as TALL_M high. For each ground point and azimuth the horizon angle (the steepest rise of the height map
   within REACH_M) says from which elevations the sun is hidden there. The sun is the (azimuth, elevation) whose
   predicted shadows agree best with the photos' (Matthews correlation over all ground points), refined to 1 degree,
   if that agreement is MIN_MCC or more; the spread is the range scoring within PEAK_SHARE of the best.
3. Otherwise undetermined (soft or few shadows, an overcast day, and no disc): astra sun writes the default
   daylight's direction, marked assumed.
The sky's brightest side (against each photo's lit road) and each photo's own best fit are reported beside it. The
log's place and time are not read.
"""
import json
import math
import pathlib

import numpy as np

from toolkit import photo_stats as ps
from toolkit.rigid_world import Corrections
from toolkit.runtime import dataset_kind

IMAGE_EVERY = 2           # every second keyframe, as shadow_contrast
RANGE_M = (3.0, 25.0)     # ground points this far from the camera
EGO_CLEAR_M = 5.0         # and not this close to the ego car (its own shadow)
POINTS_PER_PHOTO = 800    # ground points sampled per photo
DSM_CELL_M = 0.25         # height map cell
MIN_OCCLUDER_M = 0.25     # tops lower than this above the ground cast nothing (road noise, curbs)
TALL_M = 60.0             # height given to walls the LiDAR sees only the foot of
CEILING_MARGIN_M = 1.0    # a top this close to the LiDAR's upward reach counts as cut off
REACH_M = 30.0            # how far along the sun's azimuth an occluder is looked for
AZ_STEP_DEG = 5           # coarse azimuth grid; elevations every 1 degree from EL_RANGE
EL_RANGE = (3, 88)
PEAK_SHARE = 0.95         # spread: the (azimuth, elevation) scoring at least this share of the best
SOFT_RATIO = 1.05         # lit/shadow road ratio below which the light is flat: no shadow to fit
MIN_MCC = 0.25            # best agreement below which the direction is undetermined (soft or sparse shadows)
SKY_BIN_DEG = 10
LIDAR_RANGE_M = 60.0     # the farthest the LiDAR is taken to see a wall's top from
DISC_SAT = 0.97           # linear luminance at or above which a sky pixel is saturated (the sun's disc or its glare)
DISC_MIN_PX = 6           # a disc blob at least this many pixels (at the photo-stats grid)
DISC_AGREE_DEG = 3.0      # disc directions from different photos within this of their median are the sun
DISC_MIN_PHOTOS = 3       # and at least this many photos, from at least two keyframes
DISC_MAX_SKY_SHARE = 0.3  # a disc is a small part of the sky; a saturated overcast sky is not a disc
DISC_SKY_MEDIAN = 0.9     # nor is a blob in a sky whose median is this close to saturation
DISC_FIT_RMS = 0.15       # its edge is round: circle fit residual at most this share of the radius
AT_MIN_POINTS = 30        # a photo's road split at a given sun needs this many lit and shadowed points
DISC_EVEN_CV = 0.1        # and its glare even around it: the spread of the 45-degree sectors' median (1.2-2 radii)


def _quat(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def sweeps(run, sample_tokens, ego_min_m):
    """{sample_token: (points in the world frame, sensor centre, points in the sensor frame)} of the keyframe LiDAR
    sweeps (every point, cars too; the ego car's own body, within ego_min_m, left out)."""
    run = pathlib.Path(run)
    meta = run / 'data' / 'v1.0-trainval'
    sd = [r for r in json.loads((meta / 'sample_data.json').read_text())
          if r['sample_token'] in sample_tokens and 'LIDAR_TOP' in r['filename'] and r.get('is_key_frame', True)]
    cal = {r['token']: r for r in json.loads((meta / 'calibrated_sensor.json').read_text())}
    pose = {r['token']: r for r in json.loads((meta / 'ego_pose.json').read_text())}
    origin = np.array(json.loads((run / 'derived/geometry/world_v001.json').read_text())['origin_global'], float)
    corr = Corrections.load(run)  # the rigid world; the identity without it
    out = {}
    for r in sd:
        raw = np.fromfile(run / 'data' / r['filename'], dtype=np.float32).reshape(-1, 5)[:, :3].astype(float)
        c, p = cal[r['calibrated_sensor_token']], pose[r['ego_pose_token']]
        keep = np.linalg.norm(raw[:, :2], axis=1) > ego_min_m
        Rc, Rp = _quat(c['rotation']), _quat(p['rotation'])
        pts = (raw[keep] @ Rc.T + c['translation']) @ Rp.T + p['translation'] - origin
        sensor = Rp @ np.array(c['translation']) + p['translation'] - origin
        if corr:
            pts, sensor = corr.points(pts, r['timestamp']), corr.points(sensor, r['timestamp'])
        out[r['sample_token']] = (pts, sensor, raw[keep])
    return out


class HeightMap:
    """Tops above the ground per cell: the static LiDAR (walls cut off by the LiDAR's reach made TALL_M) and, per
    keyframe, its sweep."""

    def __init__(self, ground, static, track, sensor_up_deg, sensor_z, lo, hi):
        self.ground, self.lo = ground, np.asarray(lo, float)
        self.shape = tuple(np.ceil((np.asarray(hi) - self.lo) / DSM_CELL_M).astype(int) + 1)
        self.static = self._tops(static)
        ij = np.argwhere(self.static > 0)
        if len(ij):
            xy = self.lo + (ij + .5) * DSM_CELL_M
            from scipy.spatial import cKDTree
            far = np.max(np.linalg.norm(track[None, :, :2] - xy[:, None, :], axis=2), axis=1)
            near = cKDTree(track[:, :2]).query(xy)[0]
            reach = np.maximum(np.minimum(far, LIDAR_RANGE_M), near)  # the farthest ego position that still saw the cell
            ceiling = sensor_z + reach * math.tan(math.radians(sensor_up_deg))  # above the ground, as the tops
            top = self.static[ij[:, 0], ij[:, 1]]
            cut = top >= ceiling - CEILING_MARGIN_M
            self.static[ij[cut, 0], ij[cut, 1]] = TALL_M
            self.cut_cells = int(cut.sum())
        else:
            self.cut_cells = 0

    def _tops(self, pts):
        h = np.zeros(self.shape, np.float32)
        ij = np.floor((pts[:, :2] - self.lo) / DSM_CELL_M).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.shape[1])
        ij, z = ij[ok], pts[ok, 2] - self.ground.z(pts[ok, 0], pts[ok, 1])
        np.maximum.at(h, (ij[:, 0], ij[:, 1]), z.astype(np.float32))
        h[h < MIN_OCCLUDER_M] = 0
        return h

    def with_sweep(self, pts):
        return np.maximum(self.static, self._tops(pts))


MARCH_M = np.r_[np.arange(.25, 4, .25), np.arange(4, 12, .5), np.arange(12, REACH_M + .1, 1.0)]  # steps along an azimuth


def horizon(tops, lo, xy, azimuths_deg):
    """(n, len(azimuths)) horizon elevation in degrees at ground points xy from the height map `tops` (cells from
    `lo`): the steepest rise of an occluder's top above the ground along each azimuth (clockwise from +y, north, as
    NOAA's) within REACH_M. The occluder's ground is taken as the point's (about the same within REACH_M)."""
    pad = int(math.ceil(REACH_M / DSM_CELL_M)) + 1
    flat = np.pad(tops, pad).ravel()
    w = tops.shape[1] + 2 * pad
    ij = np.floor((xy - lo) / DSM_CELL_M).astype(np.int64) + pad
    base = ij[:, 0] * w + ij[:, 1]
    inv_t = (1.0 / MARCH_M).astype(np.float32)
    out = np.empty((len(xy), len(azimuths_deg)), np.float32)
    for k, az in enumerate(np.radians(azimuths_deg)):
        off = np.round(np.outer(MARCH_M, [math.sin(az), math.cos(az)]) / DSM_CELL_M).astype(np.int64)
        h = flat[base[:, None] + (off[:, 0] * w + off[:, 1])[None, :]]
        out[:, k] = np.max(h * inv_t[None, :], axis=1)
    return np.degrees(np.arctan(out))


def _mcc_by_elevation(hor, dark, els):
    """Matthews correlation of 'shadowed where the elevation is below the horizon' against the photos' dark road, for
    each elevation (hor: (n,) horizon at one azimuth)."""
    order = np.argsort(hor)
    hs, ds = hor[order], dark[order].astype(float)
    n, pos = len(hs), ds.sum()
    above = n - np.searchsorted(hs, els, side='right')  # points with horizon > el: predicted shadow
    dark_cum = np.r_[0, np.cumsum(ds)]
    tp = pos - dark_cum[n - above]
    fp = above - tp
    fn = pos - tp
    tn = n - tp - fp - fn
    den = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-9))
    return (tp * tn - fp * fn) / den


def observations(run, ground, track):
    """One pass over the photos. Per photo with a road split: its ground points (x, y), their dark flags, its lit/shadow
    ratio and keyframe sample; and for every photo with masks, (camera, frame, luminance, sky mask, lit road) for the
    sky cues (sky as astra sky finds it: above the horizon, no mask, not dark)."""
    rng = np.random.default_rng(0)
    rows, skies = [], []
    for cam, frame, step in ps.keyframes(run, IMAGE_EVERY):
        road, objects = ps.mask(run, cam, step, ('road',)), ps.mask(run, cam, step, ps.OBJECTS)
        if road is None:
            continue
        objects = objects if objects is not None else np.zeros_like(road)
        sel = road & ~objects
        if sel.sum() < 400:
            continue
        lum = ps.luminance(ps.photo(run, frame))
        split = ps.road_split(lum[sel])
        if not split:
            continue
        d, o = ps.rays(frame, lum.shape)
        sky = (d[..., 2] > math.sin(math.radians(2))) & ~objects & ~road
        if sky.sum() >= 500:
            sky &= lum >= .25 * np.quantile(lum[sky], .99)
            skies.append((cam, frame, lum, sky, split[0], d))
        if not .05 <= split[2] <= .95:
            continue
        dd, l = d[sel], lum[sel]
        a, b, c = ground.plane
        den = dd[:, 2] - a * dd[:, 0] - b * dd[:, 1]
        t = (a * o[0] + b * o[1] + c - o[2]) / np.where(np.abs(den) < 1e-6, -1e-6, den)
        xy = o[:2] + t[:, None] * dd[:, :2]
        ego = track[int(np.argmin(np.linalg.norm(track[:, :2] - o[:2], axis=1)))]
        r = np.linalg.norm(xy - o[:2], axis=1)
        ok = (t > 0) & (r > RANGE_M[0]) & (r < RANGE_M[1]) & (np.linalg.norm(xy - ego[:2], axis=1) > EGO_CLEAR_M)
        idx = np.flatnonzero(ok)
        if len(idx) < 100:
            continue
        idx = rng.choice(idx, min(POINTS_PER_PHOTO, len(idx)), replace=False)
        rows.append({'camera': cam, 'frame': frame['index'], 'sample': frame['sample_token'], 'xy': xy[idx],
                     'dark': l[idx] < split[3], 'lit_over_shadow': split[0] / split[1], 'lum': l[idx]})
    return rows, skies


def sky_cue(skies):
    """The azimuth (degrees, clockwise from north) where the sky is brightest against each photo's lit road (the 95th
    percentile per SKY_BIN_DEG bin over all photos), and the profile."""
    vals = [[] for _ in range(360 // SKY_BIN_DEG)]
    for cam, frame, lum, sky, lit, d in skies:
        az = ((np.degrees(np.arctan2(d[..., 0], d[..., 1])) % 360)[sky] // SKY_BIN_DEG).astype(int)
        rel = lum[sky] / lit
        for k in np.unique(az):
            vals[k].extend(rel[az == k].tolist())
    bins = np.array([np.quantile(v, .95) if len(v) > 200 else np.nan for v in vals])
    if np.all(np.isnan(bins)):
        return None
    k = int(np.nanargmax(bins))
    return {'azimuth_deg': (k + .5) * SKY_BIN_DEG, 'profile': [None if np.isnan(x) else round(float(x), 3) for x in bins]}


def _circle(rr, cc):
    """Least-squares circle through points (rows, cols): (row, col, radius, rms) or None."""
    A = np.c_[cc, rr, np.ones(len(rr))]
    sol, *_ = np.linalg.lstsq(A, -(cc ** 2 + rr ** 2), rcond=None)
    xc, yc = -sol[0] / 2, -sol[1] / 2
    r2 = xc ** 2 + yc ** 2 - sol[2]
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    return yc, xc, r, float(np.sqrt(np.mean((np.hypot(cc - xc, rr - yc) - r) ** 2)))


def sun_disc(skies):
    """The sun's direction where a camera sees it: in each photo the largest saturated blob of sky pixels (the disc and
    its glare); its centre is the centre of the circle fitted to the blob's edge away from the image border (a glare
    cut by the frame's top keeps its centre). A disc is small in an unsaturated sky, round (DISC_FIT_RMS) and its
    glare even around it (DISC_EVEN_CV): a bright overcast sky or a cloud is none of these. Directions from DISC_MIN_PHOTOS or more photos (two keyframes or more)
    within DISC_AGREE_DEG of their median are the sun: a static direction, while bright clouds and reflections move
    across the frames. Returns None when no disc is seen."""
    from scipy.ndimage import binary_erosion, label
    dirs, src = [], []
    for cam, frame, lum, sky, lit, d in skies:
        sat = sky & (lum >= DISC_SAT)
        lab, n = label(sat)
        if not n:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < DISC_MIN_PX:
            continue
        blob = lab == k
        edge = blob & ~binary_erosion(blob)
        h, w = blob.shape
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = False
        rr, cc = np.nonzero(edge)
        if len(rr) < 12:
            continue
        fit = _circle(rr.astype(float), cc.astype(float))
        if fit is None:
            continue
        yc, xc, r, rms = fit
        if r > .6 * h or rms > DISC_FIT_RMS * max(r, 1) or not (0 <= yc < h and 0 <= xc < w):
            continue
        if blob.sum() > DISC_MAX_SKY_SHARE * sky.sum() or np.median(lum[sky]) >= DISC_SKY_MEDIAN:
            continue
        yy, xx = np.mgrid[0:h, 0:w]
        rad, ang = np.hypot(xx - xc, yy - yc), np.arctan2(yy - yc, xx - xc)
        ring = (rad >= 1.2 * r) & (rad < 2 * r) & sky
        sectors = [np.median(lum[ring & (ang >= a) & (ang < a + np.pi / 4)]) for a in np.arange(-np.pi, np.pi, np.pi / 4)
                   if (ring & (ang >= a) & (ang < a + np.pi / 4)).sum() > 10]
        if len(sectors) < 3 or np.std(sectors) > DISC_EVEN_CV * np.mean(sectors):
            continue
        K = np.array(frame['K'], float)
        M = np.array(frame['world_from_cv'], float)
        v = M[:3, :3] @ np.linalg.inv(K) @ np.array([(xc + .5) * ps.STEP, (yc + .5) * ps.STEP, 1.0])
        dirs.append(v / np.linalg.norm(v))
        src.append((cam, frame['index']))
    if len(dirs) < DISC_MIN_PHOTOS:
        return None
    dirs = np.array(dirs)
    med = np.median(dirs, 0)
    med /= np.linalg.norm(med)
    ang = np.degrees(np.arccos(np.clip(dirs @ med, -1, 1)))
    inl = ang <= DISC_AGREE_DEG
    if inl.sum() < DISC_MIN_PHOTOS or len({src[i][1] for i in np.flatnonzero(inl)}) < 2:
        return None
    v = dirs[inl].mean(0)
    v /= np.linalg.norm(v)
    return {'direction': v, 'azimuth_deg': round(float(np.degrees(np.arctan2(v[0], v[1])) % 360), 1),
            'elevation_deg': round(float(np.degrees(np.arcsin(v[2]))), 1), 'photos': int(inl.sum()),
            'spread_deg': round(float(np.percentile(ang[inl], 90)), 2),
            'views': sorted({f'{c}/{i}' for c, i in (src[j] for j in np.flatnonzero(inl))})[:8]}


def at_direction(obs, by_sample, sw, hm, lo, to_sun):
    """The photos' road at a given sun (the log's): per photo, the road both the height map and the photo
    put in an open shadow there (the static height map: buildings, trees, poles; not under a car, where the sky is mostly
    hidden too) against the road both see lit (the height map alone is too coarse: thin poles, cut-off walls):
    {lit_over_shadow (median over photos with AT_MIN_POINTS of each), photos, mcc (the shadows predicted there against
    the photos' dark road)}."""
    to_sun = np.asarray(to_sun, float)
    el = math.degrees(math.asin(max(-1.0, min(1.0, to_sun[2]))))
    az = math.degrees(math.atan2(to_sun[0], to_sun[1])) % 360
    if el <= 0:
        return {'note': 'the sun is below the horizon'}
    preds, darks, ratios = [], [], []
    for sample, ids in by_sample.items():
        tops = hm.with_sweep(sw[sample][0]) if sample in sw else hm.static
        for i in ids:
            pred = horizon(tops, lo, obs[i]['xy'], [az])[:, 0] > el
            preds.append(pred)
            darks.append(obs[i]['dark'])
            lum, dark = obs[i]['lum'], obs[i]['dark']
            # open shadows only (buildings, trees, poles: the static height map; under a car the sky is mostly hidden too),
            # where the height map and the photo agree; lit road both see, away from any car's shadow
            static = horizon(hm.static, lo, obs[i]['xy'], [az])[:, 0] > el
            sh, lit = static & dark, ~pred & ~dark
            if sh.sum() >= AT_MIN_POINTS and lit.sum() >= AT_MIN_POINTS:
                ratios.append(float(np.median(lum[lit]) / max(np.median(lum[sh]), 1e-6)))
    P, D = np.concatenate(preds), np.concatenate(darks)
    tp, fp = float((P & D).sum()), float((P & ~D).sum())
    fn, tn = float((~P & D).sum()), float((~P & ~D).sum())
    den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-9))
    return {'azimuth_deg': round(az, 2), 'elevation_deg': round(el, 2),
            'lit_over_shadow': round(float(np.median(ratios)), 3) if ratios else None, 'photos': len(ratios),
            'predicted_shadow_share': round(float(P.mean()), 3), 'mcc': round((tp * tn - fp * fn) / den, 3)}


def image_sun(run, debug=False, at=None):
    """The sun's direction from the images and the LiDAR: {direction_to_sun_world (unit, world frame; None when
    undetermined), solar_azimuth_deg, solar_elevation_deg, image_sun: {determined, source (sun_disc | shadows), reason,
    photos, ground_points, lit_over_shadow_median, sun_disc, shadow_fit, mcc, spread, votes, sky_cue, height_map,
    seconds}}. `debug` adds the arrays the check overlays use. `at` (a direction to the sun, the log's):
    image_sun.at_given, the photos' road split by the shadows the height map casts at that sun (at_direction)."""
    import time
    t0 = time.time()
    run = pathlib.Path(run)
    from toolkit.sidewalks import Ground
    ground = Ground(run)
    world = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    track = np.array([[p['x'], p['y'], p['z']] for p in world['ground_profile']]) if world.get('ground_profile') else \
        np.array(world['ego_path_local'])[:, :3]
    obs, skies = observations(run, ground, track)
    disc = sun_disc(skies)
    sky = sky_cue(skies)
    ratio = float(np.median([o['lit_over_shadow'] for o in obs])) if obs else None
    base = {'photos': len(obs), 'ground_points': int(sum(len(o['xy']) for o in obs)),
            'lit_over_shadow_median': None if ratio is None else round(ratio, 3),
            'sun_disc': None if disc is None else {k: v for k, v in disc.items() if k != 'direction'}}
    if not obs or ratio < SOFT_RATIO:
        if disc:
            v = disc['direction']
            return {'direction_to_sun_world': [round(float(x), 5) for x in v], 'solar_azimuth_deg': disc['azimuth_deg'],
                    'solar_elevation_deg': disc['elevation_deg'], 'image_sun': dict(base, determined=True, source='sun_disc')}
        return {'direction_to_sun_world': None, 'image_sun': dict(base, determined=False,
                reason=f'flat light: lit/shadow {ratio} < {SOFT_RATIO}' if obs else 'no road split into lit and shadow')}
    ego_min = 3.5 if dataset_kind(run) == 'ss3dm' else 2.0
    sw = sweeps(run, {o['sample'] for o in obs}, ego_min)
    sensor_z = float(np.median([s[1][2] - ground.z(np.array([s[1][0]]), np.array([s[1][1]]))[0] for s in sw.values()]))
    up = float(np.median([np.percentile(np.degrees(np.arctan2(s[2][:, 2], np.linalg.norm(s[2][:, :2], axis=1))), 99.9)
                          for s in sw.values()]))
    static = np.load(run / 'derived/geometry/static_fused_v001.npz')['points'].astype(float)
    allxy = np.concatenate([o['xy'] for o in obs])
    lo, hi = allxy.min(0) - REACH_M, allxy.max(0) + REACH_M
    static = static[np.all((static[:, :2] >= lo) & (static[:, :2] <= hi), axis=1)]
    hm = HeightMap(ground, static, track, up, sensor_z, lo, hi)
    coarse = np.arange(0, 360, AZ_STEP_DEG)
    els = np.arange(EL_RANGE[0], EL_RANGE[1] + 1, 1.0)
    hors, darks, photo_of = [], [], []
    by_sample = {}
    for i, o in enumerate(obs):
        by_sample.setdefault(o['sample'], []).append(i)
    for sample, ids in by_sample.items():
        tops = hm.with_sweep(sw[sample][0]) if sample in sw else hm.static
        xy = np.concatenate([obs[i]['xy'] for i in ids])
        hors.append(horizon(tops, lo, xy, coarse))
        darks.append(np.concatenate([obs[i]['dark'] for i in ids]))
        photo_of.append(np.concatenate([np.full(len(obs[i]['xy']), i) for i in ids]))
    H, D, P = np.concatenate(hors), np.concatenate(darks), np.concatenate(photo_of)
    score = np.stack([_mcc_by_elevation(H[:, k], D, els) for k in range(len(coarse))])  # (az, el)
    k, e = np.unravel_index(np.argmax(score), score.shape)
    # refine the azimuth to 1 degree around the coarse best
    fine = (coarse[k] + np.arange(-AZ_STEP_DEG, AZ_STEP_DEG + 1)) % 360
    hors_f = []
    for sample, ids in by_sample.items():
        tops = hm.with_sweep(sw[sample][0]) if sample in sw else hm.static
        hors_f.append(horizon(tops, lo, np.concatenate([obs[i]['xy'] for i in ids]), fine))
    Hf = np.concatenate(hors_f)
    score_f = np.stack([_mcc_by_elevation(Hf[:, j], D, els) for j in range(len(fine))])
    j, e = np.unravel_index(np.argmax(score_f), score_f.shape)
    az, el, best = float(fine[j]), float(els[e]), float(score_f[j, e])
    near = np.argwhere(score >= PEAK_SHARE * score.max())
    az_near = coarse[near[:, 0]]
    span = (az_near - az + 180) % 360 - 180
    votes = []
    for i in range(len(obs)):
        m = P == i
        if m.sum() < 100 or D[m].all() or not D[m].any():
            continue
        s = np.stack([_mcc_by_elevation(H[m, kk], D[m], els) for kk in range(len(coarse))])
        kk, ee = np.unravel_index(np.argmax(s), s.shape)
        votes.append({'camera': obs[i]['camera'], 'frame': obs[i]['frame'], 'azimuth_deg': int(coarse[kk]),
                      'elevation_deg': int(els[ee]), 'mcc': round(float(s[kk, ee]), 3)})
    va = np.radians([v['azimuth_deg'] for v in votes]) if votes else np.zeros(0)
    circ_sd = float(np.degrees(math.sqrt(-2 * math.log(max(np.hypot(np.cos(va).mean(), np.sin(va).mean()), 1e-9))))) if len(va) else None
    shadow = {'azimuth_deg': az, 'elevation_deg': el}
    source = 'shadows' if best >= MIN_MCC else None
    if disc:  # the disc, where a camera sees it, is the direct measurement; the shadow fit is reported beside it
        az, el, source = disc['azimuth_deg'], disc['elevation_deg'], 'sun_disc'
    determined = source is not None
    direction = [math.sin(math.radians(az)) * math.cos(math.radians(el)), math.cos(math.radians(az)) * math.cos(math.radians(el)),
                 math.sin(math.radians(el))]
    info = dict(base, determined=determined, source=source, shadow_fit=shadow,
                reason=None if determined else f'best agreement {best:.2f} < {MIN_MCC} and no sun disc in view',
                mcc=round(best, 3), mcc_at_coarse_median=round(float(np.median(score)), 3),
                spread={'azimuth_deg': [round(az + float(span.min()), 1), round(az + float(span.max()), 1)],
                        'elevation_deg': [float(els[near[:, 1]].min()), float(els[near[:, 1]].max())]},
                votes={'photos': len(votes), 'azimuth_circular_sd_deg': None if circ_sd is None else round(circ_sd, 1),
                       'elevation_median_deg': float(np.median([v['elevation_deg'] for v in votes])) if votes else None,
                       'per_photo': votes},
                sky_cue=None if sky is None else dict(sky, off_by_deg=round(abs((sky['azimuth_deg'] - az + 180) % 360 - 180), 1)),
                height_map={'cell_m': DSM_CELL_M, 'cut_off_cells': hm.cut_cells, 'lidar_up_deg': round(up, 2),
                            'sensor_height_m': round(sensor_z, 2)},
                seconds=round(time.time() - t0, 1))
    if at is not None:
        info['at_given'] = at_direction(obs, by_sample, sw, hm, lo, at)
    out = {'direction_to_sun_world': [round(x, 5) for x in direction] if determined else None,
           'solar_azimuth_deg': round(az, 1), 'solar_elevation_deg': round(el, 1), 'image_sun': info}
    if debug:
        out['_debug'] = {'H': H, 'D': D, 'P': P, 'obs': obs, 'score': score, 'coarse': coarse, 'els': els}
    return out
