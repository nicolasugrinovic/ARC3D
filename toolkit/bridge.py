"""bridge: the railings and barriers along the street, measured (feature bridge_tool).

    python -m toolkit.bridge --run RUN_DIR --out derived/static/bridge_vNNN.json [--no-style]

Position, from the fused static LiDAR (derived/geometry/static_fused_v001.npz): a railing cell (CELL_M) holds
MIN_BAND or more returns between BAND_Z above the local ground, spread over MIN_SPREAD_M of height, and few from HIGH_Z
up (a wall goes on up). Per window of WINDOW_M along the street (step half of it), the lateral histogram of those
returns has peaks; a peak with PEAK_MIN_PTS within PEAK_NEAR_M and at least PEAK_NARROW of those within PEAK_WIDE_M
is a line there (a railing or a barrier is under a metre thick; returns scattered over the road are not). Peaks link
into chains (LINK_T_M across, LINK_GAP_M along) and chains broken by a lamp pedestal join where one's extrapolation
meets the next (MERGE_GAP_M, MERGE_T_M): a world polyline that follows the bridge's own direction and curve, never one
offset along the street's axis. Per line: the RMS distance of its returns; the surface it stands on per vertex,
one smooth profile along the whole line (surface_under: the road's grade beside it, ROAD_SIDE_M towards the road from
the line or from its inner neighbour, fitted by a robust quadratic along the line, plus one kerb offset from the returns
BASE_SIDE_M on its road side; a lamp pedestal, a parked car or another surface at an end does not bend it); heights above that surface from a 5 cm histogram (the top is where the
returns fall under PLATEAU_SHARE of their plateau; a barrier's beam band its 20th-80th percentile; a barrier's parts,
barrier_parts: a wall with a rail on it and a girder behind it, where the returns show both); its extent along
the street; neighbouring lines and their spacing; `beyond`: the share of cells 1-3 m outside it (away from the road)
with ground returns and 1.5-6 m out with any return (water and voids return none). Kinds: `bridge_railing` (nothing
beyond: BRIDGE_BEYOND, BRIDGE_BEYOND_ANY), `bridge_barrier` (a line 1.5-4 m inside a bridge railing over at least
BARRIER_OVERLAP of its length; of two bridge railings that close, the one nearer the road), else `railing_or_fence`
(not built unless the agent sets `build`). A bridge line whose measured top is above MAX_TOP_M is not a railing (a glass
shopfront returns little above it and nothing beyond): `railing_or_fence`, not built; nor is one up to 1.5 m outside a
bridge railing that covers most of it (nothing of the bridge lies beyond its railing), nor one too sparse to measure
(under MIN_PLATEAU returns per 5 cm on its plateau).

Style, from the photos (skipped with --no-style): the views (camera, keyframe) that see the line side-on from
STYLE_RANGE_M over STYLE_MIN_PX; in each, the band from its surface to top + 0.2 m is sampled through the exact camera
into a straightened strip (STRIP_M along the line and in height). Balusters (railings only: a barrier's strip shows the
railing behind it): the first clear peak in BALUSTER_RANGE_M of the autocorrelation of the vertical edges between
0.3 m and the top, averaged over the views (MIN_PEAK). Posts: the photos (the strip's columns with balusters filtered
out, autocorrelated) and the LiDAR (returns per 5 cm along the line, autocorrelated) must agree within POST_AGREE,
else not measured. Colour: the median of the parts' pixels per view (a barrier's steel band and concrete base, a
railing's balusters), divided by that photo's gains (--gains, astra camera-gains: the reference camera's exposure) into
`color_rgb_measured` and `base_color_rgb_measured`, with each view's value and their spread. Recorded, not used by
the build (its default colours stay): at the photos' resolution thin balusters and beams mix with the water or sky
behind them, so a white railing over water measured as dark as the water, and the views agreed. Without gains only
`color_rgb_draft` (as seen).

Writes the JSON (lines with polyline_xy, base_z, heights, build_heights, kind, build, spread, neighbours, beyond,
style) and a .jpg sheet (each built line's bottom and top drawn on the photo that sees it longest), never overwriting;
logs. Name the file in the recipe as `bridge` and set the street spec's `bridge.parapets` to false: the build makes the
lines marked `build` (apply_bridge_v001) instead of the fixed parapets. Inside a trial the feature `bridge_tool`
switches it.
"""
import argparse
import json
import os
import pathlib
import re
import sys
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '8')  # many small SVDs and histograms on many cores: more threads only cost CPU
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import numpy as np  # noqa: E402

from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json  # noqa: E402
from toolkit.sidewalks import Ground  # noqa: E402

PRODUCER = 'toolkit.bridge'
FEATURE = 'bridge_tool'


class BridgeError(RuntimeError):
    pass

CELL_M = 0.4
BAND_Z = (0.3, 1.6)
HIGH_Z = 1.9
MIN_BAND = 2
MIN_SPREAD_M = 0.15
HIGH_SHARE = 0.1
JOIN_M = 0.45
MIN_LEN_M = 8.0
MAX_WIDTH_M = 1.0
NEAR_GROUND_M = 1.0
DEM_M = 2.0       # local ground: the 5th percentile height per DEM_M cell, the lowest over its 3x3 neighbourhood
WINDOW_M = 3.0
BASE_SIDE_M = (0.3, 1.2)
ROAD_SIDE_M = (1.5, 4.0)
KERB_M = (-0.05, 0.3)
PEAK_MIN_PTS = 10
PEAK_NEAR_M = 0.5
PEAK_WIDE_M = 2.0
PEAK_NARROW = 0.5
NMS_M = 1.0
LINK_T_M = 0.6
LINK_GAP_M = 6.0
MERGE_GAP_M = 8.0
MERGE_T_M = 0.7
BRIDGE_BEYOND_ANY = 0.3  # returns at any height 1.5-6 m beyond: a wall or a building there, not open water
BARRIER_OVERLAP = 0.6  # a bridge's barrier runs beside its railing over most of its length
BRIDGE_BEYOND = 0.15  # ground returns beyond a bridge railing: water and voids return none
STYLE_RANGE_M = (3.0, 18.0)
STYLE_MIN_PX = 250
STRIP_M = 0.02
BALUSTER_RANGE_M = (0.06, 0.6)
POST_RANGE_M = (1.5, 5.0)
POST_AGREE = 0.15
PLATEAU_SHARE = 0.5
MIN_PEAK = 0.15
PART_BAND_M, PART_SEP_M, PART_HALF_M = (0.45, 0.75), 0.3, 0.12
STIFFENER_RANGE_M, BRACKET_RANGE_M = (0.5, 3.0), (1.0, 4.0)
MIN_PLATEAU = 8   # returns per 5 cm on a line's plateau: real railings and barriers hold 33-293, a glass front 0-1
MAX_TOP_M = 1.6  # railings and barriers stand 1.0-1.4 m; a taller line with nothing beyond is glass or a wall


def local_ground(points, ground):
    """Height above the local ground for every point: per DEM_M cell the 5th percentile of z among the points within
    NEAR_GROUND_M of the street-wide ground model (that model misses a bridge deck's crown and slope by 0.3 m and more;
    points under a deck or on water lie further below it and are left out), the lowest over the 3x3 neighbourhood (a
    railing stands beside its deck or sidewalk); the model itself where a cell has none."""
    from scipy.ndimage import minimum_filter
    gz = ground.z(points[:, 0], points[:, 1])
    near = np.abs(points[:, 2] - gz) < NEAR_GROUND_M
    k = np.floor(points[:, :2] / DEM_M).astype(int)
    k0 = k.min(0)
    k -= k0
    shape = k.max(0) + 1
    flat = k[:, 0] * shape[1] + k[:, 1]
    dem = np.full(shape[0] * shape[1], np.inf)
    fn, zn = flat[near], points[near, 2]
    order = np.argsort(fn, kind='stable')
    fn, zn = fn[order], zn[order]
    cells, starts = np.unique(fn, return_index=True)
    ends = np.r_[starts[1:], len(fn)]
    for c, a, b in zip(cells, starts, ends):
        dem[c] = np.percentile(zn[a:b], 5)
    dem = minimum_filter(dem.reshape(shape), size=3, mode='nearest')
    local = dem[k[:, 0], k[:, 1]]
    local = np.where(np.isfinite(local), local, gz)
    return points[:, 2] - local


def railing_cells(points, ground):
    """Railing points and every point's height above the local ground. A railing cell has MIN_BAND or more points in
    BAND_Z spread over at least MIN_SPREAD_M of height (rails, beams and posts at several heights; a ring of returns
    off the road surface or a car's remains lies at one height), and few points from HIGH_Z up (a wall goes on up)."""
    h = local_ground(points, ground)
    key = np.floor(points[:, :2] / CELL_M).astype(np.int64)
    k = key[:, 0] * 1_000_003 + key[:, 1]
    uniq, inv = np.unique(k, return_inverse=True)
    inband = (h > BAND_Z[0]) & (h < BAND_Z[1])
    band = np.bincount(inv, weights=inband, minlength=len(uniq))
    high = np.bincount(inv, weights=(h > HIGH_Z) & (h < 30), minlength=len(uniq))
    lo = np.full(len(uniq), np.inf)
    hi = np.full(len(uniq), -np.inf)
    np.minimum.at(lo, inv[inband], h[inband])
    np.maximum.at(hi, inv[inband], h[inband])
    ok_cell = (band >= MIN_BAND) & (high <= HIGH_SHARE * np.maximum(band, 1)) & (hi - lo >= MIN_SPREAD_M)
    sel = ok_cell[inv] & inband
    return sel, h


def components(xy):
    """Indices of points grouped by connectivity within JOIN_M (on a grid of JOIN_M cells)."""
    from scipy.ndimage import label
    g = np.floor(xy / JOIN_M).astype(int)
    g0 = g.min(0)
    g -= g0
    occ = np.zeros(g.max(0) + 1, bool)
    occ[g[:, 0], g[:, 1]] = True
    lab, n = label(occ, structure=np.ones((3, 3)))
    return lab[g[:, 0], g[:, 1]], n


def trace(xy):
    """World polyline of an elongated point set: windows of WINDOW_M along the local direction, re-estimated per window."""
    mu = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - mu, full_matrices=False)
    d = vt[0]
    u = (xy - mu) @ d
    order = np.argsort(u)
    xy, u = xy[order], u[order]
    verts = []
    a = u[0]
    while a < u[-1]:
        m = (u >= a) & (u < a + WINDOW_M)
        if m.sum() >= 5:
            p = xy[m]
            c = p.mean(0)
            _, _, v2 = np.linalg.svd(p - c, full_matrices=False)
            dl = v2[0] if v2[0] @ d > 0 else -v2[0]
            nrm = np.array([-dl[1], dl[0]])
            off = np.median((p - c) @ nrm)
            along = np.median((p - c) @ dl)
            verts.append(c + nrm * off + dl * along)
        a += WINDOW_M / 2
    v = np.array(verts)
    if len(v) >= 3:  # light smoothing of the interior vertices
        v[1:-1] = 0.25 * v[:-2] + 0.5 * v[1:-1] + 0.25 * v[2:]
    # ends at the first and last points along the line
    v = np.vstack([xy[0] + ((v[0] - xy[0]) @ np.array([-d[1], d[0]])) * np.array([-d[1], d[0]]), v,
                   xy[-1] + ((v[-1] - xy[-1]) @ np.array([-d[1], d[0]])) * np.array([-d[1], d[0]])])
    return v


def seg_dist(p, poly):
    """Distance of points p (n, 2) to a polyline, and the arc length of their foot."""
    best = np.full(len(p), np.inf)
    arc = np.zeros(len(p))
    acc = 0.0
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        L = np.linalg.norm(ab)
        if L < 1e-6:
            continue
        t = np.clip(((p - a) @ ab) / L ** 2, 0, 1)
        q = a + t[:, None] * ab
        d = np.linalg.norm(p - q, axis=1)
        better = d < best
        best[better] = d[better]
        arc[better] = acc + t[better] * L
        acc += L
    return best, arc


def height_peaks(hv):
    hist, e = np.histogram(hv, bins=np.arange(0.2, 1.81, 0.05))
    out = []
    for i in range(1, len(hist) - 1):
        if hist[i] >= hist[i - 1] and hist[i] >= hist[i + 1] and hist[i] >= 0.12 * hist.max():
            out.append(round(float((e[i] + e[i + 1]) / 2), 2))
    return out


def peak_chains(st):
    """Railing lines as chains of lateral peaks: per window of WINDOW_M along the street (step half of it), the
    lateral histogram's peaks (smoothed over 0.2 m; weaker peaks within NMS_M of a stronger one dropped) that hold
    PEAK_MIN_PTS or more points within PEAK_NEAR_M, and at least PEAK_NARROW of those within PEAK_WIDE_M (a railing or a
    barrier is under a metre thick; returns scattered over the road are not); a peak joins the chain whose last vertex
    is within LINK_T_M across and LINK_GAP_M along, else starts one."""
    s, t = st[:, 0], st[:, 1]
    chains = []
    bins = np.arange(-40, 40.001, 0.1)
    kern = np.exp(-0.5 * (np.arange(-6, 7) * 0.1 / 0.2) ** 2)
    for s0 in np.arange(np.floor(s.min()), s.max(), WINDOW_M / 2):
        m = (s >= s0) & (s < s0 + WINDOW_M)
        if m.sum() < PEAK_MIN_PTS:
            continue
        hist, _ = np.histogram(t[m], bins=bins)
        sm = np.convolve(hist, kern, 'same')
        tw = t[m]
        cand = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]]
        cand.sort(key=lambda i: -sm[i])
        kept = []
        for i in cand:
            c = (bins[i] + bins[i + 1]) / 2
            if any(abs(c - k) < NMS_M for k in kept):
                continue
            near = np.abs(tw - c) < PEAK_NEAR_M
            wide = np.abs(tw - c) < PEAK_WIDE_M
            if near.sum() < PEAK_MIN_PTS or near.sum() < PEAK_NARROW * wide.sum():
                continue
            kept.append(c)
            tc = float(np.median(tw[near]))
            sc = s0 + WINDOW_M / 2
            for ch in chains:
                if abs(ch[-1][1] - tc) < LINK_T_M and 0 < sc - ch[-1][0] <= LINK_GAP_M:
                    ch.append((sc, tc))
                    break
            else:
                chains.append([(sc, tc)])
    return chains


def merge_chains(chains):
    """Join chain B to chain A where B starts within MERGE_GAP_M after A ends and A's last few vertices, extrapolated,
    meet B's first within MERGE_T_M (a railing broken by a lamp pedestal or a gap in the returns)."""
    chains = [list(c) for c in sorted(chains, key=lambda c: c[0][0])]
    changed = True
    while changed:
        changed = False
        for a in chains:
            for b in chains:
                if a is b or not (0 < b[0][0] - a[-1][0] <= MERGE_GAP_M):
                    continue
                tail = np.array(a[-4:])
                slope = np.polyfit(tail[:, 0], tail[:, 1], 1)[0] if len(tail) >= 2 else 0.0
                t_at = a[-1][1] + slope * (b[0][0] - a[-1][0])
                if abs(t_at - b[0][1]) <= MERGE_T_M:
                    a.extend(b)
                    chains.remove(b)
                    changed = True
                    break
            if changed:
                break
    return chains


def side_heights(P, poly, ego, across_m):
    """Per vertex: the most common height (5 cm bins) of the returns `across_m` (lo, hi) from the line on its road side
    (towards the ego path) within WINDOW_M along it, among those within 0.6 m of the lowest there (a person or a car
    above the surface is sparse), or nan under 10 returns; and the return counts."""
    out, counts = [], []
    for i, v in enumerate(poly):
        a = poly[max(i - 1, 0)]
        b = poly[min(i + 1, len(poly) - 1)]
        dl = (b - a) / max(np.linalg.norm(b - a), 1e-6)
        nrm = np.array([-dl[1], dl[0]])
        e = ego[np.argmin(np.linalg.norm(ego - v, axis=1))]
        if (e - v) @ nrm < 0:
            nrm = -nrm
        rel = P[:, :2] - v
        along, across = rel @ dl, rel @ nrm
        z = P[(np.abs(along) < WINDOW_M / 2) & (across > across_m[0]) & (across < across_m[1]), 2]
        counts.append(len(z))
        if len(z) < 10:
            out.append(np.nan)
            continue
        z = z[z < np.percentile(z, 5) + 0.6]
        hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.051, 0.05))
        k = int(np.argmax(hist))
        out.append(float((edges[k] + edges[k + 1]) / 2))
    return np.array(out), np.array(counts)


def robust_profile(s, z, deg):
    """A polynomial of degree deg in s fitted to z with Tukey's biweight (scale: the residuals' MAD, at least 2 cm):
    (values at s, weights; 0 = rejected)."""
    w = np.ones_like(z)
    for _ in range(30):
        c = np.polyfit(s, z, deg, w=np.sqrt(w))
        r = z - np.polyval(c, s)
        k = 4.685 * max(1.4826 * float(np.median(np.abs(r[w > 0]))) if (w > 0).any() else 0.0, 0.02)
        u = r / k
        w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
    return np.polyval(c, s), w


def surface_under(P, poly, ego, ground, inner_m=0.0):
    """The surface the line stands on, per vertex, as one smooth profile: the road's height ROAD_SIDE_M towards the road
    (beyond the inner neighbour, inner_m in, for an outer railing: the barrier hides the strip between them) fitted
    along the line by robust_profile (a quadratic; a straight line under 20 m), else the ground model; plus one kerb
    offset, the median of the returns BASE_SIDE_M on its road side above that profile (within KERB_M; 0 under three
    vertices with returns). A lamp pedestal, a parked car or a different surface at one end does not bend it.
    (base per vertex, info)."""
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
    road, n_road = side_heights(P, poly, ego, (inner_m + ROAD_SIDE_M[0], inner_m + ROAD_SIDE_M[1]))
    ok = ~np.isnan(road)
    if ok.sum() >= 3:
        deg = 2 if cum[-1] >= 20 and ok.sum() >= 5 else 1
        fit, w = robust_profile(cum[ok], road[ok], deg)
        c = np.polyfit(cum[ok], fit, deg)
        prof, rejected, source = np.polyval(c, cum), int((w == 0).sum()), 'road beside it'
    else:
        prof, rejected, source = ground.z(poly[:, 0], poly[:, 1]), 0, 'ground model'
    near, _ = side_heights(P, poly, ego, BASE_SIDE_M)
    okn = ~np.isnan(near)
    kerb = float(np.clip(np.median(near[okn] - prof[okn]), *KERB_M)) if okn.sum() >= 3 else 0.0
    return prof + kerb, {'source': source, 'road_vertices': int(ok.sum()), 'road_rejected': rejected,
                         'inner_m': round(float(inner_m), 2), 'kerb_m': round(kerb, 3)}


def lines_from_lidar(run):
    run = pathlib.Path(run)
    ground = Ground(run)
    P = np.load(run / 'derived/geometry/static_fused_v001.npz')['points'].astype(float)
    sel, h = railing_cells(P, ground)
    xy, hz = P[sel, :2], h[sel]
    st_all = ground.st(xy)
    w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    ego = np.array([[p['x'], p['y']] if isinstance(p, dict) else p[:2] for p in w['ego_path_local']], float)
    found = []
    for ch in merge_chains(peak_chains(st_all)):
        ch = np.array(ch)
        if len(ch) < 4 or ch[-1, 0] - ch[0, 0] < MIN_LEN_M:
            continue
        # merge duplicate vertices at the same s, smooth lightly
        poly = ground.xy(ch[:, 0], ch[:, 1])
        if len(poly) >= 3:
            poly[1:-1] = 0.25 * poly[:-2] + 0.5 * poly[1:-1] + 0.25 * poly[2:]
        d, arc = seg_dist(xy, poly)
        m = d < 0.35
        if m.sum() < 30:
            continue
        # refit each vertex to the median of its own points (the chain's peaks are histogram-quantised)
        d2 = d[m]
        hv = hz[m]
        found.append({'polyline_xy': poly.round(3).tolist(), 'points': int(m.sum()),
                      'length_m': round(float(np.sum(np.linalg.norm(np.diff(poly, axis=0), axis=1))), 1),
                      'rms_m': round(float(np.sqrt(np.mean(d2 ** 2))), 3),
                      'top_m': round(float(np.percentile(hv, 95)), 2), 'height_peaks_m': height_peaks(hv),
                      's_extent': [round(float(ch[0, 0]), 1), round(float(ch[-1, 0]), 1)],
                      't_median': round(float(np.median(ch[:, 1])), 2)})
    found.sort(key=lambda r: -r['length_m'])
    for i, r in enumerate(found):
        r['id'] = f'rail_{i + 1:02d}'
    # spacing between neighbouring parallel lines
    for a in found:
        pa = np.array(a['polyline_xy'])
        a['neighbours'] = []
        for b in found:
            if b is a:
                continue
            pb = np.array(b['polyline_xy'])
            d, _ = seg_dist(pa, pb)
            near = d < 4.0
            if near.sum() >= 2:
                a['neighbours'].append({'id': b['id'], 'spacing_m': round(float(np.median(d[near])), 2), 'overlap_vertices': int(near.sum())})
    # the surface each line stands on; an outer line measures the road beyond its inner neighbour (the barrier)
    by_id = {r['id']: r for r in found}
    for r in found:
        inner = [n['spacing_m'] for n in r['neighbours'] if np.sign(by_id[n['id']]['t_median']) == np.sign(r['t_median'])
                 and abs(by_id[n['id']]['t_median']) < abs(r['t_median'])]
        base, info = surface_under(P, np.array(r['polyline_xy']), ego, ground, min(inner) if inner else 0.0)
        r['base_z'], r['base'] = np.round(base, 3).tolist(), info
    # beyond: ground returns just outside each line, on the side away from the ego path
    gsel = np.abs(h) < 0.3
    gk = set(map(tuple, np.floor(P[gsel, :2] / 0.5).astype(int)))
    ak = set(map(tuple, np.floor(P[:, :2] / 0.5).astype(int)))  # any return, any height
    for r in found:
        pl = np.array(r['polyline_xy'])
        hits = tot = anyh = anyt = 0
        for a_, b_ in zip(pl[:-1], pl[1:]):
            mid = (a_ + b_) / 2
            dl = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-6)
            nrm = np.array([-dl[1], dl[0]])
            e = ego[np.argmin(np.linalg.norm(ego - mid, axis=1))]
            if (e - mid) @ nrm > 0:
                nrm = -nrm
            for off in (1.0, 2.0, 3.0):
                q = tuple(np.floor((mid + nrm * off) / 0.5).astype(int))
                tot += 1
                hits += q in gk
            for off in (1.5, 3.0, 4.5, 6.0):
                q = tuple(np.floor((mid + nrm * off) / 0.5).astype(int))
                anyt += 1
                anyh += q in ak
        r['beyond_ground_share'] = round(hits / max(tot, 1), 2)
        r['beyond_any_share'] = round(anyh / max(anyt, 1), 2)
    # kinds: a line with (almost) no ground beyond it edges a drop (a bridge over water); a line 1.5-4 m inside such a
    # line, parallel to it, is the bridge's road-side barrier; anything else is a railing or fence along the street
    for r in found:
        r['kind'] = 'bridge_railing' if r['beyond_ground_share'] <= BRIDGE_BEYOND and r['beyond_any_share'] <= BRIDGE_BEYOND_ANY \
            else 'railing_or_fence'
    def overlap(a, b):  # share of a's extent along the street that b covers
        lo, hi = max(a['s_extent'][0], b['s_extent'][0]), min(a['s_extent'][1], b['s_extent'][1])
        return max(0.0, hi - lo) / max(a['s_extent'][1] - a['s_extent'][0], 1e-6)
    for r in [x for x in found if x['kind'] == 'bridge_railing']:  # only from a railing that edges the drop
        for nb in r['neighbours']:
            o = next(x for x in found if x['id'] == nb['id'])
            if 1.5 <= nb['spacing_m'] <= 4.0 and o['kind'] == 'railing_or_fence' and overlap(o, r) >= BARRIER_OVERLAP:
                o['kind'] = 'bridge_barrier'
    # a bridge railing outside a barrier: the outer one of a pair (both lack ground beyond when the deck is narrow)
    for r in found:
        if r['kind'] != 'bridge_railing':
            continue
        for nb in r['neighbours']:
            o = next(x for x in found if x['id'] == nb['id'])
            if o['kind'] == 'bridge_railing' and 1.5 <= nb['spacing_m'] <= 4.0:
                ego_d = lambda q: float(np.min(np.linalg.norm(ego[:, None] - np.array(q['polyline_xy'])[None], axis=2)))  # noqa: E731
                inner = r if ego_d(r) < ego_d(o) else o
                inner['kind'] = 'bridge_barrier'
    # nothing of the bridge lies outside its railing: a line up to 1.5 m beyond a bridge railing that covers most of it
    # is something else (a shopfront's glass, a fence on the quay)
    for r in [x for x in found if x['kind'] == 'bridge_railing']:
        for nb in r['neighbours']:
            o = by_id[nb['id']]
            if (o['kind'] == 'bridge_railing' and nb['spacing_m'] < 1.5 and np.sign(o['t_median']) == np.sign(r['t_median'])
                    and abs(o['t_median']) > abs(r['t_median']) and overlap(o, r) >= 0.5):
                o.update(kind='railing_or_fence', note=f'outside the bridge railing {r["id"]}: not the bridge\'s')
    for r in found:
        r['build'] = r['kind'] in ('bridge_railing', 'bridge_barrier')
    return found, ground


# ---------- style from the photos ----------

def _frames(run):
    from toolkit.look import Frames
    return Frames(pathlib.Path(run))


def strip(img, f, poly, base, top, step=STRIP_M):
    """Straightened strip (rows: height 0..top+0.2 from the bottom, columns: arc length) sampled through the camera;
    NaN where the point is outside the photo or behind the camera. Also the mean depth."""
    import cv2
    seg = np.diff(poly, axis=0)
    L = np.linalg.norm(seg, axis=1)
    arcs = np.concatenate([[0], np.cumsum(L)])
    s = np.arange(0, arcs[-1], step)
    i = np.clip(np.searchsorted(arcs, s, side='right') - 1, 0, len(seg) - 1)
    t = (s - arcs[i]) / np.maximum(L[i], 1e-9)
    xy = poly[i] + seg[i] * t[:, None]
    z0 = base[i] + (base[np.minimum(i + 1, len(base) - 1)] - base[i]) * t
    hs = np.arange(0, top + 0.2, step)
    X = np.repeat(xy[None], len(hs), 0)
    Z = z0[None] + hs[:, None]
    W = np.dstack([X, Z])
    c = W.reshape(-1, 3) @ f['R'].T + f['T']
    q = c @ f['Kmat'].T
    uv = q[:, :2] / np.maximum(q[:, 2:3], 1e-6)
    ok = (c[:, 2] > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < f['width'] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < f['height'] - 1)
    mapx = uv[:, 0].reshape(len(hs), len(s)).astype(np.float32)
    mapy = uv[:, 1].reshape(len(hs), len(s)).astype(np.float32)
    out = cv2.remap(img.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR)
    out[~ok.reshape(len(hs), len(s))] = np.nan
    return out[::-1], float(np.median(c[ok, 2])) if ok.any() else None, ok.reshape(len(hs), len(s))[::-1]


def views_for(frames, poly, base, top):
    """(frame, visible px, mean range) of views that see the line side-on from STYLE_RANGE_M."""
    out = []
    for (cam, idx), f in frames.frames.items():
        c = -f['R'].T @ f['T']
        pts = np.c_[poly, base + top / 2]
        cc = pts @ f['R'].T + f['T']
        uv = cc @ f['Kmat'].T
        uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
        rng = np.linalg.norm(pts[:, :2] - c[:2], axis=1)
        ok = (cc[:, 2] > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < f['width']) & (uv[:, 1] >= 0) & (uv[:, 1] < f['height']) \
            & (rng > STYLE_RANGE_M[0]) & (rng < STYLE_RANGE_M[1])
        if ok.sum() < 2:
            continue
        span = np.ptp(uv[ok, 0])
        if span >= STYLE_MIN_PX:
            out.append((f, float(span), float(np.median(rng[ok]))))
    return out


def _autocorr(sig, valid):
    sig = np.where(valid, sig, 0.0)
    sig = sig - sig[valid].mean() if valid.any() else sig
    sig = np.where(valid, sig, 0.0)
    n = len(sig)
    F = np.fft.rfft(sig, 2 * n)
    ac = np.fft.irfft(F * np.conj(F))[:n]
    Vf = np.fft.rfft(valid.astype(float), 2 * n)
    cnt = np.fft.irfft(Vf * np.conj(Vf))[:n]
    ac = np.where(cnt > 20, ac / np.maximum(cnt, 1), 0)
    return ac / ac[0] if ac[0] > 0 else ac


def _first_peak(ac, rng):
    lo, hi = int(rng[0] / STRIP_M), min(int(rng[1] / STRIP_M), len(ac) - 2)
    best = None
    for i in range(max(lo, 1), hi):
        if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0:
            if best is None or ac[i] > ac[best] * 1.25:  # the first clear peak, else a much stronger later one
                best = i if best is None or ac[i] > ac[best] * 1.25 else best
    if best is None:
        return None, 0.0
    # refine: parabolic
    a, b, c = ac[best - 1], ac[best], ac[best + 1]
    off = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
    return (best + off) * STRIP_M, float(b)


def _lidar_post_spacing(run, poly, base, top, points):
    """Post spacing from the LiDAR: the density of returns along the line (posts return more than rails), detrended,
    its autocorrelation's best peak in POST_RANGE_M."""
    from scipy.ndimage import median_filter
    d, arc = seg_dist(points[:, :2], poly)
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
    hh = points[:, 2] - np.interp(arc, cum, base)
    m = (d < 0.3) & (hh > 0.3) & (hh < top)
    if m.sum() < 50:
        return None, 0.0
    hist, _ = np.histogram(arc[m], bins=np.arange(0, cum[-1] + 0.05, 0.05))
    hist = hist - median_filter(hist.astype(float), size=41)
    ac = _autocorr(hist, np.ones(len(hist), bool))
    lo, hi = int(POST_RANGE_M[0] / 0.05), min(int(POST_RANGE_M[1] / 0.05), len(ac) - 1)
    if hi <= lo:
        return None, 0.0
    k = lo + int(np.argmax(ac[lo:hi]))
    return k * 0.05, float(ac[k])


def style(run, line, frames, ground, max_views=8, points=None, gain=None):
    """The line's style: rail heights from the LiDAR (quantiles of the returns within 0.15 m of the line, above its
    base), the baluster spacing from the photos (railings only: a barrier's strip shows the railing behind it), the
    post spacing where the photos (structures thicker than a baluster, their autocorrelation) and the LiDAR (density
    along the line) agree within POST_AGREE."""
    import cv2
    from scipy.ndimage import median_filter
    poly = np.array(line['polyline_xy'])
    base = np.array(line['base_z'])
    top = line['top_m']
    vs = sorted(views_for(frames, poly, base, top), key=lambda v: (v[2]))[:max_views]
    lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)  # noqa: E731
    acs, posts, used, strips, hprofs, stiff, brack = [], [], [], [], [], [], []
    cols = {'part': [], 'base': []}
    hts = line.get('heights') or {}
    for f, span, rng in vs:
        bgr = cv2.imread(str(pathlib.Path(run) / 'data' / f['filename']), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        S, depth, ok = strip(img, f, poly, base, top)
        valid_cols = ok.mean(0) > 0.8
        if valid_cols.sum() * STRIP_M < 3.0:
            continue
        S2 = np.where(np.isnan(S), 0, S)
        gx = np.abs(np.diff(S2, axis=1, append=S2[:, -1:]))
        hgt = (S.shape[0] - 1 - np.arange(S.shape[0])) * STRIP_M
        band = (hgt > 0.3) & (hgt < top - 0.1)
        acs.append(_autocorr(gx[band].mean(0), valid_cols))
        parts = line.get('parts')
        if parts:
            gb = (hgt > parts['girder']['bottom_m'] + 0.05) & (hgt < parts['girder']['top_m'] - 0.05)
            if gb.any():
                stiff.append(_autocorr(gx[gb].mean(0), valid_cols))
            if parts.get('rail'):
                bb = (hgt > parts['wall']['top_m'] + 0.03) & (hgt < parts['rail']['height_m'] - 0.03)
                if bb.any():
                    brack.append(_autocorr(gx[bb].mean(0), valid_cols))
        gy = np.abs(np.diff(S2, axis=0, append=S2[-1:]))
        hprofs.append((hgt, gy[:, valid_cols].mean(1)))
        col = np.nanmean(np.where(ok, S, np.nan)[band], 0)
        col = np.where(valid_cols, col, np.nanmean(col[valid_cols]))
        thick = median_filter(col, size=5)  # balusters (1-2 px at STRIP_M) gone, posts kept
        posts.append(_autocorr(thick - median_filter(thick, size=101), valid_cols))
        C, _, okc = strip(bgr[..., ::-1], f, poly, base, top)  # RGB strip, same rows and columns
        if line['kind'] == 'bridge_barrier' and hts.get('beam_m'):
            part_rows = (hgt > hts['beam_m'][0] + 0.05) & (hgt < hts['beam_m'][1] - 0.05)
            base_rows = (hgt > 0.08) & (hgt < hts['beam_m'][0] - 0.05)
        else:  # a railing's colour is its balusters': the columns of the band that stand out from their neighbours
            t_ = hts.get('top_m', top)
            band_rows = (hgt > max(0.3, t_ - 0.6)) & (hgt < t_ - 0.08)
            colv = np.nanmean(np.where(ok, S, np.nan)[band_rows], 0)
            dev = colv - median_filter(np.nan_to_num(colv), size=9)
            sgn = np.sign(np.nanmedian(dev[valid_cols & (np.abs(dev) > np.nanpercentile(np.abs(dev[valid_cols]), 85))]) or 1)
            pick = valid_cols & (sgn * dev > np.nanpercentile(sgn * dev[valid_cols], 85))
            part_rows, base_rows = band_rows, np.zeros_like(hgt, bool)
        for key, rows in (('part', part_rows), ('base', base_rows)):
            if rows.any():
                cols_sel = pick if (key == 'part' and line['kind'] != 'bridge_barrier') else valid_cols
                px = C[rows][:, cols_sel].reshape(-1, 3)
                px = px[np.isfinite(px).all(1)]
                if len(px) > 50:
                    g = gain(f['camera'], f['index']) if gain else 1.0
                    cols[key].append(lin(np.median(px, 0) / 255.0) / g)
        used.append({'view': f'{f["camera"]}/{f["index"]:03d}', 'range_m': round(rng, 1), 'span_px': round(span),
                     'valid_m': round(float(valid_cols.sum() * STRIP_M), 1)})
        strips.append((f, S))
    out = {'views': used}
    names = (('part', 'color_rgb_measured'), ('base', 'base_color_rgb_measured')) if gain else \
        (('part', 'color_rgb_draft'), ('base', 'base_color_rgb_draft'))
    for key, name in names:  # a report only: the build keeps its default colours (see the module's doc)
        if cols[key]:
            c = np.array(cols[key])
            lum = np.log(np.maximum(c.mean(1), 1e-4))
            out[name] = [round(float(min(x, 1.0)), 3) for x in np.median(c, 0)]
            out[name + '_per_view'] = c.round(3).tolist()
            out[name + '_spread_log'] = round(float(np.median(np.abs(lum - np.median(lum)))), 3)
    if line['kind'] != 'bridge_barrier' and acs:
        n = min(len(a) for a in acs)
        bal, bal_s = _first_peak(np.mean([a[:n] for a in acs], 0), BALUSTER_RANGE_M)
        out['baluster_spacing_m'] = round(bal, 3) if bal and bal_s >= MIN_PEAK else None
        out['baluster_peak'] = round(bal_s, 2)
    else:
        out['baluster_spacing_m'] = None
        out['baluster_note'] = 'a barrier: none measured (its strip shows the railing behind it)' if line['kind'] == 'bridge_barrier' else 'no view'
    for name, acl, rng in (('stiffener_spacing_m', stiff, STIFFENER_RANGE_M), ('bracket_spacing_m', brack, BRACKET_RANGE_M)):
        if acl:
            n = min(len(a) for a in acl)
            sp, strength = _first_peak(np.mean([a[:n] for a in acl], 0), rng)
            out[name] = round(sp, 2) if sp and strength >= MIN_PEAK else None
            out[name.replace('_m', '_peak')] = round(strength, 2)
    photo_post = None
    if posts:
        n = min(len(a) for a in posts)
        ac = np.mean([a[:n] for a in posts], 0)
        lo, hi = int(POST_RANGE_M[0] / STRIP_M), min(int(POST_RANGE_M[1] / STRIP_M), len(ac) - 1)
        if hi > lo:
            k = lo + int(np.argmax(ac[lo:hi]))
            photo_post = (k * STRIP_M, float(ac[k]))
    lidar_post = _lidar_post_spacing(run, poly, base, top, points) if points is not None else (None, 0.0)
    if hprofs:  # the top rail: the strongest horizontal edge between 0.8 m and the LiDAR's top + 0.1 m, over the views
        grid = np.arange(0.0, top + 0.21, STRIP_M)
        prof = np.mean([np.interp(grid, h[::-1], p[::-1]) for h, p in hprofs], 0)
        win = (grid >= 0.8) & (grid <= top + 0.1)
        if win.any():
            k = np.flatnonzero(win)[int(np.argmax(prof[win]))]
            out['top_rail_photo_m'] = round(float(grid[k]), 2)
    out['post_candidates_m'] = {'photos': [round(photo_post[0], 2), round(photo_post[1], 2)] if photo_post else None,
                                'lidar': [round(lidar_post[0], 2), round(lidar_post[1], 2)] if lidar_post[0] else None}
    if photo_post and lidar_post[0] and abs(photo_post[0] - lidar_post[0]) <= POST_AGREE * lidar_post[0] \
            and min(photo_post[1], lidar_post[1]) >= 0.05:
        out['post_spacing_m'] = round((photo_post[0] + lidar_post[0]) / 2, 2)
    else:
        out['post_spacing_m'] = None
    return out, strips


def barrier_parts(line, points, ego):
    """A barrier's parts from its LiDAR returns within 1 m: across the line, the returns PART_BAND_M high show two peaks
    PART_SEP_M or more apart where a wall and a girder behind it make the barrier. The road-side
    peak is the wall: its top where its returns first fall under 0.75 of their plateau (0.05-0.35 m), and a rail on it at the
    densest 5 cm above that top (within 0.5 m); the other is the girder: the heights where its returns hold 0.5 of their
    plateau (0.45-0.8 m). Offsets are across the line, left of its direction positive. None without two peaks."""
    poly = np.array(line['polyline_xy'])
    base = np.array(line['base_z'])
    d, arc = seg_dist(points[:, :2], poly)
    keep = d < 1.0
    P, arc = points[keep], arc[keep]
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
    k = np.clip(np.searchsorted(cum, arc) - 1, 0, len(poly) - 2)
    dl = poly[k + 1] - poly[k]
    dl /= np.maximum(np.linalg.norm(dl, axis=1), 1e-9)[:, None]
    lat = np.sum((P[:, :2] - poly[k]) * np.c_[-dl[:, 1], dl[:, 0]], 1)
    hz = P[:, 2] - np.interp(arc, cum, base)
    inner = (arc > 1.0) & (arc < cum[-1] - 1.0)
    edges = np.arange(-1.0, 1.0001, 0.05)
    hist, _ = np.histogram(lat[inner & (hz >= PART_BAND_M[0]) & (hz < PART_BAND_M[1])], bins=edges)
    hist = np.convolve(hist, np.ones(3) / 3, mode='same')
    c = (edges[:-1] + edges[1:]) / 2
    peaks = [i for i in range(1, len(hist) - 1) if hist[i] >= hist[i - 1] and hist[i] >= hist[i + 1] and hist[i] >= 0.25 * hist.max()]
    peaks = sorted(peaks, key=lambda i: -hist[i])
    pair = next(((a, b) for a in peaks for b in peaks if c[b] - c[a] >= PART_SEP_M), None)
    if not pair or hist.max() < 20:
        return None
    mid = poly[len(poly) // 2]
    tang = poly[min(len(poly) // 2 + 1, len(poly) - 1)] - poly[max(len(poly) // 2 - 1, 0)]
    left = np.array([-tang[1], tang[0]])
    road_left = float((ego[np.argmin(np.linalg.norm(ego - mid, axis=1))] - mid) @ left) > 0
    wall_off, girder_off = (c[pair[1]], c[pair[0]]) if road_left else (c[pair[0]], c[pair[1]])
    hb = np.arange(0.0, 1.8001, 0.05)
    hc = (hb[:-1] + hb[1:]) / 2
    wh, _ = np.histogram(hz[inner & (np.abs(lat - wall_off) < PART_HALF_M)], bins=hb)
    gh, _ = np.histogram(hz[inner & (np.abs(lat - girder_off) < PART_HALF_M + 0.03)], bins=hb)
    wp = np.median(wh[(hc > 0.05) & (hc < 0.35)])
    i = int(np.searchsorted(hc, 0.25))
    while i + 1 < len(wh) and wh[i] >= 0.75 * wp:
        i += 1
    wall_top = float(hb[i])
    above = (hc > wall_top) & (hc < wall_top + 0.5)
    j = np.flatnonzero(above)[int(np.argmax(wh[above]))] if above.any() else None
    rail = round(float(hc[j]), 2) if j is not None and wh[j] >= 0.4 * wp else None
    gp = np.median(gh[(hc > 0.45) & (hc < 0.8)])
    g = np.flatnonzero(gh >= 0.5 * gp)
    g0 = int(np.searchsorted(hc, 0.6))
    lo = hi = g0
    while lo - 1 >= 0 and gh[lo - 1] >= 0.5 * gp:
        lo -= 1
    while hi + 1 < len(gh) and gh[hi + 1] >= 0.5 * gp:
        hi += 1
    if not len(g) or wp < MIN_PLATEAU or gp < MIN_PLATEAU:
        return None
    return {'road_left': road_left, 'separation_m': round(abs(girder_off - wall_off), 2),
            'wall': {'offset_m': round(float(wall_off), 2), 'top_m': round(wall_top, 2)},
            'rail': {'offset_m': round(float(wall_off), 2), 'height_m': rail} if rail else None,
            'girder': {'offset_m': round(float(girder_off), 2), 'bottom_m': round(float(hb[lo]), 2), 'top_m': round(float(hb[hi + 1]), 2)}}


def rail_heights(line, points):
    """Heights above the line's base from its LiDAR returns within 0.15 m, on 5 cm bins: the plateau is the median bin
    between 0.5 and 1.1 m; from 1.0 m up (and from 0.6 m down) the structure goes on while bins hold at least
    PLATEAU_SHARE of it: its top and bottom (a pedestal, a lamp or a person above the rail is too sparse to extend it).
    For a barrier, the beam band: the 20th to 80th percentile of the returns between 0.3 m and the top."""
    poly = np.array(line['polyline_xy'])
    base = np.array(line['base_z'])
    d, arc = seg_dist(points[:, :2], poly)
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
    hh = points[:, 2] - np.interp(arc, cum, base)
    m = (d < 0.15) & (hh > 0.1) & (hh < 2.0)
    if m.sum() < 20:
        return {}
    e = np.arange(0.1, 2.001, 0.05)
    hist, _ = np.histogram(hh[m], bins=e)
    c = (e[:-1] + e[1:]) / 2
    plateau = np.median(hist[(c > 0.5) & (c < 1.1)])
    thr = PLATEAU_SHARE * plateau
    k = int(np.searchsorted(c, 1.0))
    while k + 1 < len(hist) and hist[k + 1] >= thr:
        k += 1
    j = int(np.searchsorted(c, 0.6))
    while j - 1 >= 0 and hist[j - 1] >= thr:
        j -= 1
    out = {'bottom_m': round(float(e[j]), 2), 'top_m': round(float(e[k + 1]), 2), 'plateau_returns_per_5cm': int(plateau)}
    if line['kind'] == 'bridge_barrier':
        inb = hh[m][(hh[m] > 0.3) & (hh[m] < e[k + 1])]
        out['beam_m'] = [round(float(np.percentile(inb, 20)), 2), round(float(np.percentile(inb, 80)), 2)]
    return out


def measure(run, do_style=True, gains=None):
    """(report, strips per line id, ground) for the project, nothing written."""
    run = pathlib.Path(run)
    lines, ground = lines_from_lidar(run)
    points = np.load(run / 'derived/geometry/static_fused_v001.npz')['points'].astype(float)
    w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
    ego = np.array([[p['x'], p['y']] if isinstance(p, dict) else p[:2] for p in w['ego_path_local']], float)
    frames = _frames(run) if do_style else None
    extra = {}
    for ln in lines:
        ln['heights'] = rail_heights(ln, points)
        ln['build_heights'] = dict(ln['heights'])  # what the build uses (the LiDAR's; the photo's top rail is a cross-check)
        if ln['kind'] != 'railing_or_fence' and ln['build_heights'].get('top_m', 0) > MAX_TOP_M:
            ln.update(kind='railing_or_fence', build=False, note=f'top above {MAX_TOP_M} m: not a railing (glass or a wall)')
        if ln['kind'] == 'bridge_barrier':
            ln['parts'] = barrier_parts(ln, points, ego)
        if ln['kind'] != 'railing_or_fence' and ln['heights'].get('plateau_returns_per_5cm', 0) < MIN_PLATEAU:
            ln.update(kind='railing_or_fence', build=False, note=f'under {MIN_PLATEAU} returns per 5 cm: too sparse to measure '
                                                                 f'(glass, or seen through something)')
        if do_style:
            from toolkit import camera_gains
            st, strips = style(run, ln, frames, ground, points=points, gain=camera_gains.load(run, gains) if gains else None)
            ln['style'] = st
            extra[ln['id']] = strips
    # barriers of one bridge share a design: spacings one measured are lent to the others (marked)
    for key in ('stiffener_spacing_m', 'bracket_spacing_m'):
        have = [ln for ln in lines if ln.get('parts') and (ln.get('style') or {}).get(key)]
        for ln in lines:
            if ln.get('parts') and ln.get('style') is not None and not ln['style'].get(key) and have:
                ln['style'][key] = have[0]['style'][key]
                ln['style'][key.replace('_m', '_from')] = have[0]['id']
    report = {'producer': PRODUCER, 'method': __doc__.split('\n\n')[1].replace('\n', ' '),
              'params': {'cell_m': CELL_M, 'band_z': BAND_Z, 'high_z': HIGH_Z, 'join_m': JOIN_M, 'min_len_m': MIN_LEN_M,
                         'max_width_m': MAX_WIDTH_M, 'window_m': WINDOW_M}, 'lines': lines}
    return report, extra, ground


def _sheet(run, lines, path):
    """Each built line's bottom (its surface) and top drawn on the photo that sees it longest (style views first)."""
    from PIL import Image, ImageDraw
    from toolkit.look import _source
    frames = _frames(run)
    tiles = []
    for ln in [x for x in lines if x.get('build')]:
        poly, base = np.array(ln['polyline_xy']), np.array(ln['base_z'])
        top = (ln.get('build_heights') or {}).get('top_m', ln['top_m'])
        vs = sorted(views_for(frames, poly, base, top), key=lambda v: -v[1])
        if not vs:
            continue
        f = vs[0][0]
        img = _source(run, f).convert('RGB')
        d = ImageDraw.Draw(img)
        for z, colour in ((base, (0, 220, 255)), (base + top, (255, 230, 0))):
            c = np.c_[poly, z] @ f['R'].T + f['T']
            q = c @ f['Kmat'].T
            uv = q[:, :2] / np.maximum(q[:, 2:3], 1e-6)
            pts = [tuple(p) for p, ok in zip(uv, c[:, 2] > 0.5) if ok]
            if len(pts) >= 2:
                d.line(pts, fill=colour, width=4)
        st = ln.get('style') or {}
        d.text((10, 10), f'{ln["id"]} {ln["kind"]} {f["camera"]}/{f["index"]:03d}: top {top} m, balusters '
               f'{st.get("baluster_spacing_m")} m, posts {st.get("post_spacing_m")} m', fill=(255, 255, 255))
        tiles.append(img.resize((800, round(800 * img.size[1] / img.size[0]))))
    if not tiles:
        return None
    cols = 2
    sheet = Image.new('RGB', (cols * 800, ((len(tiles) + cols - 1) // cols) * tiles[0].size[1]), 'black')
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * 800, (i // cols) * tile.size[1]))
    sheet.save(path, quality=85)
    return path


def bridge(run_dir, out_rel, do_style=True, gains=None):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'bridge_start', out=out_rel, style=do_style)
    try:
        if not feature_enabled(FEATURE, run):
            raise BridgeError(f'`astra bridge` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        out = run / out_rel
        if not re.search(r'_v\d+\.json$', out.name):
            raise BridgeError('--out must be a versioned .json, e.g. derived/static/bridge_v001.json')
        sheet_path = out.with_suffix('.jpg')
        if out.exists() or sheet_path.exists():
            raise BridgeError(f'{out_rel} exists; never overwritten: choose a new version')
        with warnings.catch_warnings():  # empty strips (a view that sees a line's band only partly) are expected
            warnings.simplefilter('ignore', RuntimeWarning)
            report, _, _ = measure(run, do_style, gains)
        out.parent.mkdir(parents=True, exist_ok=True)
        report['sheet'] = sheet_path.name if _sheet(run, report['lines'], sheet_path) else None
        _review_parts(run, report, out)
        write_new_json(out, report)
        kinds = {k: sum(x['kind'] == k for x in report['lines']) for k in ('bridge_railing', 'bridge_barrier', 'railing_or_fence')}
        log('specs', 'bridge_complete', out=out_rel, lines=len(report['lines']), **kinds)
        return report
    except Exception as e:
        log('specs', 'bridge_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def _review_parts(run, report, out):
    """With the feature stage_review: the report's flags and its compact review sheet (toolkit/review.py)."""
    from toolkit import review
    if feature_enabled(review.FEATURE, run):
        report['flags'] = review.flags_bridge(report)
        p = out.with_name(out.stem + '_review.jpg')
        report['review_sheet'] = p.name if review.review_sheet('bridge', run, report, p) else None


def correct(run_dir, src_rel, out_rel, no_build=(), remeasure=()):
    """A reviewer's correction: a new bridge file from `src_rel` with the lines `no_build` not built (marked) and the
    lines `remeasure` measured again from the LiDAR: their base (surface_under), heights and a barrier's parts."""
    run = pathlib.Path(run_dir).resolve()
    out = run / out_rel
    if out.exists():
        raise BridgeError(f'{out_rel} exists; never overwritten: choose a new version')
    rep = json.loads((run / src_rel).read_text())
    unknown = sorted((set(no_build) | set(remeasure)) - {ln['id'] for ln in rep['lines']})
    if unknown:
        raise BridgeError(f'no such lines in {src_rel}: {unknown}')
    if remeasure:
        P = np.load(run / 'derived/geometry/static_fused_v001.npz')['points'].astype(float)
        w = json.loads((run / 'derived/geometry/world_v001.json').read_text())
        ego = np.array([[q['x'], q['y']] if isinstance(q, dict) else q[:2] for q in w['ego_path_local']], float)
        ground = Ground(run)
        by_id = {ln['id']: ln for ln in rep['lines']}
    for ln in rep['lines']:
        if ln['id'] in no_build:
            ln.update(build=False, note='not built: the review')
        if ln['id'] in remeasure:
            inner = [n['spacing_m'] for n in ln['neighbours'] if np.sign(by_id[n['id']]['t_median']) == np.sign(ln['t_median'])
                     and abs(by_id[n['id']]['t_median']) < abs(ln['t_median'])]
            base, info = surface_under(P, np.array(ln['polyline_xy']), ego, ground, min(inner) if inner else 0.0)
            ln['base_z'], ln['base'] = np.round(base, 3).tolist(), info
            ln['heights'] = rail_heights(ln, P)
            ln['build_heights'] = dict(ln['heights'])
            if ln['kind'] == 'bridge_barrier':
                ln['parts'] = barrier_parts(ln, P, ego)
            ln['remeasured'] = 'the review'
    rep['corrected_from'] = src_rel
    rep['corrections'] = {'no_build': sorted(no_build), 'remeasure': sorted(remeasure)}
    _review_parts(run, rep, out)
    write_new_json(out, rep)
    RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)('specs', 'bridge_corrected', src=src_rel, out=out_rel, no_build=sorted(no_build),
                                                     remeasure=sorted(remeasure))
    return rep


def lines(report, out_rel):
    out = [f'flags: {len(report.get("flags", []))} -> review sheet {report.get("review_sheet")}; review: astra review --file '
           f'{out_rel} ...'] if 'flags' in report else []
    out += [f'{len(report["lines"])} lines along the street -> {out_rel} (+ .jpg sheet: each built line\'s foot cyan, top '
           f'yellow); name it in the recipe as "bridge" and set the street spec\'s bridge.parapets to false']
    for ln in report['lines']:
        st, h = ln.get('style') or {}, ln.get('build_heights') or {}
        out.append(f'  {ln["id"]} {ln["kind"]}{" (built)" if ln["build"] else ""}: {ln["length_m"]} m, spread {ln["rms_m"]} m, '
                   f'top {h.get("top_m")} m' + (f', beam {h["beam_m"]} m' if h.get('beam_m') else '')
                   + f', balusters {st.get("baluster_spacing_m")} m, posts {st.get("post_spacing_m")} m, neighbours '
                   f'{[(n["id"], n["spacing_m"]) for n in ln["neighbours"]]}')
    return out


def main():
    ap = argparse.ArgumentParser(description='Railings and barriers along the street, measured: LiDAR lines, photo style')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/static/bridge_v001.json')
    ap.add_argument('--no-style', action='store_true', help='LiDAR only: no baluster or post spacing from the photos')
    ap.add_argument('--gains', help='astra camera-gains\' file: the parts\' colours measured (a report; the build keeps its own)')
    ap.add_argument('--from', dest='src', help='(stage_review) correct this file instead of measuring: --no-build')
    ap.add_argument('--no-build', nargs='+', default=[], help='with --from: lines not to build')
    ap.add_argument('--remeasure', nargs='+', default=[], help='with --from: lines to measure again (base, heights, parts)')
    a = ap.parse_args()
    require_project(a.run)
    try:
        if a.src:
            print('\n'.join(lines(correct(a.run, a.src, a.out, a.no_build, a.remeasure), a.out)))
            return
        print('\n'.join(lines(bridge(a.run, a.out, not a.no_style, a.gains), a.out)))
    except BridgeError as e:
        sys.exit(f'astra bridge: {e}')


if __name__ == '__main__':
    main()
