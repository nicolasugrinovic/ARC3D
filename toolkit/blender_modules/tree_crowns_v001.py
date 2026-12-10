"""Tree crowns as measured, with clustered foliage (feature measured_crowns; every tree).

grow() adds one tree's bark and leaves to apply_static_v003's builder: the crown around its own centre (`crown_xy`,
astra trees; else above the trunk), inside its profile (`crown_profile` [[height above the ground, radius], ...]; else
the ellipsoid that `radius`, `height` and the foliage's crown fractions describe), the trunk leaning from its base to
the crown. Branches end at points spread through the crown (their tips at 55-92 % of the profile's radius at their
height); the leaves (`leaf_count`, the spec's leaf size) sit in clusters around the tips, so the
outline has lumps and gaps and the branches show between them, instead of an evenly filled ball. Conical and columnar
crowns (crown_shape, or foliage mode conifer) get whorls of short branches up a trunk that runs to the top, their
clusters narrowing with the profile. Leaves are kept inside the profile (5 % slack); lighter shades towards the top and
outside, darker below and inside. Deterministic per tree (the builder's random generator, seeded by the id).
"""
import math

CLUSTER_FRACTION, CLUSTER_MIN_M, CLUSTER_MAX_M = 0.38, 0.45, 1.8
TIP_RADIUS = (0.55, 0.92)
SLACK = 1.05


def profile(obj):
    """(heights, radii) of the crown above the ground at the trunk: crown_profile, else the spec's ellipsoid."""
    prof = obj.get('crown_profile')
    if prof and len(prof) >= 2:
        zs = [float(p[0]) for p in prof]
        rs = [max(float(p[1]), 0.05) for p in prof]
        return zs, rs
    h, r, f = float(obj['height']), float(obj['radius']), obj.get('foliage', {})
    bottom = h * float(f.get('crown_bottom_fraction', 0.3))
    centre = min(max(h * float(f.get('crown_center_fraction', 0.65)), bottom + 0.1), h - 0.1)
    zs, rs = [], []
    for k in range(13):
        z = bottom + (h - bottom) * k / 12
        half = (centre - bottom) if z < centre else (h - centre)
        u = (z - centre) / max(half, 1e-6)
        zs.append(z)
        rs.append(max(r * math.sqrt(max(1 - u * u, 0.0)), 0.12 * r if 0 < k < 12 else 0.05))
    return zs, rs


def _interp(z, zs, rs):
    if z <= zs[0]:
        return rs[0]
    for a in range(len(zs) - 1):
        if z <= zs[a + 1]:
            t = (z - zs[a]) / max(zs[a + 1] - zs[a], 1e-9)
            return rs[a] + t * (rs[a + 1] - rs[a])
    return rs[-1]


def grow(b, obj, base, up, rng, Vector):
    """Add one tree to builder `b` (bark 'bark'; leaves 'leaf', 'leaflight', 'leafdark'). `base`: the trunk's foot."""
    cfg = obj.get('foliage', {})
    zs, rs = profile(obj)
    bottom, top = zs[0], zs[-1]
    rmax = max(rs)
    conifer = obj.get('crown_shape') in ('conical', 'columnar') or cfg.get('mode') == 'conifer'
    cxy = obj.get('crown_xy')
    centre = Vector((float(cxy[0]), float(cxy[1]), base.z)) if cxy else Vector((base.x, base.y, base.z))
    off = Vector((centre.x - base.x, centre.y - base.y, 0))
    if off.length > 0.8 * rmax:  # a crown far off its trunk: the trunk leans only part of the way
        centre = Vector((base.x, base.y, base.z)) + off * (0.8 * rmax / off.length)
    height = top
    r0 = min(max(0.06 + 0.012 * height, 0.1), 0.28)
    trunk_top_z = (0.95 * top) if conifer else (bottom + 0.35 * (top - bottom))
    trunk_top = centre + up * trunk_top_z
    b.tube(base, trunk_top, r0, 'bark', r0 * (0.25 if conifer else 0.5), n=12)
    n = int(cfg.get('branch_count', 24))
    clusters = []
    for j in range(n):
        if conifer:  # whorls up the trunk, more and longer below
            f = (j + rng.random()) / n
            zt = bottom + (top - bottom) * (f ** 1.3) * 0.96
            rr = _interp(zt, zs, rs) * rng.uniform(0.7, 0.95)
            start_z = zt + rng.uniform(0.0, 0.25)
            cr = min(max(0.45 * _interp(zt, zs, rs) + 0.25, 0.3), 1.2)
        else:
            zt = bottom + (top - bottom) * rng.uniform(0.18, 0.92)
            rr = _interp(zt, zs, rs) * rng.uniform(*TIP_RADIUS)
            start_z = min(trunk_top_z, bottom + (zt - bottom) * rng.uniform(0.2, 0.6)) if zt > trunk_top_z else zt * 0.8
            cr = min(max(CLUSTER_FRACTION * rmax, CLUSTER_MIN_M), CLUSTER_MAX_M) * rng.uniform(0.8, 1.2)
        a = rng.random() * math.tau
        tip = centre + Vector((math.cos(a) * rr, math.sin(a) * rr, zt))
        start = centre + up * max(min(start_z, trunk_top_z), 0.3)
        if (tip - start).length > 0.05:
            b.tube(start, tip, max(r0 * 0.35, 0.03), 'bark', 0.012, n=6)
        clusters.append((tip, cr, zt))
    total = int(cfg.get('leaf_count', 6000))
    per = max(1, total // max(len(clusters), 1))
    ll, lw = float(cfg.get('leaf_length_m', 0.2)), float(cfg.get('leaf_width_m', 0.1))
    for tip, cr, zt in clusters:
        for _ in range(per):
            for _try in range(4):
                u = rng.uniform(-1, 1)
                ang = rng.random() * math.tau
                rad = cr * rng.random() ** (1 / 3)
                p = tip + Vector((math.sqrt(1 - u * u) * math.cos(ang) * rad, math.sqrt(1 - u * u) * math.sin(ang) * rad,
                                  u * rad * 0.75))
                z = p.z - base.z
                rh = math.hypot(p.x - centre.x, p.y - centre.y)
                if bottom - 0.1 <= z <= top and rh <= _interp(z, zs, rs) * SLACK:
                    break
            else:
                continue
            d = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.7, 0.7))).normalized()
            length, wide = ll * rng.uniform(0.7, 1.2), lw * rng.uniform(0.8, 1.2)
            cross = d.cross(Vector((.17, .31, 1))).normalized()
            a_, c_ = p - d * length / 2, p + d * length / 2
            mid, left, right = p + up * wide * .25, p + cross * wide / 2, p - cross * wide / 2
            outer = rh / max(_interp(z, zs, rs), 1e-6)
            hf = (z - bottom) / max(top - bottom, 1e-6)
            light = 0.15 + 0.35 * hf + 0.2 * outer
            pick = rng.random()
            mat = 'leaflight' if pick < light * 0.45 else ('leafdark' if pick > 1 - (1 - light) * 0.45 else 'leaf')
            b.add([a_, left, c_, right, mid], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], mat)
    return {'clusters': len(clusters), 'conifer': conifer, 'crown_offset_m': round(off.length, 2),
            'profile': 'measured' if obj.get('crown_profile') else 'ellipsoid'}
