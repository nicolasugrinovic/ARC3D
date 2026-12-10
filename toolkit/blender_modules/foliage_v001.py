"""Leaves and blades for vegetation (feature vegetation_kinds; the street kinds and the composite parts share this
code).

The street kinds hedge, shrub and grass (vegetation_v001) and the composite parts foliage and grass (composites_v002)
are built here. A hull is the shape the leaves fill, in a frame whose z is the height above its ground (the street
kinds put each leaf on the built ground under it; a composite's frame is its own):
    Prism(outline [[x, y], ...], height, top)          a hedge seen from above (a simple polygon), its top flat
                                                       ('clipped') or rounded and uneven ('loose')
    Band(line [[x, y], ...], depth, heights, top,      a hedge along a line, `depth` wide, its height per line point,
         bottoms, ground_side)                         and where its leaves start (bottoms: a hedge seen only above a
                                                       fence or wall hangs over it instead of covering it; its core's
                                                       far half, `ground_side`, still stands on the ground)
    Profile(centre [x, y], profile [[z, r], ...])      a shrub: its radius by height about a vertical axis, lumpy
    Ellipsoid(centre [x, y, z], radii [rx, ry, rz])    a shrub or a composite's ball of leaves
Each gives its surface's area, a random point on it with its outward normal (area-weighted), and its core: the solid
inside it, SHELL inside the surface, built in the darkest shade, so no sky or wall shows between the leaves.

leaves(): leaf cards (the trees' five-point leaf, tree_crowns_v001) over the hull's surface, facing out more than not,
from SHELL inside it to `rag` leaf lengths outside (a loose top or a shrub reaches farther, and a few sprigs farther
still), so the outline is ragged and the mass has no holes. Their number covers the surface COVERAGE times; above `cap`
the leaves grow so the count stays at `cap` and the cover is kept. Shades as the trees': lighter towards the top and the
outside, darker below and inside. blades(): tufts of grass blades (TUFT blades fanning from a point, each bent in two
segments) over an area. Both are deterministic for a given random generator (seeded by the object's id).

material(): the foliage material (hedges, shrubs and grass only; the trees keep theirs): a Principled
BSDF whose colour (times GAIN: a leaf mass gets about half the light of a flat face) a world-space noise varies by
`variation` (patches of lighter and darker leaves) and whose normal a finer noise bumps; the light, mid and dark shades come from the measured colours (astra vegetation) or from the one
colour (LIGHT_GAIN, DARK_GAIN).

Pure Python apart from material(), so the geometry can be checked outside Blender.
"""
import math

SHELL = 0.06              # m: leaves start this far inside the surface; the core sits there
COVERAGE = 2.2            # leaf area over surface area
LEAF = {'clipped': (0.075, 0.05), 'loose': (0.11, 0.07), 'shrub': (0.12, 0.075)}  # (length, width), m
RAG = {'clipped': 0.35, 'loose': 1.0, 'shrub': 1.1}   # how far out the leaves reach, in leaf lengths
SPRIGS = {'clipped': 0.0, 'loose': 0.05, 'shrub': 0.07}  # share of leaves farther out (1-2.5 leaf lengths)
LEAF_CAP = 100000
TUFT, TUFTS_PER_M2, TUFT_CAP = 6, 40.0, 20000
LIGHT_GAIN, DARK_GAIN = (1.45, 1.35, 1.05), (0.55, 0.6, 0.6)  # shades from one colour: per channel (yellower light)
GAIN = 2.0  # a leaf mass renders at about half the light a flat face of its colour gets (leaves turned from the sun,
            # shading each other): measured on a built scene: photo over render 2.1-2.3 with the photos' colours
VARIATION, BUMP = 0.22, 0.35


# ---------- small vector helpers (tuples) ----------

def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _norm(a):
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) or 1.0
    return (a[0] / n, a[1] / n, a[2] / n)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _rand_dir(rng):
    u, a = rng.uniform(-1, 1), rng.random() * math.tau
    s = math.sqrt(1 - u * u)
    return (s * math.cos(a), s * math.sin(a), u)


def _interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    for k in range(len(xs) - 1):
        if x <= xs[k + 1]:
            t = (x - xs[k]) / max(xs[k + 1] - xs[k], 1e-9)
            return ys[k] + t * (ys[k + 1] - ys[k])
    return ys[-1]


def polygon_area(poly):
    """Signed area of a polygon [[x, y], ...] (positive: counter-clockwise)."""
    n = len(poly)
    return sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n)) / 2


def inside_polygon(x, y, poly):
    c = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i][:2]
        x1, y1 = poly[(i + 1) % n][:2]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            c = not c
    return c


def point_in(poly, rng, tries=400):
    """A random point inside a polygon (rejection in its bounding box), or None."""
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    for _ in range(tries):
        x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
        if inside_polygon(x, y, poly):
            return x, y
    return None


class _Lumps:
    """A smooth random field over (angle, height) or (x, y): a few sines with random phases, in -1..1."""

    def __init__(self, rng, n=5, freq=(1.0, 3.5)):
        self.w = [(rng.uniform(*freq), rng.uniform(*freq), rng.random() * math.tau, rng.uniform(0.5, 1.0)) for _ in range(n)]
        self.norm = sum(a for *_, a in self.w)

    def __call__(self, u, v):
        return sum(a * math.sin(fu * u + fv * v + ph) for fu, fv, ph, a in self.w) / self.norm


# ---------- hulls ----------

class Prism:
    """A hedge seen from above: a simple polygon raised to `height`; top 'clipped' (flat) or 'loose' (rounded, uneven)."""

    def __init__(self, outline, height, top='clipped', rng=None):
        pts = [tuple(map(float, p[:2])) for p in outline]
        if polygon_area(pts) < 0:
            pts = pts[::-1]
        self.poly, self.h, self.top = pts, float(height), top
        self.edges = [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        self.lens = [math.dist(a, b) for a, b in self.edges]
        self.perimeter, self.top_area = sum(self.lens), abs(polygon_area(pts))
        self.lumps = _Lumps(rng) if (rng and top == 'loose') else None
        self.top_z = self.h

    def height_at(self, x, y):
        if self.lumps:
            return self.h * (1 + 0.08 * self.lumps(x * 1.3, y * 1.3))
        return self.h

    def area(self):
        return self.perimeter * self.h + self.top_area

    def sample(self, rng):
        if rng.random() < self.perimeter * self.h / self.area():
            k = rng.choices(range(len(self.edges)), weights=self.lens)[0]
            (x0, y0), (x1, y1) = self.edges[k]
            t = rng.random()
            x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            n = _norm((y1 - y0, -(x1 - x0), 0.0))  # outward for a counter-clockwise outline
            z = rng.random() * self.height_at(x, y)
            if self.top == 'loose':  # round the top edge over a quarter of the height (at most 0.3 m)
                r = min(0.3, 0.25 * self.h)
                top = self.height_at(x, y)
                if z > top - r:
                    a = (z - (top - r)) / r * (math.pi / 2)
                    n = _norm((n[0] * math.cos(a), n[1] * math.cos(a), math.sin(a)))
            return (x, y, z), n
        p = point_in(self.poly, rng) or self.poly[0]
        return (p[0], p[1], self.height_at(*p)), (0.0, 0.0, 1.0)

    def core(self):
        """[(vertices, ...)] polygons of the core: walls, top and bottom, SHELL inside the top."""
        h = max(self.h - SHELL, 0.02)
        lo = [(x, y, 0.0) for x, y in self.poly]
        hi = [(x, y, h) for x, y in self.poly]
        n = len(lo)
        polys = [[lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]] for i in range(n)]
        return polys + [lo[::-1], hi]


class Band:
    """A hedge along a line: `depth` wide, its height per line point (`heights`) or one `height`."""

    def __init__(self, line, depth, heights, top='clipped', rng=None, bottoms=None, ground_side=None):
        self.line = [tuple(map(float, p[:2])) for p in line]
        self.depth, self.top = float(depth), top
        self.hs = [float(h) for h in heights] if isinstance(heights, (list, tuple)) else [float(heights)] * len(self.line)
        self.bs = [min(float(b), h - 0.2) for b, h in zip(bottoms, self.hs)] if bottoms else [0.0] * len(self.line)
        self.ground_side = ground_side  # +1 / -1: the side (along the left normal) that stands on the ground when raised
        self.seg = [math.dist(a, b) for a, b in zip(self.line, self.line[1:])]
        self.arc = [0.0]
        for d in self.seg:
            self.arc.append(self.arc[-1] + d)
        self.length = self.arc[-1]
        self.lumps = _Lumps(rng) if (rng and top == 'loose') else None
        self.top_z = max(self.hs)

    def bottom(self, s):
        return _interp(s, self.arc, self.bs)

    def _at(self, s):
        """(centre (x, y), unit direction, unit left normal, height) at arc length s."""
        k = 0
        while k < len(self.seg) - 1 and s > self.arc[k + 1]:
            k += 1
        (x0, y0), (x1, y1) = self.line[k], self.line[k + 1]
        t = (s - self.arc[k]) / max(self.seg[k], 1e-9)
        d = ((x1 - x0) / max(self.seg[k], 1e-9), (y1 - y0) / max(self.seg[k], 1e-9))
        h = _interp(s, self.arc, self.hs)
        if self.lumps:
            h *= 1 + 0.08 * self.lumps(s * 1.1, 0.0)
        return (x0 + t * (x1 - x0), y0 + t * (y1 - y0)), d, (-d[1], d[0]), h

    def _side(self):
        """The mean height of the leaves' walls (top less bottom)."""
        hb = [h - b for h, b in zip(self.hs, self.bs)]
        return sum((a + b) / 2 * d for a, b, d in zip(hb, hb[1:], self.seg)) / max(self.length, 1e-9)

    def _under(self):
        """The underside's share of the plan where the hedge is raised (bottoms over 0.3 m)."""
        return sum(d for b0, b1, d in zip(self.bs, self.bs[1:], self.seg) if (b0 + b1) / 2 > 0.3) / max(self.length, 1e-9)

    def area(self):
        ends = self.depth * ((self.hs[0] - self.bs[0]) + (self.hs[-1] - self.bs[-1]))
        return 2 * self.length * self._side() + self.length * self.depth * (1 + self._under()) + ends

    def sample(self, rng):
        w_side, w_top = 2 * self.length * self._side(), self.length * self.depth
        w_under = self.length * self.depth * self._under()
        w_end = self.depth * ((self.hs[0] - self.bs[0]) + (self.hs[-1] - self.bs[-1]))
        pick = rng.random() * (w_side + w_top + w_end + w_under)
        half = self.depth / 2
        if pick < w_side + w_top:
            s = rng.random() * self.length
            c, d, nl, h = self._at(s)
            b = self.bottom(s)
            if pick < w_side:
                side = 1 if rng.random() < 0.5 else -1
                if self.ground_side and side == self.ground_side and b > 0:  # the far side stands on the ground: leaves to it
                    b = 0.0  # no bare core behind a fence or where none was built
                elif self.ground_side and b > 0 and rng.random() < b / h:  # under the raised near side: the far half's face
                    z = rng.random() * b
                    return (c[0], c[1], z), (nl[0] * side, nl[1] * side, 0.0)
                z = b + rng.random() * (h - b)
                n = (nl[0] * side, nl[1] * side, 0.0)
                if self.top == 'loose':
                    r = min(0.3, 0.25 * h, half)
                    if z > h - r:
                        a = (z - (h - r)) / r * (math.pi / 2)
                        n = _norm((n[0] * math.cos(a), n[1] * math.cos(a), math.sin(a)))
                return (c[0] + nl[0] * half * side, c[1] + nl[1] * half * side, z), n
            u = rng.uniform(-1, 1)
            return (c[0] + nl[0] * half * u, c[1] + nl[1] * half * u, h), (0.0, 0.0, 1.0)
        if pick > w_side + w_top + w_end:  # the underside of a raised stretch
            for _ in range(20):
                s = rng.random() * self.length
                if self.bottom(s) > 0.3:
                    break
            c, d, nl, h = self._at(s)
            u = rng.uniform(-1, 1)
            return (c[0] + nl[0] * half * u, c[1] + nl[1] * half * u, self.bottom(s)), (0.0, 0.0, -1.0)
        end = 0 if rng.random() < 0.5 else 1
        c, d, nl, h = self._at(0.0 if end == 0 else self.length)
        sign = -1 if end == 0 else 1
        b = self.bottom(0.0 if end == 0 else self.length)
        u, z = rng.uniform(-1, 1), b + rng.random() * (h - b)
        return (c[0] + nl[0] * half * u, c[1] + nl[1] * half * u, z), (d[0] * sign, d[1] * sign, 0.0)

    def core(self):
        polys = []
        half = max(self.depth / 2 - SHELL, 0.03)
        for k in range(len(self.seg)):
            (x0, y0), (x1, y1) = self.line[k], self.line[k + 1]
            L = max(self.seg[k], 1e-9)
            nl = (-(y1 - y0) / L, (x1 - x0) / L)
            h0, h1 = max(self.hs[k] - SHELL, 0.02), max(self.hs[k + 1] - SHELL, 0.02)
            b0, b1 = (self.bs[k] + SHELL if self.bs[k] > 0 else 0.0), (self.bs[k + 1] + SHELL if self.bs[k + 1] > 0 else 0.0)
            # a raised stretch (bottoms) stands on the ground on its far side: the half of the core away from the street
            # goes down to the ground (hidden behind the fence or wall), the near half starts where the leaves do
            halves = [(-half, half, b0, b1)]
            if self.ground_side and (b0 > 0 or b1 > 0):
                halves = [(-half, 0.0, b0, b1), (0.0, half, b0, b1)]
                k_far = 1 if self.ground_side > 0 else 0
                halves[k_far] = (*halves[k_far][:2], 0.0, 0.0)
            for q0, q1, c0, c1 in halves:
                a = [(x0 + nl[0] * q0, y0 + nl[1] * q0), (x1 + nl[0] * q0, y1 + nl[1] * q0),
                     (x1 + nl[0] * q1, y1 + nl[1] * q1), (x0 + nl[0] * q1, y0 + nl[1] * q1)]
                hz = [h0, h1, h1, h0]
                lo = [(x, y, z) for (x, y), z in zip(a, [c0, c1, c1, c0])]
                hi = [(x, y, z) for (x, y), z in zip(a, hz)]
                polys += [[lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]] for i in range(4)] + [lo[::-1], hi]
        return polys


class Profile:
    """A shrub: radius by height above the ground ([[z, r], ...], from the bottom up) about a vertical axis at
    `centre`, made lumpy (LUMP of the radius) so it is no lathe."""
    LUMP = 0.16

    def __init__(self, centre, profile, rng=None):
        self.c = (float(centre[0]), float(centre[1]))
        self.zs = [float(p[0]) for p in profile]
        self.rs = [max(float(p[1]), 0.03) for p in profile]
        self.lumps = _Lumps(rng, n=6, freq=(1.0, 4.0)) if rng else None
        self.top_z = self.zs[-1]

    def radius(self, angle, z):
        r = _interp(z, self.zs, self.rs)
        return r * (1 + self.LUMP * self.lumps(angle * 1.0, z * 2.2)) if self.lumps else r

    def area(self):
        a = sum(math.pi * (r0 + r1) * math.hypot(z1 - z0, r1 - r0)
                for z0, r0, z1, r1 in zip(self.zs, self.rs, self.zs[1:], self.rs[1:]))
        return a + math.pi * self.rs[-1] ** 2 + math.pi * self.rs[0] ** 2 * (1 if self.zs[0] > 0.05 else 0)

    def sample(self, rng):
        cap = math.pi * self.rs[-1] ** 2
        ang = rng.random() * math.tau
        if rng.random() < cap / self.area():
            rad = self.rs[-1] * math.sqrt(rng.random())
            return (self.c[0] + rad * math.cos(ang), self.c[1] + rad * math.sin(ang), self.zs[-1]), (0.0, 0.0, 1.0)
        bands = [math.pi * (r0 + r1) * math.hypot(z1 - z0, r1 - r0)
                 for z0, r0, z1, r1 in zip(self.zs, self.rs, self.zs[1:], self.rs[1:])]
        k = rng.choices(range(len(bands)), weights=bands)[0]
        z = self.zs[k] + rng.random() * (self.zs[k + 1] - self.zs[k])
        r = self.radius(ang, z)
        slope = (self.rs[k + 1] - self.rs[k]) / max(self.zs[k + 1] - self.zs[k], 1e-6)
        n = _norm((math.cos(ang), math.sin(ang), -slope))
        return (self.c[0] + r * math.cos(ang), self.c[1] + r * math.sin(ang), z), n

    def core(self, segments=16):
        rings = []
        for z, r in zip(self.zs, self.rs):
            rr = [max(self.radius(math.tau * i / segments, z) - SHELL, 0.02) for i in range(segments)]
            rings.append([(self.c[0] + q * math.cos(math.tau * i / segments), self.c[1] + q * math.sin(math.tau * i / segments),
                           max(z - (SHELL if z == self.zs[-1] else 0.0), 0.0)) for i, q in enumerate(rr)])
        polys = []
        for a, b in zip(rings, rings[1:]):
            polys += [[a[i], a[(i + 1) % segments], b[(i + 1) % segments], b[i]] for i in range(segments)]
        return polys + [rings[0][::-1], rings[-1]]


class Ellipsoid:
    """A ball of leaves: centre [x, y, z] and radii [rx, ry, rz]."""

    def __init__(self, centre, radii, rng=None):
        self.c = tuple(float(v) for v in centre)
        self.r = tuple(max(float(v), 0.03) for v in radii)
        self.lumps = _Lumps(rng, n=6, freq=(1.0, 3.0)) if rng else None
        self.top_z = self.c[2] + self.r[2]

    def area(self):
        a, b, c = self.r
        p = 1.6075
        return 4 * math.pi * (((a * b) ** p + (a * c) ** p + (b * c) ** p) / 3) ** (1 / p)

    def _point(self, d, shrink=0.0):
        k = 1 + (0.12 * self.lumps(math.atan2(d[1], d[0]), d[2] * 2.0) if self.lumps else 0.0)
        return (self.c[0] + max(self.r[0] * k - shrink, 0.02) * d[0], self.c[1] + max(self.r[1] * k - shrink, 0.02) * d[1],
                self.c[2] + max(self.r[2] * k - shrink, 0.02) * d[2])

    def sample(self, rng):
        d = _rand_dir(rng)
        p = self._point(d)
        n = _norm((d[0] / self.r[0], d[1] / self.r[1], d[2] / self.r[2]))
        return p, n

    def core(self, n=16, m=8):
        pt = lambda i, j: self._point((math.sin(math.pi * j / m) * math.cos(math.tau * i / n),  # noqa: E731
                                       math.sin(math.pi * j / m) * math.sin(math.tau * i / n), math.cos(math.pi * j / m)), SHELL)
        return [[pt(i, j), pt(i, j + 1), pt(i + 1, j + 1), pt(i + 1, j)] for j in range(m) for i in range(n)]


# ---------- leaves and blades ----------

def leaf_count(hull, style='clipped', leaf=None, cap=LEAF_CAP):
    """(count, (length, width)): COVERAGE of the hull's surface by leaves of that size, at most `cap` (bigger leaves)."""
    L, W = leaf or LEAF[style]
    n = COVERAGE * hull.area() / (0.5 * L * W)
    if n > cap:
        k = math.sqrt(n / cap)
        L, W, n = L * k, W * k, cap
    return int(n), (L, W)


def leaves(hull, rng, style='clipped', leaf=None, cap=LEAF_CAP):
    """[(five vertices (x, y, z above the ground), faces, shade)] of the hull's leaves; shade 'light', 'mid' or 'dark'."""
    n, (L, W) = leaf_count(hull, style, leaf, cap)
    rag, sprigs = RAG.get(style, 0.5) * L, SPRIGS.get(style, 0.0)
    top = max(hull.top_z, 1e-3)
    out = []
    faces = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    for _ in range(n):
        p, nrm = hull.sample(rng)
        o = rng.uniform(L, 2.5 * L) if rng.random() < sprigs else rng.uniform(-SHELL, rag)
        c = _add(p, _mul(nrm, o))
        c = (c[0], c[1], max(c[2], 0.35 * L))
        ln = _norm(_add(nrm, _mul(_rand_dir(rng), 0.9)))
        d = _norm(_cross(ln, _rand_dir(rng)))
        w = _norm(_cross(ln, d))
        length, wide = L * rng.uniform(0.75, 1.2), W * rng.uniform(0.8, 1.2)
        verts = [_add(c, _mul(d, -length / 2)), _add(c, _mul(w, wide / 2)), _add(c, _mul(d, length / 2)),
                 _add(c, _mul(w, -wide / 2)), _add(c, _mul(ln, wide * 0.2))]
        outer = (o + SHELL) / max(SHELL + rag, 1e-6)
        light = 0.12 + 0.35 * min(c[2] / top, 1.0) + 0.2 * min(outer, 1.0) + (0.15 if nrm[2] > 0.7 else 0.0)
        pick = rng.random()
        shade = 'light' if pick < light * 0.45 else ('dark' if pick > 1 - (1 - light) * 0.45 else 'mid')
        out.append((verts, faces, shade))
    return out


def blades(area, rng, height, density=TUFTS_PER_M2, cap=TUFT_CAP, blades_per_tuft=TUFT):
    """[(five vertices (x, y, z above the ground), faces, shade)] of grass blades in tufts over the polygon `area`."""
    poly = [tuple(map(float, p[:2])) for p in area]
    tufts = min(int(abs(polygon_area(poly)) * density), cap)
    width = min(max(0.012 * (height / 0.1) ** 0.3, 0.006), 0.022)
    out = []
    faces = [(0, 1, 3, 2), (2, 3, 4)]
    for _ in range(tufts):
        p = point_in(poly, rng)
        if p is None:
            break
        for _b in range(blades_per_tuft):
            a = rng.random() * math.tau
            lean = math.radians(rng.uniform(8, 35))
            h = height * rng.uniform(0.6, 1.25)
            d = (math.cos(a), math.sin(a))
            side = (-d[1] * width / 2, d[0] * width / 2)
            jx, jy = p[0] + rng.gauss(0, 0.015), p[1] + rng.gauss(0, 0.015)
            mid = (jx + d[0] * h * 0.55 * math.sin(lean), jy + d[1] * h * 0.55 * math.sin(lean), h * 0.55 * math.cos(lean))
            bend = lean * 1.6
            tip = (mid[0] + d[0] * h * 0.45 * math.sin(bend), mid[1] + d[1] * h * 0.45 * math.sin(bend),
                   mid[2] + h * 0.45 * math.cos(bend))
            verts = [(jx - side[0], jy - side[1], 0.0), (jx + side[0], jy + side[1], 0.0),
                     (mid[0] - side[0] * 0.7, mid[1] - side[1] * 0.7, mid[2]), (mid[0] + side[0] * 0.7, mid[1] + side[1] * 0.7, mid[2]),
                     tip]
            pick = rng.random()
            shade = 'light' if pick < 0.3 else ('dark' if pick > 0.8 else 'mid')
            out.append((verts, faces, shade))
    return out


# ---------- colours and material ----------

def shades(color, measured=None):
    """{'light', 'mid', 'dark': [r, g, b]} linear: the measured ones (astra vegetation's `shades`), else from `color`."""
    c = [float(v) for v in color[:3]]
    out = {'mid': c, 'light': [min(v * g, 1.0) for v, g in zip(c, LIGHT_GAIN)], 'dark': [v * g for v, g in zip(c, DARK_GAIN)]}
    for k in ('light', 'dark'):
        if measured and measured.get(k):
            out[k] = [float(v) for v in measured[k][:3]]
    return out


def material(name, color, variation=VARIATION, bump=BUMP, scale=3.0):
    """The foliage material: `color` varied in world-space patches by `variation` and bumped by `bump`."""
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    color = [min(v * GAIN, 1.0) for v in color[:3]]
    mat.diffuse_color = (*color[:3], 1)
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (*color[:3], 1)
    bsdf.inputs['Roughness'].default_value = 0.7
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.3
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = scale
    nt.links.new(geo.outputs['Position'], noise.inputs['Vector'])
    rng_ = nt.nodes.new('ShaderNodeMapRange')
    rng_.inputs['From Min'].default_value, rng_.inputs['From Max'].default_value = 0.3, 0.7
    rng_.inputs['To Min'].default_value, rng_.inputs['To Max'].default_value = 1 - variation, 1 + variation
    nt.links.new(noise.outputs['Fac'], rng_.inputs['Value'])
    mix = nt.nodes.new('ShaderNodeVectorMath')
    mix.operation = 'SCALE'
    mix.inputs[0].default_value = color[:3]
    nt.links.new(rng_.outputs['Result'], mix.inputs['Scale'])
    nt.links.new(mix.outputs['Vector'], bsdf.inputs['Base Color'])
    if bump > 0:
        fine = nt.nodes.new('ShaderNodeTexNoise')
        fine.inputs['Scale'].default_value = scale * 12
        nt.links.new(geo.outputs['Position'], fine.inputs['Vector'])
        b = nt.nodes.new('ShaderNodeBump')
        b.inputs['Strength'].default_value = bump
        b.inputs['Distance'].default_value = 0.01
        nt.links.new(fine.outputs['Fac'], b.inputs['Height'])
        nt.links.new(b.outputs['Normal'], bsdf.inputs['Normal'])
    return mat
