"""ground: the scene's ground height. The measured surface when ingest wrote one (feature
`measured_ground`), else ingest's one plane.

    astra ground --run RUN_DIR --xy X Y [X Y ...]       (python -m toolkit.ground)

In the rigid world (feature `rigid_world`) the road follows the terrain: on a nuScenes scene it leaves the one plane by
up to 1.19 m. Ingest then fits a road-level height grid to the fused LiDAR (`fit`) and writes it to
derived/geometry/ground_surface_v001.json, named by world_v001.json's `ground_surface`. Every tool and build module that
needs the ground's height asks `Ground` (also inside Blender: numpy only), which reads the grid bilinearly (held at its
edge value beyond it) or, without a surface, evaluates `ground_plane_z_from_local_xy` exactly.

The fit: the lowest return per `cell_m` cell within `band_m` of the road under the nearest ego position, a grid of
heights every `step_m`, least squares with second- and first-difference smoothing; cells above the surface by more than
`above_m` (sidewalks, kerbs, clutter) weigh little, cells below it by more than `huber_m` are Huber-weighted, and the
road profile (the ego positions' road heights) anchors it with weight `anchor_weight`.
"""
import argparse
import json
import pathlib

import numpy as np

SURFACE = 'derived/geometry/ground_surface_v001.json'
WORLD = 'derived/geometry/world_v001.json'
FEATURE = 'measured_ground'


def _lowest_cells(pts, cell_m):
    cell = np.floor(pts[:, :2] / cell_m).astype(np.int64)
    key = cell[:, 0] * 1000003 + cell[:, 1]
    order = np.lexsort((pts[:, 2], key))
    key, p = key[order], pts[order]
    return p[np.r_[True, key[1:] != key[:-1]]]


def fit(points, profile, plane, gs):
    """The surface file's content from the fused static points (N, 3), the road profile (K, 3) and the plane [a, b, c]."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import cKDTree
    low = _lowest_cells(np.asarray(points, float), gs['cell_m'])
    tree = cKDTree(profile[:, :2])
    _, i = tree.query(low[:, :2])
    low = low[np.abs(low[:, 2] - profile[i, 2]) < gs['band_m']]
    step = gs['step_m']
    lo = np.floor((np.r_[low[:, :2], profile[:, :2]].min(0) - gs['margin_m']) / step) * step
    hi = np.r_[low[:, :2], profile[:, :2]].max(0) + gs['margin_m']
    nx, ny = (np.ceil((hi - lo) / step).astype(int) + 1)
    grid = Grid(lo, step, np.zeros((ny, nx)))
    A, P = grid.weights(low[:, :2]), grid.weights(profile[:, :2])
    idx = np.arange(nx * ny).reshape(ny, nx)
    ops = []
    for order, lam in ((2, gs['smooth2']), (1, gs['smooth1'])):
        for axis in (0, 1):
            m = np.moveaxis(idx, axis, 0)
            rows, coef = ([m[:-2], m[1:-1], m[2:]], [1, -2, 1]) if order == 2 else ([m[:-1], m[1:]], [-1, 1])
            r = np.arange(rows[0].size)
            ops.append(np.sqrt(lam) * sparse.csr_matrix(
                (np.concatenate([np.full(r.size, c) for c in coef]), (np.tile(r, len(coef)), np.concatenate([q.ravel() for q in rows]))),
                shape=(r.size, nx * ny)))
    D = sparse.vstack(ops)
    z, wa = low[:, 2], gs['anchor_weight']
    w = np.ones(len(z))
    for _ in range(gs['iterations']):
        M = A.T @ sparse.diags(w) @ A + wa * (P.T @ P) + D.T @ D
        H = spsolve(M.tocsc(), A.T @ (w * z) + wa * (P.T @ profile[:, 2]))
        r = z - A @ H
        w = np.where(r > gs['above_m'], gs['above_weight'] * gs['above_m'] / np.maximum(r, 1e-9),
                     np.where(-r > gs['huber_m'], gs['huber_m'] / np.maximum(-r, 1e-9), 1.0))
    grid.z = H.reshape(ny, nx)
    d, _ = tree.query(low[:, :2])
    near = d < gs['report_within_m']
    surf, flat = A @ H, low[:, :2] @ np.asarray(plane[:2]) + plane[2]
    stats = lambda res: {'median_abs_m': round(float(np.median(np.abs(res))), 4),  # noqa: E731
                         'p90_abs_m': round(float(np.percentile(np.abs(res), 90)), 4)}
    report = {'road_cells_within_m': gs['report_within_m'], 'road_cells': int(near.sum()),
              'surface': stats(z[near] - surf[near]), 'plane': stats(z[near] - flat[near]),
              'profile_max_abs_m': {'surface': round(float(np.abs(profile[:, 2] - P @ H).max()), 4),
                                    'plane': round(float(np.abs(profile[:, 2] - profile[:, :2] @ np.asarray(plane[:2]) - plane[2]).max()), 4)},
              'ground_cells': int(len(low)), 'downweighted_above': int((r > gs['above_m']).sum())}
    return {'schema': 'astra-ground-surface-v001', 'origin_xy': [float(v) for v in lo], 'cell_m': float(step),
            'shape': [int(ny), int(nx)], 'z': np.round(grid.z, 4).tolist(),
            'lookup': 'z(x, y): bilinear in the grid (row j at y = origin_y + j*cell_m, column i at x = origin_x + i*cell_m), '
                      'held at the edge value beyond it (toolkit.ground.Ground)',
            'method': 'road-level surface: lowest LiDAR return per cell, smoothed least squares, raised cells down-weighted, '
                      'anchored to the road profile', 'parameters': gs, 'fit': report}


class Grid:
    """A height grid: z[j, i] at (origin_x + i*step, origin_y + j*step)."""

    def __init__(self, origin, step, z):
        self.origin, self.step, self.z = np.asarray(origin, float), float(step), np.asarray(z, float)

    def _cells(self, xy):
        ny, nx = self.z.shape
        g = (np.asarray(xy, float) - self.origin) / self.step
        g = np.clip(g, 0, [nx - 1, ny - 1])
        i0 = np.minimum(np.floor(g).astype(int), [nx - 2, ny - 2])
        return i0, g - i0

    def __call__(self, xy):
        i0, f = self._cells(xy)
        z = self.z
        return ((1 - f[:, 0]) * (1 - f[:, 1]) * z[i0[:, 1], i0[:, 0]] + f[:, 0] * (1 - f[:, 1]) * z[i0[:, 1], i0[:, 0] + 1] +
                (1 - f[:, 0]) * f[:, 1] * z[i0[:, 1] + 1, i0[:, 0]] + f[:, 0] * f[:, 1] * z[i0[:, 1] + 1, i0[:, 0] + 1])

    def at(self, x, y):
        """One point, without numpy arrays (the same bilinear lookup)."""
        ny, nx = self.z.shape
        gx = min(max((x - self.origin[0]) / self.step, 0.0), nx - 1.0)
        gy = min(max((y - self.origin[1]) / self.step, 0.0), ny - 1.0)
        i, j = min(int(gx), nx - 2), min(int(gy), ny - 2)
        fx, fy = gx - i, gy - j
        z = self.rows
        return ((1 - fx) * (1 - fy) * z[j][i] + fx * (1 - fy) * z[j][i + 1] + (1 - fx) * fy * z[j + 1][i] +
                fx * fy * z[j + 1][i + 1])

    @property
    def rows(self):
        if getattr(self, '_rows', None) is None:
            self._rows = self.z.tolist()
        return self._rows

    def weights(self, xy):
        from scipy import sparse
        ny, nx = self.z.shape
        i0, f = self._cells(xy)
        cols = [(i0[:, 1] + dy) * nx + i0[:, 0] + dx for dy in (0, 1) for dx in (0, 1)]
        vals = [(1 - f[:, 0]) * (1 - f[:, 1]), f[:, 0] * (1 - f[:, 1]), (1 - f[:, 0]) * f[:, 1], f[:, 0] * f[:, 1]]
        n = len(f)
        return sparse.csr_matrix((np.concatenate(vals), (np.tile(np.arange(n), 4), np.concatenate(cols))), shape=(n, nx * ny))


class Ground:
    """The ground's height z(x, y) in the world frame: the measured surface, or the plane when there is none."""

    def __init__(self, plane, grid=None, source=None):
        self.plane, self.grid, self.source = [float(v) for v in plane], grid, source

    @classmethod
    def load(cls, run=None, world=None):
        """From a world block (world_v001.json, or a spec's copy of it) and the run it belongs to. A spec's copy without
        `ground_surface` still gets the run's surface when the run has one."""
        run = pathlib.Path(run) if run is not None else None
        if world is None:
            world = json.loads((run / WORLD).read_text())
        rel = world.get('ground_surface')
        if rel is None and run is not None and (run / WORLD).is_file():
            rel = json.loads((run / WORLD).read_text()).get('ground_surface')
        grid = None
        if rel is not None:
            if run is None:
                raise ValueError(f'ground_surface {rel} needs the run directory to be read')
            s = json.loads((run / rel).read_text())
            grid = Grid(s['origin_xy'], s['cell_m'], s['z'])
        return cls(world['ground_plane_z_from_local_xy'], grid, rel or 'ground_plane_z_from_local_xy')

    @property
    def measured(self):
        return self.grid is not None

    def z(self, x, y):
        """Height at (x, y); scalars give a float, arrays an array."""
        if self.grid is not None and np.ndim(x) == 0 and np.ndim(y) == 0:  # one point (the build modules): plain Python
            return self.grid.at(float(x), float(y))
        xa, ya = np.asarray(x, float), np.asarray(y, float)
        if self.grid is None:
            out = self.plane[0] * xa + self.plane[1] * ya + self.plane[2]
        else:
            shape = np.broadcast(xa, ya).shape
            xy = np.c_[np.broadcast_to(xa, shape).ravel(), np.broadcast_to(ya, shape).ravel()]
            out = self.grid(xy).reshape(shape)
        return float(out) if np.ndim(out) == 0 else out

    __call__ = z

    def intersect(self, origin, directions, t_max=400.0):
        """Where rays from `origin` (3,) along `directions` (N, 3) meet the ground: (N, 3) points and (N,) ray parameters
        (nan where a ray does not reach it within t_max). The plane is solved exactly; the surface by Newton steps along
        each ray from the plane's solution (damped, so a grazing ray cannot jump far), kept where it converged."""
        o, d = np.asarray(origin, float), np.atleast_2d(np.asarray(directions, float))
        a, b, c = self.plane
        den = d[:, 2] - a * d[:, 0] - b * d[:, 1]
        t = (a * o[0] + b * o[1] + c - o[2]) / np.where(np.abs(den) < 1e-9, -1e-9, den)
        t = np.where((t > 0) & (t < t_max), t, np.nan)
        if self.grid is not None:
            gap = lambda t: o[2] + t * d[:, 2] - self.z(o[0] + t * d[:, 0], o[1] + t * d[:, 1])  # noqa: E731
            live = ~np.isnan(t)
            t = np.where(live, t, 1.0)
            for _ in range(15):
                g = gap(t)
                if np.all(np.abs(g[live]) < 1e-4):
                    break
                eps = 0.01 + 1e-3 * t
                dg = (gap(t + eps) - g) / eps
                t = np.clip(t - g / np.where(np.abs(dg) < 1e-6, -1e-6, dg), 0.75 * t - 1, 1.25 * t + 1)
            t = np.where(live & (np.abs(gap(t)) < 1e-3) & (t > 0) & (t < t_max), t, np.nan)
        return o + t[:, None] * d, t


def main():
    ap = argparse.ArgumentParser(description='The ground height at world (x, y) points: the measured surface, else the plane')
    ap.add_argument('--run', required=True)
    ap.add_argument('--xy', nargs='+', type=float, required=True, help='X Y pairs in the world frame')
    a = ap.parse_args()
    if len(a.xy) % 2:
        ap.error('--xy takes X Y pairs')
    g = Ground.load(a.run)
    xy = np.array(a.xy).reshape(-1, 2)
    print(json.dumps({'source': g.source, 'points': [{'x': float(x), 'y': float(y), 'z': round(float(g.z(x, y)), 4)}
                                                     for x, y in xy]}, indent=1))


if __name__ == '__main__':
    main()
