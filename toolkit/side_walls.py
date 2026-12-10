"""side_walls: a building's side walls as straight lines at any angle, from the LiDAR's wall returns.
Its cells, straight-wall search and refit, without stepped walls, footprints, joins or a coarse layout: the walls'
angles go into the specs, and the buildings are built from them.

Per end of a building's front, in its frame (u along the front, v inward):
  - wall cells: CELL_M cells whose returns span WALL_SPAN_M in height, between ABOVE_M over the ground and its top;
  - the side wall: the line through a point of the front line within START_M of the end, within ANGLE_DEG of square to
    the front, that wall cells follow (within NEAR_M) furthest back from the front: they start within FRONT_GAP_M of it
    and gaps up to GAP_M are bridged; it must run MIN_RUN_M at least, with MIN_DENSITY cells per metre.
"""
import numpy as np

CELL_M = 0.5
WALL_SPAN_M = 2.0
ABOVE_M = 2.5
START_M = 3.0
ANGLE_DEG = 40.0
STEP_DEG = 1.0
OFFSET_STEP_M = 0.25
NEAR_M = 0.5
FRONT_GAP_M = 6.0
GAP_M = 4.0
MIN_RUN_M = 8.0
MIN_DENSITY = 1.2     # wall cells per metre of a wall's run (sparser lines are stray returns)


def cells(u, v, z, z_lo, z_hi, min_points=1):
    """(u, v) centres of the CELL_M cells whose points (between z_lo and z_hi) span WALL_SPAN_M in height."""
    k = (z > z_lo) & (z < z_hi)
    if k.sum() < 3:
        return np.zeros(0), np.zeros(0)
    ij = np.floor(np.c_[u[k], v[k]] / CELL_M).astype(int)
    uniq, inv, cnt = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    lo = np.full(len(uniq), np.inf)
    hi = np.full(len(uniq), -np.inf)
    np.minimum.at(lo, inv, z[k])
    np.maximum.at(hi, inv, z[k])
    keep = (hi - lo >= WALL_SPAN_M) & (cnt >= min_points)
    return (uniq[keep, 0] + 0.5) * CELL_M, (uniq[keep, 1] + 0.5) * CELL_M


def _runs(cu, cv, offs, ang, lo, hi):
    """[(offset, start, end, cells)]: per line u = offset + v tan(ang) of `offs`, the cells along it (within NEAR_M) from
    the first one past `lo` on (it must lie before `hi`; distances along the line from v = 0), gaps up to GAP_M bridged."""
    th = np.radians(ang)
    # distance across the line and along it, for every offset at once (offsets x cells)
    rel_u = cu[None, :] - np.asarray(offs)[:, None]
    dist = np.abs(rel_u * np.cos(th) - cv[None, :] * np.sin(th))
    along = rel_u * np.sin(th) + cv[None, :] * np.cos(th)
    ok = (dist < NEAR_M) & (along > lo)
    out = []
    for i in np.flatnonzero(ok.sum(1) >= 4):
        a = np.sort(along[i, ok[i]])
        if a[0] > hi:
            continue
        end, n = a[0], 1
        for x in a[1:]:
            if x - end > GAP_M:
                break
            end, n = x, n + 1
        out.append((float(offs[i]), float(a[0]), float(end), int(n)))
    return out


def _straight(cu, cv, at_u):
    """The straight wall: the line that wall cells follow furthest back from the front."""
    best = None
    offs = np.arange(at_u - START_M, at_u + START_M + 1e-9, OFFSET_STEP_M)
    for ang in np.arange(-ANGLE_DEG, ANGLE_DEG + 1e-9, STEP_DEG):
        for off, start, end, n in _runs(cu, cv, offs, ang, -1.0, FRONT_GAP_M):
            if end >= MIN_RUN_M and n >= MIN_DENSITY * end and (best is None or (end, n) > (best['run_m'], best['cells'])):
                best = {'u0': off, 'angle_deg': float(ang), 'run_m': end, 'cells': n}
    return _refined(cu, cv, best) if best else None


def _refined(cu, cv, wall):
    """The wall's line fitted (least squares, across it) to its supporting cells from the front to its far end: the search's
    steps (STEP_DEG, OFFSET_STEP_M) bias it otherwise."""
    th = np.radians(wall['angle_deg'])
    rel_u = cu - wall['u0']
    along = rel_u * np.sin(th) + cv * np.cos(th)
    dist = np.abs(rel_u * np.cos(th) - cv * np.sin(th))
    k = (dist < NEAR_M) & (along > -1.0) & (along <= wall['run_m'] + 1e-6)
    if k.sum() < 4 or np.ptp(cv[k]) < 2.0:
        return wall
    slope, icpt = np.polyfit(cv[k], cu[k], 1)  # u = icpt + slope * v: the wall across the front's direction
    ang = float(np.degrees(np.arctan(slope)))
    if abs(ang) > ANGLE_DEG + STEP_DEG or abs(icpt - wall['u0']) > START_M:
        return wall
    v_far = float(cv[k].max())
    return dict(wall, u0=float(icpt), angle_deg=ang, run_m=float(np.hypot(v_far, slope * v_far)))


def fit(cu, cv, at_u):
    """The side wall at the front's end at_u: {'u0', 'angle_deg' (+ toward +u), 'run_m', 'cells'} or None."""
    if len(cu) < 4:
        return None
    return _straight(cu, cv, at_u)
