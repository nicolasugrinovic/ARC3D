"""footprint_walls: building footprints as polygons where a side wall clearly leaves square (feature
footprint_polygons).

    python -m toolkit.footprint_walls --run RUN_DIR --buildings derived/buildings/building_inventory_vNNN.json
                                      --out derived/buildings/footprints_vNNN.json

Per building of the inventory (its front from the spec: front_start_xy, front_tangent_xy, width_m; its depth_m), the side
wall at each end of the front (toolkit/side_walls.py's fit) from the fused LiDAR's wall cells. A footprint polygon is
proposed only on strong evidence: a wall that leaves square by more than MIN_TURN_DEG and at most
MAX_TURN_DEG (further: another building's wall, not this one's side), meets the front within FOOT_M of the spec's end
and runs side_walls.MIN_RUN_M with its density, and is not a stepped facade seen as one slanted line: no near-square
wall at that end (within SQUARE_DEG) runs SQUARE_SHARE as far or holds as many wall cells. Wall
returns count from ABOVE_M over the ground. Otherwise the building stays a rectangle.
The other end's wall confirms a strong one when it also leaves square by more than MIN_TURN_DEG,
leans the same way within AGREE_DEG and meets the front within CONFIRM_FOOT_M; two walls that lean the same way within
AGREE_DEG give parallel sides at the smaller of their angles.
The polygon is biased toward the rectangle (rather short of the wall's angle than past it): each side
turns SHRINK_DEG less than its wall.
Feature flexible_polygons: more flexible angles, the polygon still four corners. A wall up to MAX_TURN_DEG_82 from
square, its foot within FOOT_M_82, is taken; it is a
stepped facade only when a near-square wall at that end holds as many wall cells (not by how far it runs); each side
turns SHRINK_DEG_82 less than its wall (a safe margin). It keeps the spec's front and depth (built in one stage):
the front, each side from its end at that angle to depth_m behind the front, and the rear between their far ends.
footprint_xy (world xy, from front_start_xy along the front first), with the walls as evidence: copy both into the spec
(footprint_xy, evidence.footprint) where it says polygon. Never overwrites.
The LiDAR's walls only.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

from toolkit import side_walls as sw
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.footprint_walls'
FEATURE = 'footprint_polygons'
MIN_TURN_DEG = 5.0   # a wall further than this from square to the front is a reason for a polygon
SHRINK_DEG = MIN_TURN_DEG  # ... whose side then turns this much less than the wall: toward the rectangle, never past it
MAX_TURN_DEG = 20.0  # a wall further than this from square is not taken
FOOT_M = 1.5         # ... when it meets the front this close to the spec's end
OUT_M = 10.0         # wall cells this far past either end of the front are considered
REACH_M = 70.0       # ... and this far behind it
ABOVE_M = 3.0        # wall returns from this high over the ground up (side_walls' 2.5 m took a boardwalk ramp over water)
MIN_REAR_M = 2.0     # the rear between the walls' far ends must be at least this wide
SQUARE_DEG = 3.0     # a near-square wall at the same end (within this of square) that runs ...
SQUARE_SHARE = 0.6   # ... this share of the angled one's run, or holds as many wall cells, explains the returns as well
                     #     (a stepped facade)
AGREE_DEG = 6.0      # the other end's wall, leaning the same way within this, confirms a strong one: parallel sides
CONFIRM_FOOT_M = 3.0  # ... when it meets the front this close to the spec's end
FLEXIBLE = 'flexible_polygons'  # the flexible rules
MAX_TURN_DEG_82 = 30.0  # the cap
FOOT_M_82 = 2.5         # the foot tolerance
SHRINK_DEG_82 = 2.0     # the side's safe margin toward square
RULES_81 = {'max_turn': MAX_TURN_DEG, 'foot': FOOT_M, 'shrink': SHRINK_DEG, 'stepped_by_run': True}
RULES_82 = {'max_turn': MAX_TURN_DEG_82, 'foot': FOOT_M_82, 'shrink': SHRINK_DEG_82, 'stepped_by_run': False}


def rules(run=None):
    """The polygon rules of this trial's harness: the flexible ones where flexible_polygons is on, else RULES_81."""
    return RULES_82 if feature_enabled(FLEXIBLE, run) else RULES_81


class FootprintError(RuntimeError):
    pass


def _frame(b):
    return (np.array(b['front_start_xy'], float), np.array(b['front_tangent_xy'], float), np.array(b['inward_xy'], float))


def _cells(points, ground, b, min_points=1):
    o, t, n = _frame(b)
    rel = points[:, :2] - o
    u, v = rel @ t, rel @ n
    k = (u > -OUT_M) & (u < b['width_m'] + OUT_M) & (v > -2.0) & (v < REACH_M)
    if k.sum() < 3:
        return np.zeros(0), np.zeros(0)
    g = ground.z(points[k, 0], points[k, 1])
    return sw.cells(u[k], v[k], points[k, 2], g + ABOVE_M, b['base_z'] + b['height_m'], min_points)


def _square(cu, cv, at):
    """A near-square wall at the end at_u: how far back it runs and the most wall cells one holds ((0, 0) without one)."""
    if len(cu) < 4:
        return 0.0, 0
    offs = np.arange(at - sw.START_M, at + sw.START_M + 1e-9, sw.OFFSET_STEP_M)
    runs = [(end, n) for ang in np.arange(-SQUARE_DEG, SQUARE_DEG + 1e-9, sw.STEP_DEG)
            for _, _, end, n in sw._runs(cu, cv, offs, ang, -1.0, sw.FRONT_GAP_M) if n >= sw.MIN_DENSITY * end]
    return float(max((r for r, _ in runs), default=0.0)), int(max((n for _, n in runs), default=0))


def walls(b, lidar, r=RULES_81):
    """{'start': wall or None, 'end': ...}: each the fitted wall with its source, angle from square, foot offset, whether
    it is a stepped facade, whether it is evidence (`used`: strong, or `confirms` the other end's) and the angle the
    polygon's side takes (`polygon_angle_deg`: the rules' shrink closer to square, the smaller angle of two `parallel`
    walls; 0 where not used). `r`: rules() of the trial."""
    out = {}
    for end, at in (('start', 0.0), ('end', float(b['width_m']))):
        w, src = sw.fit(*lidar, at), 'lidar'
        if w is None:
            out[end] = None
            continue
        turn, foot = abs(w['angle_deg']), w['u0'] - at
        square, square_cells = _square(*lidar, at)
        stepped = bool(turn > SQUARE_DEG and ((r['stepped_by_run'] and square >= SQUARE_SHARE * w['run_m'])
                                              or square_cells >= w['cells']))
        out[end] = {'source': src, 'angle_deg': round(w['angle_deg'], 1), 'angle_from_square_deg': round(turn, 1),
                    'foot_offset_m': round(foot, 2), 'run_m': round(w['run_m'], 1), 'cells': w['cells'],
                    'square_run_m': round(square, 1), 'square_cells': square_cells, 'stepped': stepped,
                    'used': bool(MIN_TURN_DEG < turn <= r['max_turn'] and abs(foot) <= r['foot'] and not stepped)}
    s_, e_ = out['start'], out['end']
    agree = bool(s_ and e_ and s_['angle_deg'] * e_['angle_deg'] > 0 and abs(s_['angle_deg'] - e_['angle_deg']) <= AGREE_DEG)
    for x, y in ((s_, e_), (e_, s_)):
        if agree and x['used'] and not y['used'] and not y['stepped'] and abs(y['foot_offset_m']) <= CONFIRM_FOOT_M \
                and MIN_TURN_DEG < y['angle_from_square_deg'] <= r['max_turn']:
            y['used'] = y['confirms'] = True
    parallel = agree and s_['used'] and e_['used']
    for x in (s_, e_):
        if x:
            turn = min(s_['angle_from_square_deg'], e_['angle_from_square_deg']) if parallel else x['angle_from_square_deg']
            x['parallel'] = bool(parallel and x['used'])
            x['polygon_angle_deg'] = round(float(np.sign(x['angle_deg'])) * (turn - r['shrink']), 1) if x['used'] else 0.0
    return out


def polygon(b, ws, r=RULES_81):
    """footprint_xy (world) from the spec's front and depth and the strong walls' angles, or (None, why)."""
    o, t, n = _frame(b)
    w, d = float(b['width_m']), float(b['depth_m'])
    tan = {e: (np.tan(np.radians(ws[e]['polygon_angle_deg'])) if ws.get(e) and ws[e]['used'] else 0.0) for e in ('start', 'end')}
    if not any(ws.get(e) and ws[e]['used'] for e in ('start', 'end')):
        seen = [f'{e} {ws[e]["angle_from_square_deg"]:g} degrees ({ws[e]["source"]}, foot {ws[e]["foot_offset_m"]:+g} m, '
                f'{ws[e]["run_m"]:g} m, {ws[e]["cells"]} cells; a square wall {ws[e]["square_run_m"]:g} m, '
                f'{ws[e]["square_cells"]} cells{": stepped" if ws[e]["stepped"] else ""})'
                for e in ('start', 'end') if ws.get(e)]
        return None, (f'rectangle: no strong side wall at the front\'s ends (more than {MIN_TURN_DEG:g} and at most '
                      f'{r["max_turn"]:g} degrees from square, its foot within {r["foot"]:g} m, not a stepped facade)'
                      + (f' (walls seen: {"; ".join(seen)})' if seen else ' (no side wall seen)'))
    uv = [(0.0, 0.0), (w, 0.0), (w + d * tan['end'], d), (d * tan['start'], d)]
    if uv[2][0] - uv[3][0] < MIN_REAR_M:
        return None, f'rectangle: the walls\' far ends would meet within {MIN_REAR_M:g} m at depth {d:g} m'
    xy = [o + t * a + n * c for a, c in uv]
    used = [f'{e} at {ws[e]["angle_from_square_deg"]:g} degrees from square ({ws[e]["source"]}, {ws[e]["run_m"]:g} m'
            f'{", confirming the other end" if ws[e].get("confirms") else ""}), its side at {abs(ws[e]["polygon_angle_deg"]):g}'
            f'{" (parallel)" if ws[e]["parallel"] else ""}'
            for e in ('start', 'end') if ws.get(e) and ws[e]['used']]
    return [[round(float(x), 3), round(float(y), 3)] for x, y in xy], 'polygon: ' + '; '.join(used)


def footprints(run_dir, buildings, out, log=None):
    from toolkit.ground import Ground
    from toolkit.specs import _path
    run = pathlib.Path(run_dir).resolve()
    log = log or RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'footprints_start', buildings=buildings, out=out)
    if not feature_enabled(FEATURE, run):
        raise FootprintError(f'`astra footprint` is not part of this trial\'s toolkit version ({FEATURE} is off)')
    if (run / out).exists():
        raise FootprintError(f'{out} exists; never overwritten: choose a new version')
    r = rules(run)
    pts = np.load(run / 'derived' / 'geometry' / 'static_fused_v001.npz')['points'].astype(float)
    ground = Ground.load(run)
    rows = []
    for row in json.loads(_path(run, buildings).read_text())['objects']:
        b = json.loads(_path(run, row['path']).read_text())
        if b.get('kind') != 'building':
            continue
        ws = walls(b, _cells(pts, ground, b), r)
        xy, why = polygon(b, ws, r)
        row_ = {'id': row['id'], 'footprint': 'polygon' if xy else 'rectangle', 'why': why, 'walls': ws}
        if xy:
            row_['footprint_xy'] = xy
            row_['evidence'] = {'source': f'astra footprint ({out}): side walls ' + why.split(': ', 1)[1], 'confidence': 'lidar'}
        rows.append(row_)
    report = {'producer': PRODUCER, 'buildings': buildings, 'method': __doc__.split('\n\n')[1].replace('\n', ' '),
              'rules': dict(r, min_turn=MIN_TURN_DEG),
              'summary': {'buildings': len(rows), 'polygons': [x['id'] for x in rows if x['footprint'] == 'polygon']},
              'footprints': rows}
    write_new_json(run / out, report)
    log('specs', 'footprints_complete', out=out, polygons=report['summary']['polygons'])
    return report


def lines(report, out):
    s = report['summary']
    head = [f'{s["buildings"]} buildings: {len(s["polygons"])} polygons where a side wall clearly leaves square, the rest '
            f'rectangles -> {out}']
    return head + [f'  {r["id"]}: {r["why"]}' for r in report['footprints'] if r['footprint'] == 'polygon'] + \
        [f'  {r["id"]}: {r["why"]}' for r in report['footprints'] if r['footprint'] != 'polygon' and 'walls seen' in r['why']]


def main():
    ap = argparse.ArgumentParser(description='Building footprints as polygons where a side wall clearly leaves square')
    ap.add_argument('--run', required=True)
    ap.add_argument('--buildings', required=True, help='the building inventory')
    ap.add_argument('--out', required=True, help='e.g. derived/buildings/footprints_v001.json')
    a = ap.parse_args()
    require_project(a.run)
    try:
        print('\n'.join(lines(footprints(a.run, a.buildings, a.out), a.out)))
    except FootprintError as e:
        sys.exit(f'astra footprint: {e}')


if __name__ == '__main__':
    main()
