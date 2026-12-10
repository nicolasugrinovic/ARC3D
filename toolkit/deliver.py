"""deliver + seal: delivery data for the agent's README, then a check of the README and a hashed manifest.

    python -m toolkit.deliver deliver --run RUN_DIR --version v005 --recipe derived/recipe_v001.json --audit final_v005
                                      --render-version render_v004 --video-version v004
                                      [--roof-metrics ...] [--static-contact ...] [--road-interpretation ...] [--terrain-decision ...]
    (the agent writes RUN_DIR/README.md from outputs/inventory/delivery_facts_<VERSION>.md and its own judgement)
    python -m toolkit.deliver seal --run RUN_DIR --version v005

deliver writes data only, never README text:
    outputs/inventory/objects_<V>.csv        one row per building, agent and street object
    outputs/inventory/delivery_<V>.json      every number: counts, audit results, render/video facts, file paths
    outputs/inventory/delivery_facts_<V>.md  the same facts as a short sheet with exact file links, for writing the README
  It requires a passed audit of this exact .blend, all render frames, and videos whose timing matches the source.
  --bypassed <id> instead of --audit takes an audit bypass the agent recorded for this .blend (toolkit/bypass.py): the
  audit numbers then come from the part reports of the interrupted audit the bypass names (`audit_tag`), where they
  exist, and are marked not measured otherwise. Every recorded bypass is listed in the facts sheet.
  The four optional reports are scene-specific reviews; without them those fields are left out.
  After a delivery only the delivered version's scene is kept: the other versions' .blend (and Blender's .blend1
  backups) in outputs/ and every other .glb in outputs/exports/ (earlier versions and the export's intermediates) are
  removed, and listed in the log and the summary.
seal checks README.md (every relative link resolves; every number is found in the delivery facts; every bypass id in
logs/bypasses.json is named) and, only when it passes, writes manifest_<V>.json: SHA-256 and size of every delivered file. A README that fails writes nothing (fix it
and seal again); --accept-numbers keeps numbers not in the facts on purpose (listed in the manifest). Hashes establish
identity, not quality.

Row logic follows package_delivery_v007 (same columns and rules).
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import time

from toolkit import machine
from toolkit import bypass as tk_bypass
from toolkit import recipe as tk_recipe
from toolkit.runtime import (CAMERA_RIG, RunLog, at_round_limit, camera_rig, require_project, scene_id, write_new_json,
                             refused_accepts)

PRODUCER = 'toolkit.deliver'
CSV_FIELDS = ['category', 'id', 'class', 'spec', 'evidence', 'confidence', 'static', 'asset_source', 'lidar_points', 'roofline_status',
              'roofline_rms_px', 'roofline_max_px', 'outline_status', 'outline_iou', 'outline_evidence', 'max_abs_support_gap_m',
              'off_support_pairs', 'missing_support_pairs', 'lowest_band_max_abs_gap_m', 'lowest_band_missing_pairs',
              'lower_vertex_missing_rays', 'support_model', 'support_status', 'actual_support_surface', 'actual_support_z_m',
              'support_base_adjustment_m', 'support_method', 'support_report', 'pre_observation_motion_policy',
              'post_observation_motion_policy', 'dynamic_support_evidence', 'assumptions']


class DeliverError(RuntimeError):
    pass


def assumptions(value, path=''):
    """Fields that state assumptions or limits (package_delivery_v007.assumptions, unchanged)."""
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            loc = path + '.' + key if path else key
            if any(w in key.lower() for w in ['assum', 'limitation', 'uncertainty', 'motion_policy', 'support_evidence']):
                found.append({'path': loc, 'value': item})
            elif isinstance(item, str) and any(w in item.lower() for w in ['assumed', 'assumption', 'unobserved', 'underconstrained', 'uncertain', 'not measured']):
                found.append({'path': loc, 'value': item})
            else:
                found.extend(assumptions(item, loc))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            found.extend(assumptions(item, f'{path}[{i}]'))
    return found


def inventory_rows(read, e, outlines, audit, roofs, contact, contact_path):
    """One row per object, exactly as package_delivery_v007 builds them."""
    buildings, agents, static = read(e['buildings']), read(e['agents']), read(e['static'])
    by_outline = {x['object_name']: x for x in outlines['objects']}
    by_roof = {x['id']: x for x in roofs['buildings']} if roofs else {}
    by_ground = {x['object']: x for x in audit['ground_contact']}
    by_contact = {x['id']: x for x in contact['rows']} if contact else {}
    rows = []
    for item in buildings['objects']:
        spec = read(item['path'])
        r, outline = by_roof.get(item['id'], {}), by_outline.get(item['id'], {})
        ev = spec.get('evidence', {})
        position = ev.get('position', {}) if isinstance(ev, dict) else {}
        position = position if isinstance(position, dict) else {'source': position}
        rows.append({'category': 'buildings', 'id': item['id'], 'class': spec['kind'], 'spec': item['path'],
                     'evidence': position.get('source', ev),
                     'confidence': position.get('confidence', ev.get('confidence') if isinstance(ev, dict) else None),
                     'roofline_status': r.get('status', 'outside metric'), 'roofline_rms_px': r.get('rms_px'), 'roofline_max_px': r.get('max_px'),
                     'outline_iou': outline.get('iou'), 'outline_status': outline.get('status', 'unmeasured'),
                     'outline_evidence': outline.get('overlay'), 'assumptions': assumptions(spec)})
    for spec in agents['vehicles']:
        name = spec['object_name']
        o, g = by_outline.get(name, {}), by_ground.get(name, {})
        rows.append({'category': 'agents', 'id': name, 'class': spec['category'], 'spec': e['agents'], 'evidence': spec.get('confidence'),
                     'confidence': spec.get('confidence'), 'static': spec['static'], 'asset_source': spec['asset_source'],
                     'outline_iou': o.get('iou'), 'outline_status': o.get('status', 'unmeasured: no reliable observed outline'),
                     'outline_evidence': o.get('overlay'), 'max_abs_support_gap_m': g.get('max_abs_gap_m'),
                     'off_support_pairs': g.get('off_surface_count'), 'missing_support_pairs': g.get('missing_support_pose_count'),
                     'lowest_band_max_abs_gap_m': g.get('lowest_band_max_abs_gap_m'),
                     'lowest_band_missing_pairs': g.get('lowest_band_missing_pose_count'),
                     'lower_vertex_missing_rays': g.get('lower_vertex_missing_rays'), 'actual_support_roots': g.get('support_roots', {}),
                     'pre_observation_motion_policy': spec.get('pre_observation_motion_policy'),
                     'post_observation_motion_policy': spec.get('post_observation_motion_policy'),
                     'dynamic_support_evidence': spec.get('dynamic_support_evidence'), 'assumptions': assumptions(spec)})
    for spec in static['objects']:
        o, c = by_outline.get(spec['id'], {}), by_contact.get(spec['id'], {})
        rows.append({'category': 'static', 'id': spec['id'], 'class': spec['kind'], 'spec': e['static'], 'evidence': spec['evidence'],
                     'confidence': spec['confidence'], 'lidar_points': spec.get('point_count', 0), 'outline_iou': o.get('iou'),
                     'outline_status': o.get('status', 'unmeasured: no reviewed outline'), 'outline_evidence': o.get('overlay'),
                     'support_model': spec.get('support_model', spec.get('support_evidence', spec.get('ground_evidence', 'See actual support adjustment'))),
                     'support_status': c.get('status', 'unmeasured'), 'actual_support_surface': c.get('surface'),
                     'actual_support_z_m': c.get('support_z'), 'support_base_adjustment_m': c.get('delta_m'),
                     'support_method': c.get('method'), 'support_report': contact_path, 'assumptions': assumptions(spec)})
    if e.get('composites'):  # composite objects count as buildings or street objects by category
        for spec in read(e['composites'])['objects']:
            o = by_outline.get(spec['id'], {})
            rows.append({'category': spec.get('category', 'buildings'), 'id': spec['id'], 'class': 'composite',
                         'spec': e['composites'], 'evidence': spec.get('evidence'), 'confidence': None,
                         'parts': len(spec['parts']), 'outline_iou': o.get('iou'),
                         'outline_status': o.get('status', 'unmeasured: no reviewed outline'), 'outline_evidence': o.get('overlay'),
                         'assumptions': assumptions(spec)})
    if e.get('bridge'):  # astra bridge's lines are street objects
        for ln in [x for x in read(e['bridge'])['lines'] if x.get('build')]:
            rows.append({'category': 'static', 'id': 'Bridge_' + ln['id'], 'class': ln['kind'], 'spec': e['bridge'],
                         'evidence': f'LiDAR line ({ln["points"]} returns, spread {ln["rms_m"]} m); style from the photos',
                         'confidence': 'lidar', 'lidar_points': ln['points'], 'outline_iou': None,
                         'outline_status': 'unmeasured: a measured LiDAR line', 'outline_evidence': None,
                         'assumptions': assumptions(ln)})
    if e.get('far_context'):  # astra skyline's far blocks count as buildings
        for b in read(e['far_context'])['blocks']:
            rows.append({'category': 'buildings', 'id': b['id'], 'class': 'far_block', 'spec': e['far_context'],
                         'evidence': b.get('evidence'), 'confidence': b.get('distance_source'), 'distance_m': b.get('distance_m'),
                         'outline_iou': None, 'outline_status': 'unmeasured: far context (checked by astra skyline)',
                         'outline_evidence': None, 'assumptions': assumptions(b)})
    scores = {}
    for category in ['buildings', 'agents', 'static']:
        group = [r for r in rows if r['category'] == category]
        values = [r['outline_iou'] for r in group if r.get('outline_iou') is not None]
        scores[category] = {'instances': len(group), 'outline_measured': len(values), 'outline_unmeasured': len(group) - len(values),
                            'outline_mean_iou': sum(values) / len(values) if values else None}
    return rows, scores, agents, static


def _audit_started(run, tag, blend):
    """An audit `tag` of this .blend was started after the .blend was last written (main_logs), or DeliverError."""
    rows = [json.loads(l) for l in (run / 'logs' / 'main_logs.txt').read_text().splitlines() if l.strip().startswith('{')]
    starts = [r for r in rows if r.get('producer') == 'toolkit.audit' and r.get('action') == 'start' and r.get('version') == tag]
    written = (run / blend).stat().st_mtime
    if not any((run / r.get('blend', '')).resolve() == (run / blend).resolve() and
               datetime.datetime.fromisoformat(r['time']).timestamp() >= written for r in starts):
        raise DeliverError(f'bypass audit_tag {tag!r}: no audit {tag} of the current {blend} in logs/main_logs.txt')


def deliver(run_dir, version, recipe, audit_tag, render_version, video_version, roof_metrics=None, static_contact=None,
            road_interpretation=None, terrain_decision=None, accept=(), bypassed=None):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('deliver', 'start', version=version, recipe=recipe, audit=audit_tag, render_version=render_version, video_version=video_version,
        bypassed=bypassed)
    read = lambda p: json.loads((run / p).read_text())  # noqa: E731
    try:
        inv = run / 'outputs' / 'inventory'
        names = [inv / f'objects_{version}.csv', inv / f'delivery_{version}.json', inv / f'delivery_facts_{version}.md']
        if any(n.exists() for n in names):
            raise DeliverError(f'delivery {version} exists; deliveries never overwrite: choose a new --version')
        sid = scene_id(run)
        outputs = {'blend': f'outputs/{sid}_{version}.blend', 'glb': f'outputs/exports/{sid}_{version}.glb',
                   'viewer_camera': 'outputs/exports/front_camera.json', 'frames': f'outputs/frames/{render_version}',
                   'videos': f'outputs/videos/{video_version}',
                   'comparison_video': f'outputs/videos/{video_version}/six_view_comparison_{video_version}.mp4', 'recipe': recipe}
        missing = [v for k, v in outputs.items() if k != 'viewer_camera' and not (run / v).exists()]
        if missing:
            raise DeliverError(f'missing delivery inputs: {missing}')
        if not (run / outputs['viewer_camera']).exists():
            outputs.pop('viewer_camera')

        bypasses = tk_bypass.load(run)
        if bypassed:  # an audit the agent could not complete: numbers from its part reports, where they exist
            if audit_tag:
                raise DeliverError('pass --audit or --bypassed, not both')
            bp = tk_bypass.require(run, bypassed, 'audit', outputs['blend'])
            audit_tag = bp.get('audit_tag')
            if audit_tag:
                _audit_started(run, audit_tag, outputs['blend'])
        else:  # the audit must belong to this exact .blend and have passed
            if not audit_tag:
                raise DeliverError('deliver needs --audit <tag> (or --bypassed <id> for a recorded audit bypass)')
            ap = run / 'outputs' / 'validation' / f'audit_{audit_tag}.json'
            if not ap.exists():
                raise DeliverError(f'no audit {ap.name}: run toolkit.audit first')
            a = json.loads(ap.read_text())
            st = (run / outputs['blend']).stat()
            if (a.get('blend'), a.get('blend_size'), a.get('blend_mtime_ns')) != (outputs['blend'], st.st_size, st.st_mtime_ns):
                raise DeliverError(f'{ap.name} audited a different .blend state than {outputs["blend"]}: re-audit')
            failed = [k for k, v in a['results'].items() if isinstance(v, dict) and v.get('passed') is False]
            lim = at_round_limit(run)
            at_limit = bool(lim and lim['last']['audit'] == audit_tag and (failed or a.get('stopped')))
            if at_limit:  # the round limit: the last round delivered with its failures
                accept = tuple(accept) + tuple(failed)
            elif refused_accepts(accept, run):
                raise DeliverError(f'{refused_accepts(accept, run)} cannot be accepted in this toolkit version: fix it and re-audit')
            if not at_limit and (a.get('stopped') or [f for f in failed if f not in accept]):
                raise DeliverError(f'audit {audit_tag} did not pass: {failed or a.get("stopped")}')

        if not (run / 'outputs' / 'validation' / f'build_{version}.json').is_file():
            raise DeliverError(f'no outputs/validation/build_{version}.json: deliver a scene astra build made')
        built = read(f'outputs/validation/build_{version}.json').get('recipe')
        if built != recipe and read(built).get('source_recipe') != recipe:
            raise DeliverError(f'{outputs["blend"]} was built from {built}, not {recipe}')
        rec = tk_recipe.load(run, recipe)
        e = rec['evidence']
        cameras = camera_rig(run) if (run / CAMERA_RIG).is_file() else read(e['camera'])  # every camera rendered
        part = lambda name: (read(f'outputs/validation/{name}_{audit_tag}.json') if not bypassed or audit_tag and  # noqa: E731
                             (run / 'outputs' / 'validation' / f'{name}_{audit_tag}.json').is_file() else None)
        camera, audit, outlines = part('camera_reprojection'), part('scene_audit'), part('outline_metrics')
        glb = read(f'outputs/validation/glb_structure_{version}.json')
        video = read(f'{outputs["videos"]}/video_validation.json')
        roofs = read(roof_metrics) if roof_metrics else None
        contact = read(static_contact) if static_contact else None

        # every frame of every camera, and videos timed to the source
        frame_counts, video_files, errors = {}, {}, []
        if video['render_version'] != render_version:
            raise DeliverError(f'videos {video_version} were made from {video["render_version"]}, not {render_version}')
        for ch in cameras['camera_order']:
            spec = cameras['cameras'][ch]
            expected = [run / outputs['frames'] / ch / f"frame_{f['index']:04d}.png" for f in spec['frames']]
            if not all(p.is_file() for p in expected):
                raise DeliverError(f'{ch}: {sum(not p.is_file() for p in expected)} of {len(expected)} frames missing')
            frame_counts[ch] = len(expected)
            mp4 = run / outputs['videos'] / f'{ch}_{video_version}.mp4'
            if not mp4.is_file():
                raise DeliverError(f'missing {mp4}')
            video_files[ch] = str(mp4.relative_to(run))
            errors.append(video['videos'][ch]['timing']['max_error_s'])
        errors.append(video['comparison']['timing']['max_error_s'])
        if not all(math.isfinite(x) and x < 2e-6 for x in errors):
            raise DeliverError(f'video timing error too large: {max(errors)} s')

        rows, scores, agents, static = inventory_rows(read, e, outlines or {'objects': []}, audit or {'ground_contact': []},
                                                      roofs, contact, static_contact)
        ground_summary = None
        if audit:
            ground = audit['ground_contact_overall']
            ground_summary = {k: ground[k] for k in ['agent_timestamp_pairs', 'off_surface_over_0_10m', 'unsupported_agent_timestamp_pairs',
                                                     'lowest_mesh_band_off_surface_or_missing_pairs', 'max_abs_gap_m', 'passed', 'scope']}
            missing_ray_rows = [r for r in rows if r.get('lower_vertex_missing_rays', 0)]  # as in package_delivery_v007
            ground_summary['lower_vertex_missing_rays'] = sum(r['lower_vertex_missing_rays'] for r in missing_ray_rows)
            ground_summary['missing_ray_objects'] = [r['id'] for r in missing_ray_rows]
        if bypassed:
            audit_block = {'bypassed': bypassed, 'passed': None, 'error': bp['error'], 'instead': bp['instead'],
                           'part_reports': audit_tag, 'blend': outputs['blend'],
                           'not_measured': [k for k, v in [('cameras', camera), ('contact', audit), ('outlines', outlines)] if v is None]}
        else:
            audit_block = {'report': str(ap.relative_to(run)), 'passed': a['passed'], 'accepted_failures': failed,
                           'blend': a['blend'], 'blend_size': a['blend_size'], 'blend_mtime_ns': a['blend_mtime_ns'],
                           **({'round_limit': lim['limit']} if at_limit else {})}
        report = {'producer': PRODUCER, 'outputs': outputs, 'camera_video_files': video_files, 'recipe': rec, 'instances': rows,
                  'category_metrics': scores, 'camera_reprojection': camera['overall'] if camera else None,
                  'ground_contact': ground_summary, 'static_inventory': audit['static_inventory'] if audit else None,
                  'geometry': audit['geometry'] if audit else None, 'frame_counts': frame_counts,
                  'video_timing': video, 'glb_structure': glb, 'audit': audit_block, 'bypasses': bypasses}
        if roofs:
            report['building_rooflines'] = roofs['overall']
        if contact:
            report['static_support'] = {'report': static_contact, 'summary': contact['summary']}
        if static.get('mainland_ground'):
            terrain = read(static['mainland_ground'])
            used = {i for tri in terrain['triangles'] for i in tri}
            ve = terrain['vertex_evidence']
            report['mainland_ground'] = {'path': static['mainland_ground'], 'source_grid': terrain['summary'], 'used_mesh_vertices': len(used),
                                         'used_vertices_with_nearby_returns': sum(ve[i]['measured'] for i in used),
                                         'used_vertices_without_nearby_returns': sum(not ve[i]['measured'] for i in used),
                                         'used_access_override_vertices': sum('height_override' in ve[i] for i in used),
                                         'method': terrain.get('method') or terrain.get('producer')}  # astra ground-mesh: its producer
        if terrain_decision:
            report['terrain_consistency'] = {'report': terrain_decision, 'decision': read(terrain_decision)}
        if road_interpretation:
            report['road_interpretation'] = {'report': road_interpretation, 'review': read(road_interpretation)}

        inv.mkdir(parents=True, exist_ok=True)
        write_new_json(names[1], report)
        with names[0].open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        names[2].open('x').write(_facts_sheet(run, version, report, agents, cameras, read(e['world']), errors))
        summary = {'csv': str(names[0].relative_to(run)), 'json': str(names[1].relative_to(run)), 'facts': str(names[2].relative_to(run)),
                   'rows': len(rows), 'categories': {k: v['instances'] for k, v in scores.items()}}
        summary['pruned'] = prune(run, outputs)
        log('deliver', 'complete', **summary)
        return summary
    except Exception as ex:
        log('deliver', 'error', error=f'{type(ex).__name__}: {str(ex)[:800]}')
        raise


def prune(run, outputs):
    """Remove every scene file but the delivered .blend and .glb: the other .blend/.blend1 in outputs/ and the other
    .glb in outputs/exports/. Returns {'files': [relative paths], 'bytes': freed}."""
    keep = {(run / outputs['blend']).resolve(), (run / outputs['glb']).resolve()}
    found = [f for f in (run / 'outputs').glob('*.blend*') if re.fullmatch(r'.*\.blend\d*', f.name)]
    found += list((run / 'outputs' / 'exports').glob('*.glb'))
    gone, freed = [], 0
    for f in sorted(found):
        if f.is_file() and not f.is_symlink() and f.resolve() not in keep:
            freed += f.stat().st_size
            f.unlink()
            gone.append(str(f.relative_to(run)))
    return {'files': gone, 'bytes': freed}


def _facts_sheet(run, version, report, agents, cameras, world, video_errors):
    s, g, c = report['category_metrics'], report['ground_contact'], report['camera_reprojection']
    sam = collections.Counter(v['asset_source'].split(':', 1)[0] for v in agents['vehicles'])
    n = lambda v, d=3: 'unmeasured' if v is None else f'{v:.{d}f}'  # noqa: E731
    front = cameras['cameras']['CAM_FRONT']['frames']
    o = report['outputs']
    lines = [f'# Delivery facts {version}', '',
             'Generated by toolkit.deliver from the run\'s own reports. Use these numbers and links when writing README.md;',
             'add what was assumed rather than measured, remaining visible differences and caveats from your own judgement.', '',
             '## Files (relative to the run folder)'] + [f'- {k}: `{v}`' for k, v in o.items()] + [
             f'- inventory: `outputs/inventory/objects_{version}.csv`, `outputs/inventory/delivery_{version}.json`', '',
             '## Scene',
             f'- {s["buildings"]["instances"]} buildings/landmarks, {s["agents"]["instances"]} vehicles/bicycles '
             f'({sum(not v["static"] for v in agents["vehicles"])} animated), {s["static"]["instances"]} street objects',
             '- vehicle assets: ' + ', '.join(f'{k} {v}' for k, v in sorted(sam.items())),
             f'- {len(front)} keyframes per camera, CAM_FRONT span {front[-1]["time_s"] - front[0]["time_s"]:.6f} s; '
             f'{sum(report["frame_counts"].values())} rendered frames; max video timing error {max(video_errors):.9f} s',
             *([f'- cameras without photos, rendered from the scene and never seen in a photo: '
                f'{", ".join(c for c in cameras["camera_order"] if c not in cameras["photo_cameras"])}; the photos are those of '
                f'{", ".join(cameras["photo_cameras"])}'] if cameras.get('photo_cameras') else []),
             f'- road-plane LiDAR residual {world["ground_rmse_m"]:.4f} m; coordinates: nuScenes global minus {world["origin_global"]}', '',
             '## Audit results']
    a = report['audit']
    if a.get('bypassed'):
        lines.append(f'- audit: bypassed (`logs/bypasses.json` id `{a["bypassed"]}`): {a["error"]}; part reports from '
                     f'{a["part_reports"] or "none"}; not measured: {", ".join(a["not_measured"]) or "nothing"}')
    else:
        lines.append(f'- audit: `{a["report"]}` passed {a["passed"]}, accepted failures {a["accepted_failures"]}'
                     + (f' (delivered at the round limit: {a["round_limit"]} audited builds)' if a.get('round_limit') else ''))
    lines.append(f'- cameras: RMS {c["rms_px"]:.7f} px, max {c["max_px"]:.7f} px (consistency of the Blender cameras, not geometry fidelity)'
                 if c else '- cameras: not measured (audit bypassed)')
    lines.append(f'- contact: {g["off_surface_over_0_10m"]} gaps over 0.10 m, {g["unsupported_agent_timestamp_pairs"]} unsupported poses, '
                 f'{g["lowest_mesh_band_off_surface_or_missing_pairs"]} lowest-band failures among {g["agent_timestamp_pairs"]} pairs; '
                 f'max gap {n(g["max_abs_gap_m"], 6)} m; passed {g["passed"]}' if g else '- contact: not measured (audit bypassed)')
    for cat in ['buildings', 'agents', 'static']:
        lines.append(f'- outline IoU {cat}: mean {n(s[cat]["outline_mean_iou"])} over {s[cat]["outline_measured"]} measured, '
                     f'{s[cat]["outline_unmeasured"]} unmeasured')
    if 'building_rooflines' in report:
        r = report['building_rooflines']
        lines.append(f'- rooflines: {r["measured_objects"]} buildings, {r["observed_points"]} points, RMS {r["rms_px"]:.3f} px, '
                     f'max {r["max_px"]:.3f} px (fitting residuals, not independent)')
    if 'static_support' in report:
        cs = report['static_support']['summary']
        lines.append(f'- static support: {cs["supported"]} supported, {cs["unmeasured"]} unmeasured, max adjustment {cs["max_adjustment_m"]:.3f} m')
    if 'mainland_ground' in report:
        m = report['mainland_ground']
        lines.append(f'- mainland ground: {m["used_mesh_vertices"]} vertices, {m["used_vertices_with_nearby_returns"]} with nearby LiDAR, '
                     f'{m["used_vertices_without_nearby_returns"]} without')
    if report['bypasses']:
        lines += ['', '## Bypassed toolkit steps (`logs/bypasses.json`; name every id in the README\'s limitations)']
        lines += [f'- `{b["id"]}` ({b["step"]}): {b["error"]}. Instead: {b["instead"]}' for b in report['bypasses']]
    lines += ['', '## Reproduce (toolkit)', '```bash', f'PY={machine.get("toolkit_python")}',
              f'$PY -m toolkit.build --run {run} --recipe {o["recipe"]} --version <new tag>',
              f'$PY -m toolkit.audit --run {run} --blend outputs/{scene_id(run)}_<new tag>.blend --version <audit tag>',
              f'$PY -m toolkit.render --run {run} --blend outputs/{scene_id(run)}_<new tag>.blend --version <render tag> --audit <audit tag>',
              f'$PY -m toolkit.video --run {run} --render-version <render tag> --version <video tag>', '```', '']
    return '\n'.join(lines)


def _numbers_not_in_facts(text, delivery, facts_text):
    """README numbers (decimals, or integers with 3+ digits) that match no fact, allowing rounding to the README's decimals."""
    values = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            values.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(delivery)
    values += [float(v.replace(',', '')) for v in re.findall(r'-?\d[\d,]*\.?\d*', facts_text) if v.replace(',', '').replace('.', '').lstrip('-')]
    found = set()
    for tok in re.findall(r'(?<![\w.])\d[\d,]*\.\d+|(?<![\w.])\d{3,}[\d,]*', text):
        x = tok.replace(',', '')
        d = len(x.split('.')[1]) if '.' in x else 0
        if not any(abs(round(abs(v), d) - float(x)) < 10 ** -(d + 3) for v in values):  # a README number is read unsigned
            found.add(tok)
    return sorted(found)


def seal(run_dir, version, readme='README.md', accept_numbers=False):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('seal', 'start', version=version, readme=readme)
    try:
        man = run / f'manifest_{version}.json'
        if man.exists():
            raise DeliverError(f'{man.name} exists; seals never overwrite')
        rp = run / readme
        if not rp.is_file():
            raise DeliverError(f'{readme} missing: the agent writes it from outputs/inventory/delivery_facts_{version}.md')
        dj = run / 'outputs' / 'inventory' / f'delivery_{version}.json'
        if not dj.is_file():
            raise DeliverError(f'run deliver for {version} first')
        text = rp.read_text()
        links = sorted({l.split('#')[0] for l in re.findall(r'\]\(([^)\s]+)\)', text)
                        if not re.match(r'^(https?:|mailto:|#)', l) and l.split('#')[0]})
        broken = [l for l in links if not (run / l).exists() and l != man.name]  # the manifest is written below
        if broken:
            raise DeliverError(f'README links to missing files: {broken}')
        unnamed = [b['id'] for b in tk_bypass.load(run) if b['id'] not in text]
        if unnamed:
            log('seal', 'refused', readme_bypasses_not_named=unnamed)
            raise DeliverError(f'README does not name these bypasses from logs/bypasses.json: {unnamed}. List each one by id '
                               'under the limitations (what the toolkit could not do, what was done instead) and seal again')
        unknown = _numbers_not_in_facts(text, json.loads(dj.read_text()),
                                        (run / 'outputs' / 'inventory' / f'delivery_facts_{version}.md').read_text())
        if unknown and not accept_numbers:  # nothing is written: fix the README and seal again
            log('seal', 'refused', readme_numbers_not_in_facts=unknown[:40])
            raise DeliverError(f'README numbers not found in the delivery facts: {unknown[:20]}. Copy numbers from the facts '
                               'sheet and seal again; keep a number on purpose only with --accept-numbers (explain it in the README)')

        files = [rp] + sorted(pathlib.Path(d) / f for d, _, fs in os.walk(run / 'outputs', followlinks=True)  # include linked folders
                              for f in fs if not f.endswith('.claim'))
        delivery = json.loads(dj.read_text())
        files += [run / delivery['outputs']['recipe']] + [run / v for v in delivery['recipe']['evidence'].values() if (run / v).is_file()]
        files += [run / 'logs' / 'main_logs.txt'] + ([run / tk_bypass.PATH] if (run / tk_bypass.PATH).is_file() else [])
        files = list(dict.fromkeys(files))
        summary = {'manifest': man.name, 'files': len(files), 'readme_links': len(links), 'readme_numbers_not_in_facts': len(unknown)}
        # logs/main_logs.txt is in the manifest, so the seal's own row goes in before the hashes and nothing after them
        log('seal', 'complete', **summary)
        entries, total = [], 0
        for p in files:
            h = hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
            size = p.stat().st_size
            total += size
            entries.append({'path': str(p.relative_to(run)), 'bytes': size, 'sha256': h.hexdigest()})
        report = {'producer': PRODUCER, 'version': version, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  'readme': readme, 'readme_links_checked': len(links), 'readme_numbers_not_in_facts': unknown,
                  'numbers_accepted': bool(unknown and accept_numbers),
                  'hash_scope': 'File identity only; hashes do not establish source fidelity, geometry quality or completeness.',
                  'total_files': len(entries), 'total_bytes': total, 'files': entries}
        write_new_json(man, report)
        return {**summary, 'bytes': total, 'unknown_numbers': unknown}
    except Exception as ex:
        log('seal', 'error', error=f'{type(ex).__name__}: {str(ex)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Delivery data for the README, then README check + hashed manifest')
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('deliver')
    for flag in ['--run', '--version', '--recipe', '--render-version', '--video-version']:
        d.add_argument(flag, required=True)
    for flag in ['--roof-metrics', '--static-contact', '--road-interpretation', '--terrain-decision']:
        d.add_argument(flag)
    d.add_argument('--audit', help='the passed audit of this scene (or --bypassed)')
    d.add_argument('--bypassed', help='id of an audit bypass for this scene in logs/bypasses.json (instead of --audit)')
    d.add_argument('--accept', nargs='*', default=[])
    s = sub.add_parser('seal')
    s.add_argument('--run', required=True)
    s.add_argument('--version', required=True)
    s.add_argument('--readme', default='README.md')
    s.add_argument('--accept-numbers', action='store_true', help='keep README numbers not in the facts (explain them)')
    a = ap.parse_args()
    require_project(a.run)
    if a.cmd == 'deliver':
        r = deliver(a.run, a.version, a.recipe, a.audit, a.render_version, a.video_version, a.roof_metrics, a.static_contact,
                    a.road_interpretation, a.terrain_decision, a.accept, a.bypassed)
    else:
        r = seal(a.run, a.version, a.readme, a.accept_numbers)
    print(json.dumps(r, indent=2))


if __name__ == '__main__':
    main()
