"""audit: check a built scene and write one report + a short summary.

    python -m toolkit.audit --run RUN_DIR --blend outputs/scene_0103_v005.blend --glb outputs/exports/scene_0103_v005.glb
                            --version final_v005 [--jobs derived/cameras/outline_jobs_v007.json ...]
                            [--vehicle-spec derived/agents/vehicle_specs_v022.json] [--no-helpers] [--max-mask-workers 6]

Checks, cheapest first. Phase 1 stops the audit on failure (seconds, before any GPU work):
  1. material_roles  scene-level check: tiles only on brick/asphalt role materials, no un-coordinated Noise
Phase 2 runs in parallel:
  2. glb_review      re-import the GLB in a fresh Blender (review_glb_import_v002): cameras < 0.1 px, colours, textures
  3. footprints      vehicle footprint overlaps over every exposure (audit_vehicle_footprints_v022)
  4. cameras         Blender cameras vs. K[R|t] (< 0.1 px)        } one CPU Blender process
  5. contact         rendered vehicle surfaces vs. road/terrain    } (validate_scene_v006; with the feature
                     wheel_contact also every wheel: no more than 2 cm floating or 5 cm sunk, wheel_contact_v001;
                     with the feature object_contact also every street object within 0.10 m of the
                     surface under it, object_contact_v001)
  5b. sidewalks      feature sidewalk_outlines: the built ground under the bins of the newest
                     derived/static/sidewalk_outlines_vNNN.json (sidewalk_heights_v001, in the contact pass) against the
                     photos' raised ground (toolkit.sidewalks.check). Reported, not pass/fail.
  6. outlines        object masks on every free GPU (+ busy GPUs with >= 8 GiB free as helpers), then IoU scoring
                     (validate_silhouettes_claim/_v003, evaluate_silhouettes_v003). Reported, not pass/fail.
Writes into RUN_DIR/outputs/validation (never overwriting): material_roles_, glb_import_<V>/, footprint_overlap_audit_,
camera_reprojection_, scene_audit_, object_masks_<V>/, outline_metrics_ and audit_<V>.json + audit_<V>_summary.txt.
At the end, toolkit.problems turns the reports into audit_<V>_problems.md/.json and the review sheet audit_<V>_review.jpg
(when the feature `audit_problems` is on: always outside trials).
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time

from toolkit import machine
from toolkit import problems as tk_problems
from toolkit import sidewalks as tk_sidewalks
from toolkit import building_audit as tk_buildings
from toolkit import tree_audit as tk_trees
from toolkit import vehicle_alignment as tk_alignment
from toolkit.runtime import RunLog, feature_enabled, gpu_status, require_project, scene_id, write_new_json

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLENDER = machine.get('blender')
ENTRY = ROOT / 'toolkit' / 'blender_audit_entry.py'
RUNNER = ROOT / 'toolkit' / 'blender_run.py'  # hard exit after the work (Blender's exit hangs in the agent's sandbox)
MODULES = ROOT / 'toolkit' / 'blender_modules'
PRODUCER = 'toolkit.audit'
WHEEL_FEATURE = 'wheel_contact'  # per-wheel contact (blender_modules/wheel_contact_v001.py)
OBJECT_FEATURE = 'object_contact'  # street objects' contact (blender_modules/object_contact_v001.py)
BASES_FEATURE = 'building_base_report'  # buildings' bases along every wall, reported only
CONTINUED_FEATURE = 'continued_motion'  # moving vehicles continued past their last pose
HELD_FEATURE = 'held_vehicle_report'  # moving vehicles a camera shows held, reported only
EDGES_FEATURE = 'sidewalk_edge_report'  # how jagged the curbs and road edges are, reported only
SIDEWALK_FEATURE = 'sidewalk_outlines'  # built ground vs the photos' sidewalks (toolkit/sidewalks.py)
DEFAULT_JOBS = ['derived/cameras/outline_jobs_v007.json', 'derived/static/static_outline_jobs_v002.json',
                'derived/buildings/landmark_outline_jobs_v001.json']  # used when the scene's recipes name none
DEFAULT_VEHICLE_SPEC = 'derived/agents/vehicle_specs_v022.json'


def recipe_inputs(run, blend):
    """Audit inputs named by the recipe the .blend was built from (build_<v>.json records it): outline jobs from its
    `audit` block, the vehicle spec and the surface-tile files from its module kwargs, the building inventory and the
    composites (the buildings' bases). None where it names nothing."""
    out = {'recipe': None, 'jobs': None, 'vehicle_spec': None, 'surface_rules': None, 'tile_manifest': None,
           'buildings': None, 'composites': None, 'street': None}
    m = re.search(r'_(v\d+)\.blend$', str(blend))
    report = run / 'outputs' / 'validation' / f'build_{m.group(1)}.json' if m else None
    if not (report and report.is_file()):
        return out
    out['recipe'] = json.loads(report.read_text()).get('recipe')
    if not out['recipe'] or not (run / out['recipe']).is_file():
        return out
    r = json.loads((run / out['recipe']).read_text())
    out['jobs'] = r.get('audit', {}).get('outline_jobs')
    for e in r.get('modules', []):
        kw = e.get('kwargs', {})
        if e['module'].startswith('agents_apply_'):
            out['vehicle_spec'] = kw.get('spec_path', out['vehicle_spec'])
        if e['module'].startswith('buildings_apply_'):
            out['buildings'] = kw.get('inventory_path', out['buildings'])
        if e['module'].startswith('composites_'):
            out['composites'] = kw.get('composites_path', out['composites'])
        if e['module'].startswith('continue_motion_'):  # the street the continued vehicles follow
            out['street'] = kw.get('street_path', out['street'])
        if e['module'].startswith('apply_static_'):  # the street spec (sidewalk_edges)
            out['street'] = kw.get('spec_path', out['street'])
        if e['module'].startswith('apply_surface_tiles_'):
            out['surface_rules'] = kw.get('application_spec', out['surface_rules'])
            out['tile_manifest'] = kw.get('manifest', out['tile_manifest'])
    return out


class AuditError(RuntimeError):
    pass


class _Proc:
    """A child process with its own stdout file in RUN_DIR/logs."""

    def __init__(self, name, cmd, run, env, gpu=None):
        self.name, self.started = name, time.time()
        env = dict(env, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu))
        self.stdout = run / 'logs' / f'audit_{name}.stdout'
        self.handle = self.stdout.open('w')
        self.p = subprocess.Popen(cmd, cwd=run, env=env, stdout=self.handle, stderr=subprocess.STDOUT)
        self.ended = None
        threading.Thread(target=self._watch, daemon=True).start()  # records the real end time

    def _watch(self):
        self.p.wait()
        self.ended = time.time()

    def wait(self, timeout=None):
        code = self.p.wait(timeout=timeout)
        while self.ended is None:
            time.sleep(0.01)
        self.handle.close()
        self.seconds = round(self.ended - self.started, 1)
        return code

    def tail(self, n=1200):
        return self.stdout.read_text(errors='replace')[-n:]


def _blender(blend, mode, run, version, jobs=()):
    return [BLENDER, '--background', '--factory-startup', '--threads', '12', '--python-exit-code', '1', str(run / blend),
            '--python', str(RUNNER), '--', str(ENTRY), mode, str(run), version, *jobs]


def audit(run_dir, blend, version, glb=None, jobs=None, vehicle_spec=None, helpers=True, max_mask_workers=6, timeout=3600):
    run = pathlib.Path(run_dir).resolve()
    named = recipe_inputs(run, blend)
    a10 = scene_id(run) == 'scene_0103'  # the default job and spec files are scene_0103's only
    jobs = jobs or named['jobs'] or (DEFAULT_JOBS if a10 else None)
    vehicle_spec = vehicle_spec or named['vehicle_spec'] or (DEFAULT_VEHICLE_SPEC if a10 else None)
    if not jobs or not vehicle_spec:
        raise AuditError(f'{blend}: its expanded recipe names no {"outline jobs" if not jobs else "vehicle spec"}; '
                         'pass --jobs / --vehicle-spec or build from a recipe that names them')
    val = run / 'outputs' / 'validation'
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    wheels = feature_enabled(WHEEL_FEATURE, run)
    street_objects = feature_enabled(OBJECT_FEATURE, run)
    sidewalks = tk_sidewalks.newest(run) if feature_enabled(SIDEWALK_FEATURE, run) else None
    bases = feature_enabled(BASES_FEATURE, run)
    held = feature_enabled(HELD_FEATURE, run)
    env = dict(os.environ, ASTRA_RUN_DIR=str(run), ASTRA_LOG=str(run / 'logs' / 'main_logs.txt'), ASTRA_WHEEL_CONTACT='1' if wheels else '0',
               ASTRA_OBJECT_CONTACT='1' if street_objects else '0',
               ASTRA_SIDEWALK_OUTLINES=sidewalks or '',
               ASTRA_BUILDING_BASES=json.dumps({'inventory': named['buildings'], 'composites': named['composites']}) if bases else '',
               ASTRA_CONTINUED_MOTION='1' if feature_enabled(CONTINUED_FEATURE, run) else '0', ASTRA_STREET_SPEC=named['street'] or '',
               ASTRA_HELD_VEHICLES=vehicle_spec if held else '',
               ASTRA_VEHICLE_SPEC=vehicle_spec, ASTRA_FOOTPRINT_OUT=f'footprint_overlap_audit_{version}.json',
               ASTRA_SURFACE_RULES=named['surface_rules'] or '', ASTRA_TILE_MANIFEST=named['tile_manifest'] or '')
    t0 = time.time()
    results, times = {}, {}
    log('audit', 'start', blend=blend, glb=glb, version=version, jobs=jobs, vehicle_spec=vehicle_spec, recipe=named['recipe'],
        surface_rules=named['surface_rules'], tile_manifest=named['tile_manifest'])
    try:
        for path in [blend, *jobs, vehicle_spec] + ([glb] if glb else []):
            if not (run / path).is_file():
                raise AuditError(f'missing input: {run / path}')
        if (val / f'audit_{version}.json').exists():
            raise AuditError(f'audit_{version}.json exists; audits never overwrite: choose a new --version')
        val.mkdir(parents=True, exist_ok=True)

        # Phase 1: seconds, no GPU. Stop here if the scene's materials are wrong.
        p = _Proc('materials', _blender(blend, 'materials', run, version), run, env)
        if p.wait(timeout) != 0:
            raise AuditError(f'material check crashed; see {p.stdout}\n{p.tail()}')
        times['material_roles'] = p.seconds
        mat = json.loads((val / f'material_roles_{version}.json').read_text())
        results['material_roles'] = {'passed': mat['passed'], 'tiled': len(mat['tiled']), 'wrong_tiled': len(mat['wrong_tiled']),
                                     'missing_tiles': len(mat['missing_tiles']), 'unlinked_noise': len(mat['unlinked_noise'])}
        if not mat['passed']:
            return _finish(run, version, results, times, t0, log, blend, stopped='material_roles failed; GPU checks skipped')

        # Phase 2: everything else in parallel.
        gpus = gpu_status()
        mask_gpus = (gpus['free'] + (gpus['helpers'] if helpers else []))[:max_mask_workers]
        if not mask_gpus:
            raise AuditError(f'no GPU with >= 8 GiB free for outline masks: {gpus["all"]}')
        small_gpu = (gpus['helpers'] if helpers and gpus['helpers'] else gpus['free'] or mask_gpus)[0]
        log('audit', 'gpus', mask_workers=mask_gpus, glb_review=small_gpu, status=gpus['all'])
        procs = {'contact': _Proc('contact', _blender(blend, 'contact', run, version), run, env),
                 'footprints': _Proc('footprints', [sys.executable, str(MODULES / 'audit_vehicle_footprints_v022.py')], run, env)}
        if glb:
            procs['glb_review'] = _Proc('glb_review', [BLENDER, '--background', '--factory-startup', '--python-exit-code', '1',
                                                       '--python', str(RUNNER), '--', str(MODULES / 'review_glb_import_v002.py'), '--glb', glb,
                                                       '--version', f'glb_import_{version}'], run, env, gpu=small_gpu)
        workers = [_Proc(f'mask_worker_gpu{g}', _blender(blend, 'mask_worker', run, version, jobs), run, env, gpu=g) for g in mask_gpus]

        failed = []
        for i, w in enumerate(workers):
            if w.wait(timeout) != 0:
                failed.append(f'{w.name}: {w.tail(400)}')
        times['mask_workers'] = max(w.seconds for w in workers)
        m = _Proc('mask_manifest', _blender(blend, 'mask_manifest', run, version, jobs), run, env, gpu=mask_gpus[0])
        if m.wait(timeout) != 0:
            raise AuditError(f'mask manifest pass failed; see {m.stdout}\n{m.tail()}')
        manifest = next(l.split(' ', 1)[1] for l in m.stdout.read_text().splitlines() if l.startswith('MASK_MANIFEST '))
        e = _Proc('outline_scoring', [sys.executable, str(MODULES / 'evaluate_silhouettes_v003.py'), manifest,
                                      '--output', f'outline_metrics_{version}.json'], run, env)
        if e.wait(timeout) != 0:
            raise AuditError(f'outline scoring failed; see {e.stdout}\n{e.tail()}')
        times['masks_total'] = round(times['mask_workers'] + m.seconds + e.seconds, 1)
        rendered = {w.name: sum(1 for l in w.stdout.read_text().splitlines() if 'Saved:' in l) for w in workers}

        for name, proc in procs.items():
            code = proc.wait(timeout)
            times[name] = proc.seconds
            if code != 0:
                failed.append(f'{name} exited {code}: {proc.tail(600)}')

        cam = json.loads((val / f'camera_reprojection_{version}.json').read_text())['overall']
        ground = json.loads((val / f'scene_audit_{version}.json').read_text())
        gc = ground['ground_contact_overall']
        results['cameras'] = {'passed': cam['passed_subpixel'], 'rms_px': cam['rms_px'], 'max_px': cam['max_px']}
        results['contact'] = {'passed': gc['passed'] and not ground['geometry']['nonfinite_objects'],
                              'pairs': gc['agent_timestamp_pairs'], 'off_surface_over_0_10m': gc['off_surface_over_0_10m'],
                              'max_abs_gap_m': gc['max_abs_gap_m'], 'nonfinite_objects': len(ground['geometry']['nonfinite_objects'])}
        if wheels:  # every wheel within its band, not only the lowest vertex
            wc = json.loads((val / f'wheel_contact_{version}.json').read_text())['summary']
            results['contact'].update(passed=results['contact']['passed'] and wc['passed'],
                                      floating_wheel_pairs=wc['floating_wheel_pairs'], sunk_wheel_pairs=wc['sunk_wheel_pairs'],
                                      max_wheel_gap_m=wc['max_wheel_gap_m'])
        if street_objects:  # street objects within 0.10 m of the surface under them, as vehicles
            oc = json.loads((val / f'object_contact_{version}.json').read_text())['summary']
            results['contact'].update(passed=results['contact']['passed'] and oc['passed'], objects=oc['objects'],
                                      objects_off=oc['off'], objects_floating=oc['floating'], objects_sunk=oc['sunk'],
                                      objects_unsupported=oc['unsupported'], off_objects=oc['off_objects'])
        if bases:  # the buildings' bases along every wall; reported, never fails
            rel = f'outputs/validation/building_bases_{version}.json'
            try:
                results['building_bases'] = dict(json.loads((run / rel).read_text())['summary'], reported_only=True, report=rel)
            except Exception as e:
                results['building_bases'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if feature_enabled(EDGES_FEATURE, run) and named['street']:  # reported, never fails
            rel = f'outputs/validation/sidewalk_edges_{version}.json'
            try:
                from toolkit import sidewalk_strips
                full = sidewalk_strips.edge_report(json.loads((run / named['street']).read_text()))
                if not (run / rel).exists():
                    (run / rel).write_text(json.dumps(dict(full, street=named['street']), indent=2))
                results['sidewalk_edges'] = dict({k: v for k, v in full.items() if k not in ('per_strip', 'thresholds')},
                                                 reported_only=True, report=rel)
            except Exception as e:
                results['sidewalk_edges'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if held:  # moving vehicles a camera shows outside their annotated time; reported, never fails
            rel = f'outputs/validation/held_vehicles_{version}.json'
            try:
                results['held_vehicles'] = dict(json.loads((run / rel).read_text())['summary'], reported_only=True, report=rel)
            except Exception as e:
                results['held_vehicles'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if sidewalks:  # reported, not pass/fail, and never fails the audit
            try:
                results['sidewalks'] = tk_sidewalks.check(run, version, sidewalks, log)['summary']
            except Exception as e:
                results['sidewalks'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        elif feature_enabled(SIDEWALK_FEATURE, run):
            results['sidewalks'] = {'reported_only': True, 'outlines': 'none: run astra sidewalks'}
        fp = json.loads((val / f'footprint_overlap_audit_{version}.json').read_text())
        results['footprints'] = {'passed': fp['significant_pairs'] == 0, 'pairs': fp['agent_timestamp_pairs'],
                                 'significant_pairs': fp['significant_pairs']}
        if glb:
            gr = val / f'glb_import_{version}' / 'review.json'
            g = json.loads(gr.read_text()) if gr.exists() else {}
            results['glb_review'] = {'passed': procs['glb_review'].p.returncode == 0,
                                     'camera_max_px': max((c['projection_max_px'] for c in g.get('cameras', {}).values()), default=None),
                                     'colored_vehicles': len(g.get('vehicle_vertex_colors', [])),
                                     'images': len(g.get('images', [])), 'expected_images': g.get('expected_gltf_images')}
        om = json.loads((val / f'outline_metrics_{version}.json').read_text())['overall']
        results['outlines'] = {'reported_only': True, 'measured_objects': om['measured_objects'], 'mean_iou': om['mean_iou'],
                               'unmeasured_objects': om['unmeasured_objects'], 'mask_gpus': mask_gpus, 'masks_per_worker': rendered}
        if feature_enabled(tk_alignment.FEATURE, run):  # every vehicle in many photos; reported, never fails
            rel = f'outputs/validation/alignment_{version}.json'
            try:
                t_al = time.time()
                al = tk_alignment.measure(run, vehicle_spec, rel, log=log)['summary']
                results['alignment'] = dict({k: v for k, v in al.items() if k != 'not_measured'}, reported_only=True, report=rel)
                times['alignment'] = round(time.time() - t_al, 1)
            except Exception as e:
                results['alignment'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if feature_enabled(tk_buildings.FEATURE, run):  # every building against the photos; reported, never fails
            rel = f'outputs/validation/buildings_{version}.json'
            try:
                t_b = time.time()
                bs = tk_buildings.check(run, blend, rel, log=log)['summary']
                results['buildings'] = dict(bs, reported_only=True, report=rel)
                times['buildings'] = round(time.time() - t_b, 1)
            except Exception as e:
                results['buildings'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if feature_enabled('sidewalk_photo_check', run) and named['street']:  # reported, never fails
            rel = f'outputs/validation/sidewalk_photos_{version}.json'
            try:
                from toolkit import sidewalk_photo_check
                t_s = time.time()
                results['sidewalk_photos'] = dict(sidewalk_photo_check.check(run, named['street'], rel, log)['summary'],
                                                  reported_only=True, report=rel)
                times['sidewalk_photos'] = round(time.time() - t_s, 1)
            except Exception as e:
                results['sidewalk_photos'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if feature_enabled('lidar_fronts', run) and named['buildings']:  # buildings on their LiDAR walls; reported
            rel = f'outputs/validation/lidar_walls_{version}.json'
            try:
                from toolkit import walls as tk_walls
                t_w = time.time()
                src = json.loads((run / named['recipe']).read_text()).get('source_recipe') if named['recipe'] else None
                results['lidar_walls'] = dict(tk_walls.check(run, src, named['buildings'], rel, log)['summary'],
                                              reported_only=True, report=rel)
                times['lidar_walls'] = round(time.time() - t_w, 1)
            except Exception as e:
                results['lidar_walls'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if feature_enabled('lidar_objects', run) and named['street']:  # LiDAR clusters the build leaves unexplained
            rel = f'outputs/validation/lidar_objects_{version}.json'
            boxes = f'outputs/validation/scene_boxes_{pathlib.Path(blend).stem.rsplit("_", 1)[-1]}.json'
            try:
                from toolkit import lidar_objects
                t_lo = time.time()
                lo = lidar_objects.check(run, named['street'], boxes if (run / boxes).is_file() else None, rel, log)
                results['lidar_objects'] = dict(lo['summary'], reported_only=True, report=rel, scene=boxes)
                times['lidar_objects'] = round(time.time() - t_lo, 1)
            except Exception as e:
                results['lidar_objects'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if feature_enabled(tk_trees.FEATURE, run):  # every tree against the photos; reported, never fails
            rel = f'outputs/validation/trees_{version}.json'
            try:
                t_t = time.time()
                results['trees'] = dict(tk_trees.check(run, blend, rel, log=log)['summary'], reported_only=True, report=rel)
                times['trees'] = round(time.time() - t_t, 1)
            except Exception as e:
                results['trees'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if feature_enabled('vegetation_refit', run) and named['street']:  # vegetation vs photos; reported
            rel = f'outputs/validation/vegetation_{version}.json'
            try:
                from toolkit import vegetation_audit as tk_veg
                t_v = time.time()
                results['vegetation'] = dict(tk_veg.check(run, blend, rel, named['street'], log=log)['summary'], reported_only=True, report=rel)
                times['vegetation'] = round(time.time() - t_v, 1)
            except Exception as e:
                results['vegetation'] = {'reported_only': True, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if feature_enabled('vehicle_fronts', run) and vehicle_spec:  # every front checked; a gate
            try:
                vs = json.loads((run / vehicle_spec).read_text())['vehicles']
                sam = [v for v in vs if v.get('metric_mesh_path')]
                unchecked = [v['object_name'] for v in sam if v.get('front_sign') not in (1, -1)]
                sheets = sorted((run / 'derived' / 'agents').glob('fronts_v*.jpg'))
                rel = f'outputs/validation/vehicle_fronts_{version}.json'
                write_new_json(run / rel, {'producer': PRODUCER, 'spec': vehicle_spec, 'sam3d_vehicles': len(sam),
                                           'checked': len(sam) - len(unchecked), 'unchecked': unchecked,
                                           'sheet': str(sheets[-1].relative_to(run)) if sheets else None})
                results['vehicle_fronts'] = {'passed': not unchecked, 'sam3d_vehicles': len(sam), 'checked': len(sam) - len(unchecked),
                                             'unchecked': len(unchecked), 'report': rel}
            except Exception as e:
                results['vehicle_fronts'] = {'passed': False, 'error': f'{type(e).__name__}: {str(e)[:300]}'}
        if failed:
            results['process_failures'] = failed
        return _finish(run, version, results, times, t0, log, blend)
    except Exception as e:
        log('audit', 'error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def _finish(run, version, results, times, t0, log, blend, stopped=None):
    gates = [k for k, v in results.items() if isinstance(v, dict) and 'passed' in v]
    passed = all(results[k]['passed'] for k in gates) and 'process_failures' not in results and not stopped
    st = (run / blend).stat()  # identity of the audited scene, checked by the render gate
    report = {'producer': PRODUCER, 'version': version, 'passed': passed, 'stopped': stopped,
              'blend': blend, 'blend_size': st.st_size, 'blend_mtime_ns': st.st_mtime_ns, 'results': results,
              'seconds': {**times, 'total': round(time.time() - t0, 1)}}
    val = run / 'outputs' / 'validation'
    write_new_json(val / f'audit_{version}.json', report)
    lines = [f'AUDIT {version}: {"PASS" if passed else "FAIL"}' + (f' ({stopped})' if stopped else '') + f' · {report["seconds"]["total"]} s']
    for k, v in results.items():
        if k == 'process_failures':
            lines.append(f'  process failures: {len(v)}')
            continue
        state = 'info' if v.get('reported_only') else ('PASS' if v['passed'] else 'FAIL')
        detail = ', '.join(f'{a} {b:.4g}' if isinstance(b, float) else f'{a} {b}' for a, b in v.items()
                           if a not in ('passed', 'reported_only', 'masks_per_worker'))
        lines.append(f'  {state:4s} {k}: {detail}')
    listed = tk_problems.enabled(run)
    if listed:
        lines.append(f'  problems, worst first: outputs/validation/audit_{version}_problems.md')
    (val / f'audit_{version}_summary.txt').open('x').write('\n'.join(lines) + '\n')
    log('audit', 'complete' if not stopped else 'stopped', passed=passed, stopped=stopped, seconds=report['seconds'])
    if listed:
        try:
            tk_problems.problems(run, version, log=log)
        except Exception as e:  # the problem list is a reading aid: it never changes or fails the audit
            log('audit', 'problems_error', error=f'{type(e).__name__}: {str(e)[:400]}')
    print('\n'.join(lines))
    return report


def main():
    ap = argparse.ArgumentParser(description='Audit a built scene; one report plus a short summary')
    ap.add_argument('--run', required=True)
    ap.add_argument('--blend', required=True, help='relative to the run folder')
    ap.add_argument('--version', required=True, help='tag for report names, e.g. final_v005')
    ap.add_argument('--glb', help='relative to the run folder; skip the GLB review if omitted')
    ap.add_argument('--jobs', nargs='+', help="outline job files (default: the recipe's audit.outline_jobs)")
    ap.add_argument('--vehicle-spec', help="default: the recipe's agents_apply spec_path")
    ap.add_argument('--no-helpers', action='store_true', help='use only idle GPUs')
    ap.add_argument('--max-mask-workers', type=int, default=6)
    a = ap.parse_args()
    require_project(a.run)
    r = audit(a.run, a.blend, a.version, a.glb, a.jobs, a.vehicle_spec, not a.no_helpers, a.max_mask_workers)
    sys.exit(0 if r['passed'] else 1)


if __name__ == '__main__':
    main()
