"""build: recipe → native .blend + GLB, in a fresh headless Blender, with a camera gate.

    python -m toolkit.build --run RUN_DIR --recipe derived/recipe_v001.json --version v005
                            [--dataset <the scene's data folder>] [--threads 16]

The recipe names the spec files (toolkit/recipe.py); the build expands it into the fixed module list and records that
as outputs/validation/recipe_expanded_<VERSION>.json (what Blender runs and the audit reads).

RUN_DIR must contain derived/ (ingest outputs, specs, assets, the recipe) and data/ (a link to the dataset;
created from --dataset if missing). Writes, never overwriting:
    outputs/<scene id>_<VERSION>.blend, outputs/exports/<scene id>_<VERSION>.glb (+ intermediate GLBs; scene id from
    astra_project.json, e.g. scene_0103)
    outputs/validation/build_<VERSION>.json, glb_structure_*.json, camera_gate_<VERSION>.json
    logs/main_logs.txt (one log for the launcher and the Blender side), logs/build_<VERSION>.stdout

Builds with toolkit/blender_modules/reproduce_scene.py and the modules of the recipe: always headless (never a
shared live Blender), failures exit non-zero, output folders are created up front, the log path is passed in, and
the camera gate runs on every build.
"""
import argparse
import json
import os
import pathlib
import subprocess

from toolkit import machine
from toolkit import recipe as tk_recipe
from toolkit.runtime import RunLog, at_round_limit, audited_rounds, feature_enabled, require_project, round_limit, scene_id

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLENDER = machine.get('blender')
ENTRY = ROOT / 'toolkit' / 'blender_build_entry.py'
PRODUCER = 'toolkit.build'


class BuildError(RuntimeError):
    pass


def _object_offsets(run, data):
    """Whether the recipe's street spec gives a street object a support_offset_m (astra support-fit)."""
    try:
        objs = json.loads((run / data['street']).read_text()).get('objects', [])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return any(isinstance(o, dict) and 'support_offset_m' in o for o in objs)


def build(run_dir, recipe, version, dataset=None, threads=16, blender=BLENDER, timeout=3600, allow_modules=True):
    """Build one scene version. Returns a short summary; details are in the written files and the log.
    `recipe` is an agent recipe (spec files; expanded here) or, with allow_modules, a module recipe."""
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('build', 'start', recipe=recipe, version=version, blender=blender)
    try:
        lim = at_round_limit(run)
        if lim:  # no round after the trial's last; that round is delivered as it is
            raise BuildError(f'round limit reached: {lim["rounds"]} audited builds, the most this trial allows ({lim["limit"]}). '
                             f'Build no more: render and deliver the last one, {lim["last"]["blend"]} with --audit '
                             f'{lim["last"]["audit"]} (its failed checks are accepted at the limit)')
        if not (run / recipe).is_file():
            raise BuildError(f'recipe not found: {run / recipe}')
        if not (run / 'derived').is_dir():
            raise BuildError(f'{run} has no derived/ folder (run ingest and write specs first)')
        data = run / 'data'
        if not data.exists():
            if not dataset:
                raise BuildError(f'{data} missing: pass --dataset to create the link')
            data.symlink_to(pathlib.Path(dataset).resolve(), target_is_directory=True)
        if not data.is_symlink():
            raise BuildError(f'{data} must be a link to the dataset, not a copy')
        blend = run / 'outputs' / f'{scene_id(run)}_{version}.blend'
        if blend.exists():
            raise BuildError(f'{blend} exists; builds never overwrite: choose a new --version')
        for sub in ('outputs/validation', 'outputs/exports', 'runtime/tmp'):
            (run / sub).mkdir(parents=True, exist_ok=True)  # the modules assume these exist
        source = recipe
        data = json.loads((run / recipe).read_text())
        if tk_recipe.is_module_recipe(data):
            if not allow_modules:
                raise BuildError('; '.join(tk_recipe.problems(data)))
        else:
            bad = tk_recipe.problems(data)
            if bad:
                raise BuildError(f'recipe {recipe}: {"; ".join(bad)}')
            if data.get('buildings') and feature_enabled('no_scene_generators', run):
                try:
                    inv = json.loads((run / data['buildings']).read_text()).get('objects', [])
                    lathed = [o['id'] for o in inv if json.loads((run / o['path']).read_text()).get('kind') == 'lathed_landmark']
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    lathed = []  # an unreadable inventory is reported below as a missing file or by the build
                if lathed:
                    from toolkit.specs import LATHED_REFUSED
                    raise BuildError(f'{lathed}: {LATHED_REFUSED}')
            if data.get('composites') and not feature_enabled('composite_objects', run):
                raise BuildError('composite objects are not part of this trial\'s toolkit version (composite_objects is off)')
            if data.get('far_context') and not feature_enabled('far_context', run):
                raise BuildError('far context is not part of this trial\'s toolkit version (far_context is off)')
            if data.get('bridge') and not feature_enabled('bridge_tool', run):
                raise BuildError('the bridge tool is not part of this trial\'s toolkit version (bridge_tool is off)')
            if data.get('ground_texture') and not feature_enabled('photo_ground', run):
                raise BuildError('the ground texture is not part of this trial\'s toolkit version (photo_ground is off)')
            if feature_enabled('stage_review', run):  # the agent reviews these before the build
                from toolkit import review
                for key in review.STAGES:
                    if data.get(key) and (run / data[key]).is_file():
                        ok, why = review.accepted(run, data[key])
                        if not ok:
                            raise BuildError(f'{key}: {why}')
            from toolkit import walls as tk_walls  # openings stay open; checked on the photos
            blocked = tk_walls.gate(run, data)
            if blocked:
                raise BuildError('; '.join(blocked))
            applied = None
            if data.get('overrides'):
                from toolkit import overrides as tk_overrides
                try:
                    data, applied = tk_overrides.apply(run, data, version)
                except ValueError as e:
                    raise BuildError(f'overrides: {e}') from None
            expanded = tk_recipe.expand(data, smooth_shading=feature_enabled('smooth_composites', run), scene_id=scene_id(run),
                                        textured_vehicles=feature_enabled('vehicle_texture_bake', run),
                                        measured_light=feature_enabled('measured_sun', run) or feature_enabled('measured_sky', run),
                                        measured_asphalt=feature_enabled('measured_asphalt', run),
                                        far_context=feature_enabled('far_context', run),
                                        bridge=feature_enabled('bridge_tool', run),
                                        neutral_light=feature_enabled('neutral_light', run),
                                        polygons=feature_enabled('footprint_polygons', run),
                                        object_support=feature_enabled('object_contact', run) and _object_offsets(run, data),
                                        sky_hdri=feature_enabled('sky_hdri', run),
                                        ground_walls=feature_enabled('ground_walls', run),
                                        continued_motion=feature_enabled('continued_motion', run),
                                        ground_labels=feature_enabled('ground_labels', run),
                                        photo_ground=feature_enabled('photo_ground', run),
                                        lidar_objects=feature_enabled('lidar_objects', run),
                                        cone_types=feature_enabled('cone_types', run),
                                        vegetation=feature_enabled('vegetation_kinds', run),
                                        organic=feature_enabled('organic_composites', run),
                                        far_textures=feature_enabled('far_textures', run))
            if applied:
                with (run / 'outputs' / 'validation' / f'overrides_applied_{version}.json').open('x') as f:
                    json.dump(applied, f, indent=1)
                log('build', 'overrides_applied', version=version, count=len(applied['applied']),
                    corrected_files=sorted(applied['corrected_files']))
            missing = [v for m in expanded['modules'] for v in m['kwargs'].values() if isinstance(v, str) and not (run / v).is_file()]
            missing += [j for j in expanded['audit']['outline_jobs'] if not (run / j).is_file()]
            if missing:
                raise BuildError(f'recipe {recipe} names missing files: {missing}')
            recipe = f'outputs/validation/recipe_expanded_{version}.json'
            with (run / recipe).open('x') as f:
                json.dump(dict(expanded, source_recipe=source), f, indent=1)

        env = dict(os.environ, ASTRA_RUN_DIR=str(run), ASTRA_LOG=str(run / 'logs' / 'main_logs.txt'), ASTRA_BUILD_VERSION=version)
        cmd = [blender, '--background', '--factory-startup', '--threads', str(threads), '--python-exit-code', '1',
               '--python', str(ROOT / 'toolkit' / 'blender_run.py'), '--', str(ENTRY), str(run), recipe, version]
        stdout = run / 'logs' / f'build_{version}.stdout'
        with stdout.open('x') as out:
            r = subprocess.run(cmd, cwd=run, env=env, stdout=out, stderr=subprocess.STDOUT, timeout=timeout)
        if r.returncode != 0:
            tail = stdout.read_text(errors='replace')[-1500:]
            raise BuildError(f'Blender exited {r.returncode}; see {stdout}\n{tail}')

        report = json.loads((run / 'outputs' / 'validation' / f'build_{version}.json').read_text())
        gate = json.loads((run / 'outputs' / 'validation' / f'camera_gate_{version}.json').read_text())['overall']
        summary = {'recipe': source, 'blend': report['blend'], 'glb': str(pathlib.Path(report['glb']['output']).relative_to(run)),
                   'objects': report['objects'], 'meshes': report['meshes'], 'cameras': report['cameras'],
                   'actions': report['actions'], 'camera_gate_max_px': round(gate['max_px'], 5),
                   'camera_gate_passed': gate['passed_subpixel']}
        if round_limit(run):  # which round its audit will be
            n, limit = len(audited_rounds(run)) + 1, round_limit(run)
            summary['round'] = (f'{n} of {limit}: auditing this build makes it round {n}' + (
                '; the last: if its audit fails, it is rendered and delivered as it is' if n >= limit else ''))
        log('build', 'complete', **summary)
        return summary
    except Exception as e:
        log('build', 'error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='recipe → .blend + GLB in headless Blender, with a camera gate')
    ap.add_argument('--run', required=True, help='run folder containing derived/ and data/')
    ap.add_argument('--recipe', required=True, help='recipe path relative to the run folder')
    ap.add_argument('--version', required=True, help='new version tag, e.g. v005')
    ap.add_argument('--dataset', help='dataset folder to link as data/ if missing')
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(build(a.run, a.recipe, a.version, a.dataset, a.threads, allow_modules=False), indent=2))


if __name__ == '__main__':
    main()
