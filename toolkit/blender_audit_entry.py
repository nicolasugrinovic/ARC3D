"""Runs inside headless Blender, started by toolkit/audit.py. Not meant to be run by hand.

    blender --background --factory-startup --python-exit-code 1 BLEND --python toolkit/blender_audit_entry.py -- MODE RUN_DIR VERSION [JOBS...]

Modes (the .blend is opened by Blender before this script runs):
    materials      new scene-level material-role check (toolkit/blender_checks.py) -> material_roles_<VERSION>.json
    contact        camera reprojection (apply_cameras_v001.validate) + rendered-surface contact audit
                   (validate_scene_v006.run) -> camera_reprojection_<VERSION>.json, scene_audit_<VERSION>.json;
                   with ASTRA_WHEEL_CONTACT=1 (feature wheel_contact) also per-wheel contact (wheel_contact_v001.run)
                   -> wheel_contact_<VERSION>.json; with ASTRA_SIDEWALK_OUTLINES (feature sidewalk_outlines) also the built
                   ground under the photos' sidewalk bins (sidewalk_heights_v001.run) -> sidewalk_heights_<VERSION>.npz;
                   with ASTRA_OBJECT_CONTACT=1 (feature object_contact) also the street objects' contact
                   (object_contact_v001.run) -> object_contact_<VERSION>.json; with ASTRA_BUILDING_BASES (feature
                   building_base_report) also the buildings' bases along every wall, reported only
                   (building_bases_v001.run) -> building_bases_<VERSION>.json; with ASTRA_HELD_VEHICLES (a vehicle spec;
                   feature held_vehicle_report) also the moving vehicles a camera shows outside their
                   annotated time, reported only (held_vehicles_v001.run) -> held_vehicles_<VERSION>.json
    mask_worker    render outline masks for the items this worker claims (validate_silhouettes_claim, GPU)
    mask_manifest  unchanged validate_silhouettes_v003.render_masks over all items: renders anything a worker did not
                   finish, writes mask_manifest.json, prints MASK_MANIFEST <path>
Outline items come from the job files.
"""
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'blender_modules'))
sys.path.insert(0, str(HERE))

args = sys.argv[sys.argv.index('--') + 1:]
mode, run_dir, version, jobs = args[0], pathlib.Path(args[1]), args[2], args[3:]

import bpy  # noqa: E402
from hdd_runtime_environment import configure, log  # noqa: E402

configure()
blend = bpy.data.filepath


def outline_items():
    items = []
    for file in jobs:
        data = json.loads((run_dir / file).read_text())
        items.extend(data if isinstance(data, list) else data.get('items', []) + data.get('unmeasured', []))
    names = [item['object_name'] for item in items]
    assert len(names) == len(set(names)), 'duplicate objects in outline jobs'
    missing = [n for n in names if n not in bpy.data.objects]
    assert not missing, ('Outline jobs refer to missing scene objects', missing)
    return items


def use_gpu():
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == 'OPTIX'
    bpy.context.scene.cycles.device = 'GPU'


if mode == 'materials':
    import blender_checks
    report = blender_checks.material_roles(run_dir, os.environ.get('ASTRA_SURFACE_RULES') or blender_checks.DEFAULT_RULES,
                                           os.environ.get('ASTRA_TILE_MANIFEST') or None)
    out = run_dir / 'outputs' / 'validation' / f'material_roles_{version}.json'
    with out.open('x') as f:
        json.dump(report, f, indent=2)
    log('audit', 'material_roles', version=version, passed=report['passed'], wrong_tiled=len(report['wrong_tiled']),
        missing_tiles=len(report['missing_tiles']), unlinked_noise=len(report['unlinked_noise']))
    print('MATERIALS', json.dumps({k: report[k] if not isinstance(report[k], list) else len(report[k]) for k in
                                  ('passed', 'tiled', 'wrong_tiled', 'missing_tiles', 'unlinked_noise')}))

elif mode == 'contact':
    import apply_cameras_v001
    import validate_scene_v006
    camera = apply_cameras_v001.validate(run_dir, f'camera_reprojection_{version}.json')
    ground = validate_scene_v006.run(run_dir, version)
    if os.environ.get('ASTRA_WHEEL_CONTACT') == '1':
        import wheel_contact_v001
        print('WHEELS', json.dumps(wheel_contact_v001.run(run_dir, version)['summary']))
    if os.environ.get('ASTRA_OBJECT_CONTACT') == '1':  # street objects too
        import object_contact_v001
        print('OBJECTS', json.dumps(object_contact_v001.run(run_dir, version)['summary']))
    if os.environ.get('ASTRA_BUILDING_BASES'):  # reported only, so it never fails the pass
        try:
            import building_bases_v001
            named = json.loads(os.environ['ASTRA_BUILDING_BASES'])
            print('BASES', json.dumps(building_bases_v001.run(run_dir, version, named.get('inventory'), named.get('composites'))['summary']))
        except Exception as e:
            print('BASES_ERROR', f'{type(e).__name__}: {str(e)[:300]}')
    if os.environ.get('ASTRA_HELD_VEHICLES'):  # reported only, so it never fails the pass
        try:
            import held_vehicles_v001
            print('HELD', json.dumps(held_vehicles_v001.run(run_dir, version, os.environ['ASTRA_HELD_VEHICLES'])['summary']))
        except Exception as e:
            print('HELD_ERROR', f'{type(e).__name__}: {str(e)[:300]}')
    if os.environ.get('ASTRA_SIDEWALK_OUTLINES'):
        import sidewalk_heights_v001
        print('SIDEWALKS', json.dumps(sidewalk_heights_v001.run(run_dir, version, os.environ['ASTRA_SIDEWALK_OUTLINES'])['summary']))
    print('CONTACT', json.dumps({'camera_max_px': camera['overall']['max_px'], 'contact_passed': ground['ground_contact_overall']['passed'],
                                 'nonfinite': len(ground['geometry']['nonfinite_objects'])}))

elif mode == 'mask_worker':
    import validate_silhouettes_claim
    use_gpu()
    validate_silhouettes_claim.render_masks(run_dir, outline_items(), version=f'object_masks_{version}', blend_path=blend, claim=True)

elif mode == 'mask_manifest':
    import validate_silhouettes_v003
    use_gpu()
    manifest = validate_silhouettes_v003.render_masks(run_dir, outline_items(), version=f'object_masks_{version}', blend_path=blend)
    print('MASK_MANIFEST', manifest)

else:
    raise SystemExit(f'unknown mode {mode}')
