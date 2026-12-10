"""outline-jobs: the audit's outline jobs for vehicles, from the vehicle spec, with their source masks copied into the project.

    python -m toolkit.outline_jobs --run RUN_DIR --spec derived/agents/vehicle_specs_v002.json --version v001

For every vehicle with `camera`, `source_mask_path`, `source_sample_data_token` and `source_timestamp` (the view its
asset or its outline was matched in), the mask is copied byte for byte into
derived/evidence/agent_source_masks_<version>/ (with a SHA-256 manifest) and becomes one job; the others are listed as
unmeasured. Writes derived/cameras/outline_jobs_<version>.json. Name it in the recipe's `audit.outline_jobs`, next to
your traced outlines for static objects and landmarks (format: docs/spec_formats.md). Never overwrites.

Each mask's frame is checked to be the camera's frame.
"""
import argparse
import hashlib
import json
import pathlib
import re

from toolkit.runtime import RunLog, require_project, write_new_json

PRODUCER = 'toolkit.outline_jobs'
NEEDED = ('camera', 'source_mask_path', 'source_sample_data_token', 'source_timestamp')


class OutlineJobsError(RuntimeError):
    pass


def outline_jobs(run_dir, spec, version):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    mask_dir_rel = f'derived/evidence/agent_source_masks_{version}'
    jobs_rel = f'derived/cameras/outline_jobs_{version}.json'
    log('specs', 'outline_jobs_start', spec=spec, version=version)
    try:
        mask_dir, jobs_path = run / mask_dir_rel, run / jobs_rel
        if mask_dir.exists() or jobs_path.exists():
            raise OutlineJobsError(f'{mask_dir_rel} or {jobs_rel} exists; never overwrite: choose a new --version')
        vehicles = json.loads((run / spec).read_text())['vehicles']
        cams = json.loads((run / 'derived' / 'cameras' / 'camera_specs_v001.json').read_text())
        frames = {f['sample_data_token']: (ch, f) for ch, c in cams['cameras'].items() for f in c['frames']}
        names = [v['object_name'] for v in vehicles]
        if len(names) != len(set(names)):
            raise OutlineJobsError('object_name values are not unique in the spec')
        items, unmeasured, manifest = [], [], []
        mask_dir.mkdir(parents=True)
        for v in vehicles:
            base = {k: v[k] for k in ('object_name', 'instance_token', 'category') if k in v}
            base['asset_source'] = v.get('asset_source')
            if not all(v.get(k) for k in NEEDED):
                unmeasured.append({**base, 'status': 'missing_observed_outline'})
                continue
            src = pathlib.Path(v['source_mask_path'])
            src = src if src.is_absolute() else run / src
            if not src.is_file():
                raise OutlineJobsError(f'{v["object_name"]}: mask not found: {src}')
            channel, frame = frames.get(v['source_sample_data_token'], (None, None))
            if channel != v['camera'] or frame['timestamp_us'] != v['source_timestamp']:
                raise OutlineJobsError(f'{v["object_name"]}: {v["source_sample_data_token"]} is not a {v["camera"]} frame at '
                                       f'{v["source_timestamp"]}')
            label = re.sub(r'[^A-Za-z0-9_.-]+', '_', v['object_name'])
            rel = f'{mask_dir_rel}/{label}_primary_00_{src.name}'
            raw = src.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            with (run / rel).open('xb') as f:
                f.write(raw)
            items.append({**base, 'camera': v['camera'], 'source_mask_path': rel,
                          'source_sample_data_token': v['source_sample_data_token'], 'source_timestamp': v['source_timestamp'],
                          'source_mask_original_path': str(v['source_mask_path']), 'source_mask_sha256': digest})
            manifest.append({'object_name': v['object_name'], 'path': rel, 'original_path': str(v['source_mask_path']),
                             'sha256': digest, 'bytes': len(raw)})
        write_new_json(mask_dir / 'manifest.json', {'producer': PRODUCER, 'source_spec': spec, 'masks': manifest})
        write_new_json(jobs_path, {'producer': PRODUCER, 'source_spec': spec, 'items': items, 'unmeasured': unmeasured,
                                   'source_mask_bundle_manifest': f'{mask_dir_rel}/manifest.json',
                                   'scope': 'Observed source masks of the matched vehicle views, unchanged byte copies.'})
        summary = {'jobs': jobs_rel, 'measured': len(items), 'unmeasured': len(unmeasured)}
        log('specs', 'outline_jobs_complete', **summary)
        return summary
    except Exception as e:
        log('specs', 'outline_jobs_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description="The audit's vehicle outline jobs from the vehicle spec, masks copied into the project")
    ap.add_argument('--run', required=True)
    ap.add_argument('--spec', required=True, help='vehicle spec, relative to the run folder')
    ap.add_argument('--version', required=True, help='e.g. v001 -> derived/cameras/outline_jobs_v001.json')
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(outline_jobs(a.run, a.spec, a.version), indent=2))


if __name__ == '__main__':
    main()
