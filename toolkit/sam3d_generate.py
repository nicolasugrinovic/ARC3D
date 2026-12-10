"""sam3d-generate: generate SAM3D assets for several vehicles at once, one per GPU, in parallel.

    python -m toolkit.sam3d_generate --run RUN_DIR --jobs derived/sam3d/jobs_v001.json [--min-free-gib 24]

The jobs file is a list of {"name", "image", "mask"} (optional "seed", default 42; paths relative to the run folder, or a
nuScenes filename such as samples/CAM_FRONT/... relative to data/): the source image and a binary mask of
the vehicle on it (from astra sam3d-frames `best_usable_views`, or a mask you made). Each job runs
toolkit/sam3d/asset_from_mask.py in SAM3D's own environment on a GPU with at least --min-free-gib free (idle GPUs first,
then busy ones with room); a job that runs out of GPU memory is retried once on another GPU. Each job writes
derived/sam3d/<name>/ (asset.glb, layout.json, run_info.json) plus preview.png (four views of the mesh) to look at before
using the asset: `asset_source: generated:<that folder>`, `asset_glb: <that folder>/asset.glb`. Never overwrites.
About 3-4 minutes per job, mostly model loading.
"""
import argparse
import json
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time

from toolkit.runtime import RunLog, gpu_status, require_project, write_new_json

PRODUCER = 'toolkit.sam3d_generate'
TOOL = pathlib.Path(__file__).resolve().parent / 'sam3d' / 'asset_from_mask.py'
CACHE_VARS = ('HF_HOME', 'TORCH_HOME', 'XDG_CACHE_HOME', 'PYTHONPYCACHEPREFIX', 'MPLCONFIGDIR', 'CUDA_CACHE_PATH')


class Sam3dGenerateError(RuntimeError):
    pass


def preview(out_dir):
    """Four orthographic views of the generated mesh's vertices (coloured), to spot fragments or wrong shapes."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import trimesh
    mesh = trimesh.load(out_dir / 'asset.glb', force='scene').to_geometry()
    v = np.asarray(mesh.vertices)
    c = np.asarray(mesh.visual.vertex_colors)[:, :3] / 255 if hasattr(mesh.visual, 'vertex_colors') else 'k'
    idx = np.random.default_rng(0).choice(len(v), size=min(len(v), 60000), replace=False)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (a, b, title) in zip(axes, [(0, 1, 'front (x-y)'), (2, 1, 'side (z-y)'), (0, 2, 'top (x-z)'), (2, 0, 'top (z-x)')]):
        ax.scatter(v[idx, a], v[idx, b], s=.2, c=c[idx] if not isinstance(c, str) else c)
        ax.set_aspect('equal')
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle(f'{out_dir.name}: {len(mesh.faces)} faces (SAM3D canonical frame, not metric)')
    fig.savefig(out_dir / 'preview.png', dpi=90, bbox_inches='tight')
    plt.close(fig)


def _gpus(min_free_gib):
    s = gpu_status(min_free_gib=min_free_gib)
    return s['free'] + s['helpers']


def sam3d_generate(run_dir, jobs_file, min_free_gib=24.0, timeout_s=1800):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'sam3d_generate_start', jobs=jobs_file)
    try:
        jobs = json.loads((run / jobs_file).read_text())
        jobs = jobs.get('jobs', jobs) if isinstance(jobs, dict) else jobs
        names = [j['name'] for j in jobs]
        if len(names) != len(set(names)):
            raise Sam3dGenerateError('job names are not unique')
        for j in jobs:
            for k in ('image', 'mask'):
                p = pathlib.Path(j[k])
                j[k] = str(p if p.is_absolute() else run / p)
                if not p.is_absolute() and not pathlib.Path(j[k]).is_file() and (run / 'data' / p).is_file():
                    j[k] = str(run / 'data' / p)  # a nuScenes filename (samples/...), relative to the data link
                if not pathlib.Path(j[k]).is_file():
                    raise Sam3dGenerateError(f'{j["name"]}: {k} not found: {j[k]}')
            if (run / 'derived' / 'sam3d' / j['name']).exists():
                raise Sam3dGenerateError(f'derived/sam3d/{j["name"]} exists; never overwrite: choose a new name')
        gpus = _gpus(min_free_gib)
        if not gpus:
            raise Sam3dGenerateError(f'no GPU with >= {min_free_gib} GiB free: {gpu_status()["all"]}')
        env = {k: v for k, v in os.environ.items() if k not in CACHE_VARS}  # SAM3D reads the shared model caches
        todo = queue.Queue()
        for j in jobs:
            todo.put((j, 0))
        results, lock = {}, threading.Lock()

        def worker(gpu):
            while True:
                try:
                    j, tries = todo.get_nowait()
                except queue.Empty:
                    return
                out = run / 'derived' / 'sam3d' / (j['name'] if tries == 0 else f'{j["name"]}_retry')
                out.parent.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                cmd = ['python3', str(TOOL), '--image', j['image'], '--mask', j['mask'], '--out_dir', str(out),
                       '--seed', str(j.get('seed', 42))]
                with open(out.parent / f'{out.name}.log', 'w') as fh:
                    rc = subprocess.run(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=fh, stderr=subprocess.STDOUT,
                                        timeout=timeout_s).returncode
                info = json.loads((out / 'run_info.json').read_text()) if (out / 'run_info.json').is_file() else {}
                err = info.get('error') or ('' if rc == 0 else f'exit {rc}')
                if err and 'OutOfMemory' in err and tries == 0:
                    todo.put((j, 1))  # another GPU (or the same one, later)
                    continue
                ok = rc == 0 and info.get('ok', False) and (out / 'asset.glb').is_file()
                if ok:
                    try:
                        preview(out)
                    except Exception as e:  # a preview failure must not lose the asset
                        info['preview_error'] = str(e)
                with lock:
                    results[j['name']] = {'name': j['name'], 'ok': bool(ok), 'out_dir': str(out.relative_to(run)), 'gpu': gpu,
                                          'seconds': round(time.time() - t0, 1), 'error': err or None,
                                          'layout_iou': (json.loads((out / 'layout.json').read_text()).get('iou')
                                                         if (out / 'layout.json').is_file() else None),
                                          'preview': str((out / 'preview.png').relative_to(run)) if (out / 'preview.png').is_file() else None}
                log('specs', 'sam3d_generate_job', **results[j['name']])

        threads = [threading.Thread(target=worker, args=(g,)) for g in gpus[:len(jobs)]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        report = {'producer': PRODUCER, 'jobs_file': jobs_file, 'gpus': gpus[:len(jobs)], 'results': [results[n] for n in names
                                                                                                         if n in results]}
        stem = pathlib.Path(jobs_file).stem
        write_new_json(run / 'derived' / 'sam3d' / f'{stem}_results.json', report)
        summary = {'jobs': len(jobs), 'ok': sum(r['ok'] for r in results.values()),
                   'failed': [r['name'] for r in results.values() if not r['ok']], 'gpus': report['gpus'],
                   'results': f'derived/sam3d/{stem}_results.json'}
        log('specs', 'sam3d_generate_complete', **summary)
        return summary
    except Exception as e:
        log('specs', 'sam3d_generate_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Generate SAM3D assets for several vehicles in parallel, one per GPU')
    ap.add_argument('--run', required=True)
    ap.add_argument('--jobs', required=True, help='jobs file: [{"name", "image", "mask"}, ...], relative to the run folder')
    ap.add_argument('--min-free-gib', type=float, default=24.0)
    a = ap.parse_args()
    require_project(a.run)
    r = sam3d_generate(a.run, a.jobs, a.min_free_gib)
    print(json.dumps(r, indent=2))
    sys.exit(0 if not r['failed'] else 1)


if __name__ == '__main__':
    main()
