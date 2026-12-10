"""render: frames of a built scene at the source cameras' exact times, spread over GPUs, behind an audit gate.

    python -m toolkit.render --run RUN_DIR --blend outputs/scene_0103_v005.blend --version render_v005
                             --audit final_v005 [--accept outlines ...] [--cameras CAM_FRONT ...] [--indices 0 19 39]
                             [--gpus helpers|free|2,4] [--resume]
    python -m toolkit.render --run RUN_DIR --blend ... --version preview_v005 --preview      # 25 %, no gate
    python -m toolkit.render --run RUN_DIR --blend ... --version render_v005 --bypassed audit_v005   # see below

Full renders refuse to start unless outputs/validation/audit_<AUDIT>.json exists for this exact .blend (path, size,
modification time) and passed, or every failed check is listed in --accept. Previews (25 % resolution) need no audit.
Renders cover the cameras with photos (the camera specs) and refuse any other. The cameras without photos of a rig
(camera_rig_v001.json) are rendered by the harness after a trial (harness/rig_render.py: render(..., rig=True);
the agent never looks from a camera it has no photos of).
--bypassed <id> instead names an audit bypass the agent recorded for this .blend in logs/bypasses.json (toolkit/bypass.py).
Writes outputs/frames/<VERSION>/<CAMERA>/frame_NNNN.png (previews: outputs/comparisons/<VERSION>/...), never
overwriting; --resume continues an interrupted render. Every frame is checked to be a complete PNG of the right size.

GPUs: 'helpers' (default) uses idle GPUs plus busy GPUs with >= 8 GiB free; 'free' idle GPUs only; or an explicit list.
Measured (240 frames): 4 free GPUs 300 s, 4 free + 4 helpers 209 s; frames differ by at most 1 level.
Frames are claimed one at a time, so faster GPUs take more. Rendering is render_cameras_v001.render().
"""
import argparse
import json
import os
import pathlib
import time

from toolkit import machine
from toolkit import bypass as tk_bypass
from toolkit.audit import _Proc
from toolkit.runtime import (CAMERA_SPECS, PREVIEW_KEYFRAMES, RunLog, at_round_limit, camera_rig, feature_enabled, gpu_status,
                             refused_accepts, require_project, spread_frames,
                             review_frames)

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLENDER = machine.get('blender')
ENTRY = ROOT / 'toolkit' / 'blender_render_entry.py'
RUNNER = ROOT / 'toolkit' / 'blender_run.py'  # hard exit after the work (Blender's exit hangs in the agent's sandbox)
PRODUCER = 'toolkit.render'


class RenderError(RuntimeError):
    pass


class RenderGateError(RenderError):
    pass


def check_gate(run, blend, audit_version, accept=()):
    """Return the list of accepted failures, or raise RenderGateError."""
    path = run / 'outputs' / 'validation' / f'audit_{audit_version}.json'
    if not path.is_file():
        raise RenderGateError(f'no audit {path.name}: run toolkit.audit on {blend} first (or render a --preview)')
    rep = json.loads(path.read_text())
    st = (run / blend).stat()
    if (rep.get('blend'), rep.get('blend_size'), rep.get('blend_mtime_ns')) != (blend, st.st_size, st.st_mtime_ns):
        raise RenderGateError(f'{path.name} audited {rep.get("blend")} (size/mtime {rep.get("blend_size")}/{rep.get("blend_mtime_ns")}), '
                              f'not this {blend} ({st.st_size}/{st.st_mtime_ns}): re-audit the current scene')
    failed = [k for k, v in rep['results'].items() if isinstance(v, dict) and v.get('passed') is False]
    if rep.get('stopped'):
        failed.append('stopped: ' + rep['stopped'])
    if 'process_failures' in rep['results']:
        failed.append('process_failures')
    lim = at_round_limit(run)
    if lim and failed and lim['last']['audit'] == audit_version:  # the round limit: the last round is rendered as it is
        return [f'{f} (accepted at the round limit, {lim["limit"]} audited builds)' for f in failed]
    refused = refused_accepts(accept, run)
    if refused:
        how = {'contact': 'contact: `astra support-fit`, the problem list\'s curb-overlap shifts, the ground under it',
               'vehicle_fronts': 'vehicle_fronts: set front_sign on every SAM3D vehicle after checking its row of the fronts sheet, '
                                 'run astra vehicle-mesh into a new version'}
        raise RenderGateError(f'{refused} cannot be accepted in this toolkit version: fix it ({"; ".join(how.get(r, r) for r in refused)}), '
                              'rebuild and re-audit')
    not_accepted = [f for f in failed if f not in accept]
    if not_accepted:
        raise RenderGateError(f'audit {audit_version} failed: {not_accepted}. Fix the scene, or pass --accept for each')
    return failed


def gate(run, blend, audit=None, accept=(), bypassed=None):
    """A full render's gate: a passed audit of this .blend (check_gate), or a recorded audit bypass for it."""
    if bypassed:
        if audit:
            raise RenderGateError('pass --audit or --bypassed, not both')
        try:
            tk_bypass.require(run, bypassed, 'audit', blend)
        except tk_bypass.BypassError as e:
            raise RenderGateError(str(e))
        return [f'audit bypassed: {bypassed}']
    if not audit:
        raise RenderGateError('full renders need --audit <version>, or --bypassed <id> (or use --preview)')
    return check_gate(run, blend, audit, accept)


def _png_ok(path, size):
    from PIL import Image
    try:
        with Image.open(path) as im:
            if im.size != tuple(size):
                return False
            im.load()  # decodes the whole file: catches truncated frames
        return True
    except Exception:
        return False


def preview_indices(run, n, keyframes=None):
    """The keyframes a preview renders of a camera with n: with the feature preview_keyframes
    `keyframes` (default PREVIEW_KEYFRAMES) evenly spaced, the first and the last included; else the first, middle, last."""
    return spread_frames(n, keyframes or PREVIEW_KEYFRAMES) if feature_enabled('preview_keyframes', run) else review_frames(n)


def render(run_dir, blend, version, audit=None, accept=(), preview=False, cameras=None, indices=None, gpus='helpers',
           resume=False, max_workers=8, timeout=7200, bypassed=None, rig=False, keyframes=None):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('render', 'start', blend=blend, version=version, preview=preview, audit=audit, accept=list(accept), gpus=str(gpus),
        bypassed=bypassed, **({'keyframes': keyframes} if keyframes is not None else {}))
    t0 = time.time()
    try:
        if not (run / blend).is_file():
            raise RenderError(f'missing {run / blend}')
        if keyframes is not None:
            if not feature_enabled('preview_keyframes', run):
                raise RenderError('--keyframes: this harness version has no preview_keyframes feature; use --indices')
            if not preview or indices is not None or keyframes < 1:
                raise RenderError('--keyframes N (N >= 1) goes with --preview and without --indices')
        accepted = [] if preview or rig else gate(run, blend, audit, accept, bypassed)
        spec = camera_rig(run) if rig else json.loads((run / CAMERA_SPECS).read_text())  # rig: the harness only
        cams = cameras or spec['camera_order']
        unknown = [c for c in cams if c not in spec['cameras']]
        if unknown:
            raise RenderError(f'{", ".join(unknown)}: no photos here, so no render; the cameras with photos are '
                              f'{", ".join(spec["camera_order"])}')
        frames = [[c, i] for c in cams for i in (indices if indices is not None else
                                                    (preview_indices(run, len(spec['cameras'][c]['frames']), keyframes) if preview else
                                                     range(len(spec['cameras'][c]['frames']))))]
        folder = run / 'outputs' / ('comparisons' if preview else 'frames') / version
        if folder.exists() and not resume:
            raise RenderError(f'{folder} exists; renders never overwrite: choose a new --version or pass --resume')
        folder.mkdir(parents=True, exist_ok=True)
        for claim in folder.glob('*/*.claim'):  # stale claims from an interrupted run
            claim.unlink()
        size = lambda c: [round(spec['cameras'][c]['width'] * (.25 if preview else 1)),  # noqa: E731
                          round(spec['cameras'][c]['height'] * (.25 if preview else 1))]
        broken = [folder / c / f'frame_{i:04d}.png' for c, i in frames
                  if (folder / c / f'frame_{i:04d}.png').exists() and not _png_ok(folder / c / f'frame_{i:04d}.png', size(c))]
        for b in broken:  # e.g. truncated by a killed render: re-render instead of skipping
            b.unlink()
        if broken:
            log('render', 'broken_frames_removed', frames=[str(b.relative_to(run)) for b in broken])

        status = gpu_status()
        if isinstance(gpus, (list, tuple)):
            use = list(gpus)
        else:
            use = status['free'] + (status['helpers'] if gpus == 'helpers' else [])
        use = use[:max_workers]
        if not use:
            raise RenderError(f'no usable GPU ({gpus}): {status["all"]}')
        frames_json = run / 'runtime' / f'render_{version}_frames.json'
        frames_json.parent.mkdir(parents=True, exist_ok=True)
        frames_json.write_text(json.dumps(frames))
        env = dict(os.environ, ASTRA_RUN_DIR=str(run), ASTRA_LOG=str(run / 'logs' / 'main_logs.txt'))
        log('render', 'gpus', gpus=use, frames=len(frames), accepted_audit_failures=accepted)

        def launch(tag, gpu):
            cmd = [BLENDER, '--background', '--factory-startup', '--threads', '12', '--python-exit-code', '1', str(run / blend),
                   '--python', str(RUNNER), '--', str(ENTRY), str(run), version, '1' if preview else '0', str(frames_json)]
            return _Proc(f'render_{version}_{tag}', cmd, run, env, gpu=gpu)

        workers = [launch(f'gpu{g}', g) for g in use]
        codes = [w.wait(timeout) for w in workers]
        per = {w.name.rsplit('_', 1)[-1]: int(next((l.split()[1] for l in w.stdout.read_text().splitlines()
                                                     if l.startswith('WORKER_FRAMES')), 0)) for w in workers}
        bad = [f'{c}/frame_{i:04d}.png' for c, i in frames if not _png_ok(folder / c / f'frame_{i:04d}.png', size(c))]
        if bad and any(codes):
            for b in bad:  # a crashed worker: remove broken files and finish with one clean worker
                (folder / b).unlink(missing_ok=True)
                (folder / b).with_suffix('.claim').unlink(missing_ok=True)
            retry = launch('retry', use[0])
            retry.wait(timeout)
            bad = [f'{c}/frame_{i:04d}.png' for c, i in frames if not _png_ok(folder / c / f'frame_{i:04d}.png', size(c))]
        if bad:
            raise RenderError(f'{len(bad)} frames missing or broken, e.g. {bad[:3]}; worker exit codes {codes}')
        secs = round(time.time() - t0, 1)
        summary = {'folder': str(folder.relative_to(run)), 'frames': len(frames), 'gpus': use, 'frames_per_gpu': per,
                   'seconds': secs, 'seconds_per_frame': round(secs / max(1, len(frames)), 2), 'preview': preview,
                   'accepted_audit_failures': accepted, 'audit_bypassed': bypassed}
        log('render', 'complete', **summary)
        return summary
    except Exception as e:
        log('render', 'error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Render source-camera frames on GPUs, behind an audit gate')
    ap.add_argument('--run', required=True)
    ap.add_argument('--blend', required=True)
    ap.add_argument('--version', required=True)
    ap.add_argument('--audit', help='audit version that must have passed for this .blend (full renders)')
    ap.add_argument('--accept', nargs='*', default=[], help='audit checks whose failure is accepted, e.g. footprints')
    ap.add_argument('--bypassed', help='id of an audit bypass for this .blend in logs/bypasses.json (instead of --audit)')
    ap.add_argument('--preview', action='store_true', help=f'25 %% resolution, no gate; {PREVIEW_KEYFRAMES} keyframes per camera by default, '
                    'evenly spaced, first and last included (without the feature preview_keyframes: the first, middle '
                    'and last, 0/19/39 of 40)')
    ap.add_argument('--keyframes', type=int, help='with --preview: this many keyframes per camera instead, evenly spaced')
    ap.add_argument('--cameras', nargs='+')
    ap.add_argument('--indices', nargs='+', type=int)
    ap.add_argument('--gpus', default='helpers', help="'helpers' (default: free + busy GPUs with >= 8 GiB free), 'free', or a list such as 2,4")
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    require_project(a.run)
    gpus = [int(x) for x in a.gpus.split(',')] if a.gpus[0].isdigit() else a.gpus
    print(json.dumps(render(a.run, a.blend, a.version, a.audit, a.accept, a.preview, a.cameras, a.indices, gpus, a.resume,
                            bypassed=a.bypassed, keyframes=a.keyframes), indent=2))


if __name__ == '__main__':
    main()
