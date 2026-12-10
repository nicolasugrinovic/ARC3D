"""Preflight: is this machine ready for a trial? Checks everything a trial needs, in about a minute, before any token is
spent: the machine config, the sandbox (bubblewrap), the GPUs, Blender, Codex (version, its code-mode host, the
login), the three environments (every toolkit module imports, ffmpeg; SAM 3 and SAM 3D with CUDA), the weights and
the scenes' data.

    <envs_root>/arc3d_env/bin/python -m toolkit.preflight [--quick]

--quick skips the SAM 3 and SAM 3D environments (their torch imports take the most time). Prints one line per check
(ok / warn / FAIL, with what to do on a FAIL) and exits 1 if any check failed. Standard library only.
"""
import glob
import json
import os
import pathlib
import shutil
import subprocess
import sys

from toolkit import machine

ROOT = machine.ROOT
results = []


def report(status, name, detail):
    results.append(status)
    print(f'{status:5} {name}: {detail}', flush=True)


def run(cmd, timeout=300, **kw):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
        return r.returncode, (r.stdout + r.stderr).strip()
    except FileNotFoundError:
        return 127, f'{cmd[0]}: not found'
    except subprocess.TimeoutExpired:
        return 124, f'timed out after {timeout} s'


def last(text, n=200):
    lines = [l for l in text.splitlines() if l.strip()]
    return (lines[-1] if lines else '')[:n]


def value(key):
    try:
        return machine.get(key)
    except machine.MachineConfigError as e:
        report('FAIL', key, str(e))
        return None


def check_config():
    f = machine._file()
    if not f.is_file():
        report('FAIL', 'machine config', f'{f} missing: copy config/machine.example.json to it and fill in the three keys')
        return False
    try:
        machine._values()
    except machine.MachineConfigError as e:
        report('FAIL', 'machine config', str(e))
        return False
    missing = [k for k in machine.KEYS if k not in machine.OPTIONAL and value(k) is None]
    if missing:
        return False
    ds = machine.path('datasets_root')
    report('ok' if ds.is_dir() else 'FAIL', 'datasets_root', f'{ds}' + ('' if ds.is_dir() else ': not found'))
    for key in ('projects_root', 'workspaces_root', 'inputs_root'):
        p = machine.path(key)
        top = next((q for q in [p, *p.parents] if q.exists()), None)
        if top is None or not os.access(top, os.W_OK):
            report('FAIL', key, f'{p}: cannot be created ({top} not writable)')
        else:
            report('ok', key, f'{p}' + ('' if p.exists() else ' (made on first use)'))
    report('ok', 'sandbox_data_roots', f'{machine.get("sandbox_data_roots")} (read-only inside the sandbox, but for its mounts)')
    return ds.is_dir()


def check_system():
    bwrap = shutil.which('bwrap') or '/usr/bin/bwrap'
    code, out = run([bwrap, '--ro-bind', '/', '/', '--unshare-user', 'true'], timeout=30)
    if code == 0:
        report('ok', 'bubblewrap', f'{bwrap} makes user namespaces')
    elif code == 127:
        report('FAIL', 'bubblewrap', 'not installed: sudo apt install bubblewrap')
    else:
        report('FAIL', 'bubblewrap', f'{last(out)}: on Ubuntu 24.04+ allow bwrap user namespaces with an AppArmor '
                                     f'profile (README, Requirements)')
    code, out = run(['nvidia-smi', '-L'], timeout=60)
    gpus = [l for l in out.splitlines() if l.startswith('GPU ')]
    report('ok' if code == 0 and gpus else 'FAIL', 'GPUs',
           f'{len(gpus)}: {gpus[0].split("(")[0].strip()}' if gpus else f'nvidia-smi: {last(out)}')
    confs = [p for p in (pathlib.Path.home() / '.pip/pip.conf', pathlib.Path.home() / '.config/pip/pip.conf',
                         pathlib.Path('/etc/pip.conf')) if p.is_file() and 'pypi.ngc.nvidia.com' in p.read_text()]
    if confs:
        report('warn', 'pip config', f'{", ".join(map(str, confs))} send pip to pypi.ngc.nvidia.com, which no longer '
                                     f'exists (written by nvidia-pyindex): remove those lines')


def check_blender():
    b = value('blender')
    if b is None:
        return
    code, out = run([b, '--version'], timeout=120)
    ok = code == 0 and 'Blender 5.2.1' in out
    report('ok' if ok else 'FAIL', 'Blender', (out.splitlines()[0] if ok else f'{b}: {last(out) or code}; '
                                               'need Blender 5.2.1 (README, Install step 6)'))


def check_codex():
    c = value('codex')
    if c is None:
        return
    want = machine.codex_version()
    code, out = run([c, '--version'], timeout=60)
    if code or want not in out:
        report('FAIL', 'Codex', f'{c}: {last(out) or code}; need {want}: README, Install step 7')
        return
    report('ok', 'Codex', f'{c} ({out.split()[-1]})')
    host = pathlib.Path(c).parent / 'codex-code-mode-host'
    report('ok' if os.access(host, os.X_OK) else 'FAIL', 'Codex code-mode host',
           f'{host}' + ('' if os.access(host, os.X_OK) else ': missing, every tool call would fail; '
                        'scripts/install_codex.sh installs it'))
    code, out = run([c, 'login', 'status'], timeout=60)
    report('ok' if code == 0 else 'FAIL', 'Codex login', last(out) if code == 0 else f'{last(out)}: run {c} login')


def env_check(name, python, code, timeout=600):
    if python is None:
        return
    if not pathlib.Path(python).is_file():
        report('FAIL', name, f'{python}: not found (README, Install steps 2, 3 and 5)')
        return
    try:
        r = subprocess.run([str(python), '-c', code], capture_output=True, text=True, timeout=timeout, cwd=ROOT,
                           env=dict(os.environ, PYTHONPATH=str(ROOT), LIDRA_SKIP_INIT='true', PYTHONDONTWRITEBYTECODE='1'))
        rc, out = r.returncode, (r.stdout if r.returncode == 0 else r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        rc, out = 124, f'timed out after {timeout} s'
    report('ok' if rc == 0 else 'FAIL', name, last(out, 300))


TOOLKIT_IMPORTS = '''
import importlib, pathlib, sys
bad = []
names = sorted(f.stem for f in pathlib.Path("toolkit").glob("*.py") if not f.stem.startswith("blender_") and f.stem != "__init__")
for n in names:
    try:
        importlib.import_module("toolkit." + n)
    except BaseException as e:
        bad.append(f"{n} ({type(e).__name__}: {e})")
print(f"Python {sys.version.split()[0]}, {len(names) - len(bad)} of {len(names)} toolkit modules import" + ("; failing: " + "; ".join(bad) if bad else ""))
sys.exit(1 if bad else 0)
'''
TORCH = '''
import torch
assert torch.cuda.is_available(), f"torch {torch.__version__}: no CUDA"
print("torch", torch.__version__, "with CUDA,", torch.cuda.device_count(), "GPUs;", "{what} import")
'''


def check_envs(quick):
    py = value('toolkit_python')
    env_check('toolkit env', py, TOOLKIT_IMPORTS)
    if py and pathlib.Path(py).is_file():
        for tool in ('ffmpeg', 'ffprobe'):
            exe = pathlib.Path(py).parent / tool
            code, out = run([str(exe), '-version'], timeout=60)
            report('ok' if code == 0 else 'FAIL', tool, f'{exe}: ' + (out.splitlines()[0] if code == 0 else
                                                                       f'{last(out)} (environment.yml installs it)'))
    if quick:
        report('ok', 'SAM 3 / SAM 3D envs', 'skipped (--quick)')
        return
    env_check('scene_inputs env (SAM 3)', value('scene_inputs_python'), 'import sam3\n' + TORCH.replace('{what}', 'sam3'))
    sam3d = value('sam3d_env')
    if sam3d:
        env_check('sam3d env (SAM 3D)', str(pathlib.Path(sam3d) / 'bin' / 'python'),
                  'import pytorch3d, kaolin, gsplat\n' + TORCH.replace('{what}', 'pytorch3d, kaolin, gsplat'))


def check_weights():
    hf = value('hf_home')
    if hf:
        found = glob.glob(str(pathlib.Path(hf) / 'hub/models--facebook--sam3/snapshots/*/sam3.pt'))
        report('ok' if found else 'FAIL', 'SAM 3 weights',
               found[0] if found else f'no sam3.pt under {hf}/hub: README, Install step 4')
    ck = value('sam3d_checkpoints')
    if ck:
        ck = pathlib.Path(ck)
        yaml = next((p for p in (ck / 'pipeline.yaml', *ck.glob('*/pipeline.yaml')) if p.is_file()), None)
        if yaml is None:
            report('FAIL', 'SAM 3D weights', f'no pipeline.yaml in {ck}: README, Install step 5 (--checkpoints)')
            return
        empty = [p.name for p in yaml.parent.glob('*.ckpt') if p.stat().st_size == 0]
        size = sum(p.stat().st_size for p in yaml.parent.iterdir() if p.is_file()) / 1e9
        report('FAIL' if empty or size < 10 else 'ok', 'SAM 3D weights',
               f'{yaml.parent} ({size:.1f} GB)' + (f'; empty: {empty}, download again' if empty else '')
               + ('; expected ~13 GB, download again' if size < 10 else ''))


def check_scenes():
    cfg = json.loads((ROOT / 'config' / 'agent_trials.json').read_text())
    ready, missing = [], []
    for name, sc in cfg['scenes'].items():
        (ready if machine.data_path(sc['dataset']).is_dir() else missing).append(name)
    default = cfg.get('scene')
    if not ready:
        report('FAIL', 'scenes', f'no scene\'s data under {machine.get("datasets_root")}: README, Prepare a scene')
    else:
        report('ok' if default in ready else 'warn', 'scenes',
               f'data for {len(ready)} of {len(cfg["scenes"])}: {", ".join(ready)}'
               + ('' if default in ready else f' (not the default {default}: pass --scene)'))


def main():
    quick = '--quick' in sys.argv[1:]
    print(f'preflight: {ROOT}, machine config {machine._file()}', flush=True)
    if check_config():
        check_scenes()
    check_system()
    check_blender()
    check_codex()
    check_envs(quick)
    check_weights()
    failed = results.count('FAIL')
    print(f'\n{"READY" if not failed else "NOT READY"}: {results.count("ok")} ok, {results.count("warn")} warn, '
          f'{failed} failed', flush=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
