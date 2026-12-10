"""The trial's agent inside a bubblewrap sandbox that mounts only what a trial needs. Used by
`harness/agent_trial.py --sandbox`.

Mounted (read-only unless marked rw): the system (/usr and its links, /etc, /opt, /sys, DNS, the GPUs' device nodes);
the toolkit; the scene's data folder; the scene inputs' image-stage folders for the scene (masks, cross-view groups,
SAM3D assets) and, for inputs that borrow stages, the bucket configs; the tools (the machine config's sandbox_ro: the
conda environments, Blender, SAM3D's code and checkpoints) and the model caches (sandbox_rw, rw); the trial's working
folder, HDD project root and runtime cache (rw); and a sandbox folder in the trial's records
(rw): the Codex home (only the login and the config, without the user's list of other folders: no earlier sessions,
memories or history), HOME, /tmp and the agent's last message. outdoor3D's own results inside the mounted folders (each
asset's placement.json, any placed_* folder) read as empty. Nothing else exists inside: other runs and trials, the
ground truth, ~/.codex and ~/.claude. The data disks (data_roots(): the machine config's sandbox_data_roots, by default
the top folder of each of its roots, e.g. /data) are a read-only tmpfs apart from the mounts, so a write anywhere else
there fails. The network is shared (Codex reaches the ChatGPT login); Codex's own sandbox stays on inside.
"""
import glob
import json
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import outdoor3d_inputs  # noqa: E402
from outdoor3d_inputs import machine  # noqa: E402

BWRAP = '/usr/bin/bwrap'
HOME = pathlib.Path.home()
CODEX_HOME = HOME / '.codex'
CODEX_COPIED = ('auth.json', 'config.toml', 'installation_id', 'models_cache.json', 'version.json')
SYSTEM_LINKS = {'/bin': 'usr/bin', '/sbin': 'usr/sbin', '/lib': 'usr/lib', '/lib32': 'usr/lib32', '/lib64': 'usr/lib64',
                '/libx32': 'usr/libx32'}
SYSTEM_RO = ['/usr', '/etc', '/opt', '/sys', '/run/systemd/resolve']


def data_roots():
    """The folders covered by a read-only tmpfs: only the mounts below them exist inside (machine config's
    sandbox_data_roots; by default the top folder of each of its roots, e.g. /data)."""
    return tuple(machine.get('sandbox_data_roots') or ())


def tools_ro():
    """The folders the tools run from, read-only: the machine config's sandbox_ro, else the environments of the
    toolkit, the scene inputs (SAM3, `astra segment`) and SAM3D, Blender's folder, SAM3D's checkpoints and repo; and the
    inputs' bucket configs when the inputs borrow stages."""
    ro = machine.get('sandbox_ro')
    if ro is None:
        ro = [str(machine.env_prefix(machine.get('toolkit_python'))), str(machine.env_prefix(machine.get('scene_inputs_python'))),
              str(machine.path('sam3d_env')), str(pathlib.Path(machine.get('blender')).resolve().parent),
              str(machine.path('sam3d_checkpoints'))] + ([machine.get('sam3d_repo')] if machine.get('sam3d_repo') else [])
    return list(ro) + ([str(outdoor3d_inputs.CONFIGS)] if outdoor3d_inputs.CONFIGS else [])


def tools_rw():
    """The model caches, writable: the machine config's sandbox_rw, else its hf_home and torch_home."""
    rw = machine.get('sandbox_rw')
    return list(rw) if rw is not None else [str(machine.path('hf_home')), str(machine.path('torch_home'))]


def home_links():
    """The symbolic links under HOME on the way to Blender and to the scene inputs, kept as on the host inside the
    sandbox (HOME is the trial's own there)."""
    out = []
    for p in (machine.get('blender'), str(outdoor3d_inputs.PROCESSED)):
        p = pathlib.Path(p)
        for q in [p, *p.parents]:
            if q != HOME and HOME in q.parents and q.is_symlink() and str(q) not in out:
                out.append(str(q))
    return out


def _real(p):
    return str(pathlib.Path(p).resolve())


def hidden_results(folder, empty):
    """outdoor3D's own results inside a mounted input folder, covered so they read as empty: each asset's placement.json
    (where outdoor3D placed it in the scene) and the placed_* folders."""
    out = []
    for d, subs, files in os.walk(folder):
        out += [('hide-dir', None, os.path.join(d, s)) for s in subs if s.startswith('placed_')]
        subs[:] = [s for s in subs if not s.startswith('placed_')]
        out += [('hide', str(empty), os.path.join(d, f)) for f in files if f == 'placement.json']
    return out


def mounts(workspace_home, project_root, cache, box, toolkit, dataset, scene_id, bucket, codex, extra_ro=()):
    """[(kind, source, destination)] in the order bwrap applies them: kind ro, rw, dev, link, tmpfs, remount-ro, or
    hide / hide-dir (covered by an empty file or folder).
    `extra_ro`: more read-only folders (a scripted stand-in's own code; never for a Codex trial)."""
    m = [('tmpfs', None, '/home'), ('rw', str(box / 'home'), str(HOME))] + [('tmpfs', None, d) for d in data_roots()]
    m += [('ro', p, p) for p in SYSTEM_RO if os.path.exists(p)]
    m += [('link', target, link) for link, target in SYSTEM_LINKS.items() if os.path.islink(link)]
    m += [('dev', p, p) for p in sorted(glob.glob('/dev/nvidia*')) if not os.path.isdir(p)]
    m += [('ro', p, p) for p in tools_ro() + [str(pathlib.Path(codex).parent)] if os.path.exists(p)]
    m += [('rw', p, p) for p in tools_rw() if os.path.exists(p)]
    m += [('ro', _real(toolkit), _real(toolkit)), ('ro', _real(dataset), str(dataset))]
    if _real(dataset) != str(dataset):
        m.append(('ro', _real(dataset), _real(dataset)))
    for stage, d in outdoor3d_inputs.scene_dirs(scene_id, bucket).items():
        if d.is_dir():
            m.append(('ro', _real(d), _real(d)))
            m += hidden_results(_real(d), pathlib.Path(box) / 'empty')
    m += [('ro', _real(p), str(p)) for p in extra_ro]
    m += [('rw', str(workspace_home), str(workspace_home)), ('rw', str(project_root), str(project_root)),
          ('rw', str(cache), str(cache)), ('rw', str(box), str(box)), ('rw', str(box / 'tmp'), '/tmp')]
    return m + [('remount-ro', None, d) for d in data_roots()]


def bwrap_args(m):
    args = [BWRAP, '--die-with-parent', '--proc', '/proc', '--dev', '/dev']
    for kind, src, dst in m:
        if kind == 'tmpfs':
            args += ['--tmpfs', dst]
        elif kind == 'remount-ro':
            args += ['--remount-ro', dst]
        elif kind == 'hide':
            args += ['--ro-bind', src, dst]
        elif kind == 'hide-dir':
            args += ['--tmpfs', dst]
        elif kind == 'link':  # system links (/bin -> usr/bin); the links under HOME are made in the sandbox folder
            args += ['--symlink', src, dst]
        elif kind == 'dev':
            args += ['--dev-bind', src, dst]
        else:
            args += ['--ro-bind' if kind == 'ro' else '--bind', src, dst]
    return args


def without_projects(toml):
    """A Codex config.toml without its [projects."<folder>"] tables (trust levels of the user's other folders)."""
    out, skipping = [], False
    for line in toml.splitlines(keepends=True):
        if line.startswith('['):
            skipping = line.startswith('[projects.')
        if not skipping:
            out.append(line)
    return ''.join(out)


def prepare_box(box, codex_home=CODEX_HOME):
    """The trial's sandbox folder: a Codex home with only the login and the config, and the agent's /tmp."""
    home = pathlib.Path(box) / 'codex_home'
    for d in ('tmp', 'home'):
        (pathlib.Path(box) / d).mkdir(parents=True, exist_ok=True)
    if not (pathlib.Path(box) / 'empty').exists():  # read-only once made (a resume prepares the box again)
        (pathlib.Path(box) / 'empty').write_bytes(b'')  # covers outdoor3D's placement results (hidden_results)
        os.chmod(pathlib.Path(box) / 'empty', 0o444)
    for link in home_links():  # as on the host: the links on the way to Blender and the scene inputs
        mirror = pathlib.Path(box) / 'home' / pathlib.Path(link).relative_to(HOME)
        if os.path.islink(link) and not os.path.lexists(mirror):
            mirror.parent.mkdir(parents=True, exist_ok=True)
            mirror.symlink_to(os.readlink(link))
    home.mkdir(parents=True, exist_ok=True)
    for name in CODEX_COPIED:
        if (pathlib.Path(codex_home) / name).is_file():
            shutil.copy2(pathlib.Path(codex_home) / name, home / name)
    if (home / 'config.toml').is_file():  # without the user's [projects."<folder>"] entries: other folders' names
        (home / 'config.toml').write_text(without_projects((home / 'config.toml').read_text()))
    if (home / 'auth.json').is_file():
        os.chmod(home / 'auth.json', 0o600)
    return home


def return_login(box, codex_home=CODEX_HOME):
    """Copy a login the sandboxed Codex refreshed back to the user's Codex home (a refresh token is used once). Returns
    whether it was copied."""
    new, old = pathlib.Path(box) / 'codex_home' / 'auth.json', pathlib.Path(codex_home) / 'auth.json'
    if not new.is_file() or (old.is_file() and new.read_bytes() == old.read_bytes()):
        return False
    try:
        fresh = json.loads(new.read_text()).get('last_refresh') or ''
        held = json.loads(old.read_text()).get('last_refresh') or '' if old.is_file() else ''
    except ValueError:
        return False
    if fresh <= held:
        return False
    shutil.copy2(old, old.with_name('auth.json.before_trial'))
    tmp = old.with_name(f'.auth.json.{os.getpid()}')  # whole or not at all: trials side by side may return at once
    shutil.copy2(new, tmp)
    os.chmod(tmp, 0o600)
    os.replace(tmp, old)
    return True


def drop_login(box):
    """Delete the trial's copy of the login once the trial ends (after return_login; a resume copies it in again)."""
    p = pathlib.Path(box) / 'codex_home' / 'auth.json'
    if p.exists():
        p.unlink()
    return not p.exists()


def wrap(cmd, m, cwd):
    """The command run inside the sandbox from `cwd` (the environment passes through: the launcher sets CODEX_HOME to
    the trial's and TMPDIR to /tmp)."""
    return bwrap_args(m) + ['--chdir', str(cwd), '--'] + list(cmd)


def probe(m, paths, cwd='/'):
    """{path: 'read' | 'missing' | 'denied'} as a process inside the sandbox sees it."""
    code = ('import os,sys,json\nr={}\nfor p in sys.argv[1:]:\n    try:\n        os.listdir(p) if os.path.isdir(p) else open(p,"rb").close()\n'
            '        r[p]="read"\n    except FileNotFoundError:\n        r[p]="missing"\n    except PermissionError:\n        r[p]="denied"\n'
            '    except OSError as e:\n        r[p]="error "+str(e.errno)\n'
            'print(json.dumps(r))')
    out = subprocess.run(bwrap_args(m) + ['--chdir', cwd, '--', '/usr/bin/python3', '-c', code, *map(str, paths)],
                         capture_output=True, text=True, timeout=60)
    if out.returncode:
        raise RuntimeError(f'sandbox probe failed: {out.stderr[-600:]}')
    return json.loads(out.stdout)
