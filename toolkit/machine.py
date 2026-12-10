"""The machine config: where this machine keeps the data, the scene inputs, the projects, Blender, the Python
environments, the model checkpoints and caches, and Codex. One file the user fills once (config/machine.json, from
config/machine.example.json), read by the toolkit, the harness and the scene pre-processing alike.

    python -m toolkit.machine            # the values in use, and the file they come from
    python -m toolkit.machine --check    # also: which of the paths exist

Every key can be overridden by an environment variable, ASTRA_<KEY> (ASTRA_BLENDER, ASTRA_INPUTS_ROOT, ...); the
toolkit's older names still work (ASTRA_PY, ASTRA_OUTDOOR3D, ASTRA_SAM3_PYTHON). ASTRA_MACHINE names another config file.
Keys left out of the file take the defaults below, most of them derived from the roots. Standard library only: the
scene pre-processing and Blender's Python import it too.

Three keys are enough (config/machine.example.json): datasets_root, work_root (a large disk: inputs, projects,
workspaces, caches, Blender, Codex, SAM 3D's repo and checkpoints, each in its default folder below it) and envs_root
(the three conda environments, by their names). Any other key set in the file overrides its default.
"""
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
FILE = ROOT / 'config' / 'machine.json'
EXAMPLE = ROOT / 'config' / 'machine.example.json'

# key -> help; the required ones have no default
KEYS = {
    'work_root': 'a large disk for ARC3D\'s own files: every key below with a default under <work_root> takes it',
    'envs_root': 'the folder holding the three conda environments (arc3d_env, scene_inputs, sam3d-objects)',
    'datasets_root': 'the scenes\' data folders (nuScenes format); a scene in config/agent_trials.json names its folder '
                     'relative to it',
    'inputs_root': 'the scene inputs (SAM 3 masks, selected views, SAM 3D assets) as <stage>/<bucket>/<scene>: written '
                   'by the scene pre-processing, read by the toolkit',
    'projects_root': 'the agents\' projects (one folder per trial, on a large disk)',
    'workspaces_root': 'the agents\' working folders (the guide and skills of each trial)',
    'trials_root': 'the trials\' records (default: <projects_root>/arc3d_trials)',
    'cache': 'the toolkit\'s shared runtime cache (default: <projects_root>/arc3d_runs/_runtime_cache)',
    'blender': 'the Blender executable (5.2.1)',
    'toolkit_python': 'the toolkit environment\'s python (environment.yml)',
    'scene_inputs_python': 'the scene-inputs environment\'s python (SAM 3; the scene pre-processing and `astra segment`)',
    'sam3d_env': 'the SAM 3D Objects conda environment (its prefix)',
    'sam3d_checkpoints': 'the SAM 3D Objects checkpoints (the folder holding pipeline.yaml, or one above it)',
    'sam3d_repo': 'the SAM 3D Objects repository (optional; reported only)',
    'hf_home': 'the Hugging Face cache (SAM 3\'s weights under hub/)',
    'torch_home': 'the torch hub cache',
    'codex': 'the Codex binary the trials run (its version must be the pinned one, config/agent_trials.json)',
    'inputs_configs': 'optional: folder of outdoor3D bucket configs (<bucket>.yaml) for inputs whose stages another '
                      'bucket holds; none for inputs the scene pre-processing made',
    'inputs_repo': 'optional: the folder the agent is told never to write into (default: inputs_root)',
    'make_scene_inputs': 'optional: false when the inputs were made otherwise (outdoor3D\'s own): the launcher then only '
                         'reads them and never runs the scene pre-processing (default: true)',
    'off_limits': 'optional: more folders the guide puts off limits for the agent (a list)',
    'sandbox_ro': 'optional: the folders the trial sandbox mounts read-only for the tools (a list; default: the '
                  'environments, Blender, SAM 3D\'s checkpoints and repo)',
    'sandbox_rw': 'optional: the folders the trial sandbox mounts writable for the tools (a list; default: the model '
                  'caches)',
    'sandbox_data_roots': 'optional: the top folders the trial sandbox covers with a read-only tmpfs, so that only its '
                          'mounts exist there and a stray write fails (a list; default: the top folder of each root '
                          'above, e.g. /data, apart from system folders and the one holding HOME)',
}
# the defaults derived from the two roots: key -> (root, path below it); {codex} is the pinned Codex version
UNDER = {'inputs_root': ('work_root', 'inputs'), 'projects_root': ('work_root', 'projects'),
         'workspaces_root': ('work_root', 'workspaces'), 'blender': ('work_root', 'blender-5.2.1-linux-x64/blender'),
         'sam3d_repo': ('work_root', 'sam-3d-objects'), 'hf_home': ('work_root', 'cache/huggingface'),
         'torch_home': ('work_root', 'cache/torch'), 'codex': ('work_root', 'codex/{codex}/codex'),
         'toolkit_python': ('envs_root', 'arc3d_env/bin/python'),
         'scene_inputs_python': ('envs_root', 'scene_inputs/bin/python'), 'sam3d_env': ('envs_root', 'sam3d-objects')}
REQUIRED = ('datasets_root', 'work_root', 'envs_root')  # what config/machine.example.json asks for
OPTIONAL = {'work_root', 'envs_root', 'trials_root', 'cache', 'sam3d_repo', 'inputs_configs', 'inputs_repo',
            'make_scene_inputs', 'off_limits', 'sandbox_ro', 'sandbox_rw', 'sandbox_data_roots'}
LISTS = {'off_limits', 'sandbox_ro', 'sandbox_rw', 'sandbox_data_roots'}
# never covered by the sandbox's tmpfs (sandbox_data_roots): the system, and what the sandbox mounts itself
SYSTEM_TOPS = {'/', '/bin', '/boot', '/dev', '/etc', '/home', '/lib', '/lib32', '/lib64', '/libx32', '/opt', '/proc',
               '/root', '/run', '/sbin', '/snap', '/srv', '/sys', '/tmp', '/usr', '/var'}
ENV_ALIASES = {'toolkit_python': 'ASTRA_PY', 'inputs_root': 'ASTRA_OUTDOOR3D', 'scene_inputs_python': 'ASTRA_SAM3_PYTHON'}


class MachineConfigError(RuntimeError):
    pass


def _file():
    return pathlib.Path(os.environ.get('ASTRA_MACHINE') or FILE)


_cache = {}


def _values():
    path = _file()
    key = (str(path), path.stat().st_mtime_ns if path.is_file() else None)
    if key not in _cache:
        try:
            data = json.loads(path.read_text()) if path.is_file() else {}
        except ValueError as e:
            raise MachineConfigError(f'{path}: not valid JSON ({e})')
        unknown = sorted(k for k in data if k not in KEYS and not k.startswith('_'))
        if unknown:
            raise MachineConfigError(f'{path}: unknown keys {unknown}; known: {sorted(KEYS)}')
        _cache.clear()
        _cache[key] = data
    return _cache[key]


def _env(key):
    for var in (f'ASTRA_{key.upper()}', ENV_ALIASES.get(key)):
        if var and os.environ.get(var):
            return os.environ[var]
    return None


def codex_version():
    """The pinned Codex version (config/agent_trials.json)."""
    return json.loads((ROOT / 'config' / 'agent_trials.json').read_text())['codex']['version']


def data_roots():
    """The default sandbox_data_roots: the top folder of every root of this config (by its path and its target)."""
    home_top = '/' + pathlib.Path.home().resolve().parts[1] if len(pathlib.Path.home().resolve().parts) > 1 else '/'
    tops = set()
    for key in ('datasets_root', 'work_root', 'envs_root', 'inputs_root', 'projects_root', 'workspaces_root',
                'trials_root', 'cache'):
        try:
            value = get(key)
        except MachineConfigError:
            continue
        if value:
            p = pathlib.Path(value).expanduser().absolute()
            for q in (p, p.resolve()):
                if len(q.parts) > 1:
                    tops.add('/' + q.parts[1])
    return sorted(t for t in tops if t not in SYSTEM_TOPS and t != home_top)


def _default(key):
    if key in UNDER:
        root, below = UNDER[key]
        base = get(root)
        return str(pathlib.Path(base).expanduser() / below.format(codex=codex_version())) if base else None
    if key == 'sam3d_checkpoints':
        repo = get('sam3d_repo')
        return str(pathlib.Path(repo).expanduser() / 'checkpoints' / 'hf') if repo else None
    if key == 'sandbox_data_roots':
        return data_roots()
    if key == 'trials_root':
        return str(path('projects_root') / 'arc3d_trials')
    if key == 'cache':
        return str(path('projects_root') / 'arc3d_runs' / '_runtime_cache')
    if key == 'inputs_repo':
        return get('inputs_root')
    if key in LISTS:
        return None
    return None


def get(key, default=None):
    """A key's value: its environment variable, else the config file, else the derived default, else `default`. A
    required key found nowhere raises MachineConfigError naming the file to fill."""
    if key not in KEYS:
        raise KeyError(f'no machine config key {key!r}')
    value = _env(key)
    if value is not None:
        return json.loads(value) if key in LISTS and value.startswith('[') else value
    data = _values()
    if key in data and data[key] not in (None, ''):
        return data[key]
    value = _default(key)
    if value is not None:
        return value
    if default is not None or key in OPTIONAL:
        return default
    root = UNDER.get(key, ('work_root',) if key == 'sam3d_checkpoints' else (None,))[0]
    via = f' nor {root!r} to derive it from' if root else ''
    raise MachineConfigError(f'the machine config has no {key!r} ({KEYS[key]}){via}: copy {EXAMPLE.relative_to(ROOT)} '
                             f'to {FILE.relative_to(ROOT)} and fill it in, or set ASTRA_{key.upper()}')


def flag(key, default=True):
    """A yes/no key (true/false in the file; true, 1, yes or false, 0, no in its environment variable)."""
    value = get(key)
    if value is None:
        return default
    return value if isinstance(value, bool) else str(value).strip().lower() in ('true', '1', 'yes')


def path(key, default=None):
    value = get(key, default)
    return pathlib.Path(value).expanduser() if value is not None else None


def data_path(folder):
    """A data folder as config/agent_trials.json names it: relative to datasets_root, or absolute."""
    folder = pathlib.Path(folder).expanduser()
    return folder if folder.is_absolute() else path('datasets_root') / folder


def env_prefix(python):
    """A conda environment's prefix from its python (<prefix>/bin/python)."""
    return pathlib.Path(python).parents[1]


def toolkit_bin_on_path():
    """Put the toolkit environment's bin/ first on PATH (once), so the tools the toolkit runs by name (ffmpeg, ffprobe:
    toolkit/video.py) are the environment's own, also on a machine without them installed system-wide."""
    bin_dir = str(pathlib.Path(get('toolkit_python')).parent)
    parts = os.environ.get('PATH', '').split(os.pathsep)
    if bin_dir not in parts:
        os.environ['PATH'] = os.pathsep.join([bin_dir] + [p for p in parts if p])


def placeholders():
    """{placeholder: text} filled into the agent's guide and skills when the harness writes a workspace."""
    off = get('off_limits') or []
    return {'{{toolkit}}': str(ROOT), '{{projects_root}}': str(path('projects_root')),
            '{{workspaces_root}}': str(path('workspaces_root')), '{{datasets_root}}': str(path('datasets_root')),
            '{{inputs_root}}': str(path('inputs_root')), '{{inputs_repo}}': str(path('inputs_repo')),
            '{{sam3d_env}}': str(path('sam3d_env')), '{{off_limits}}': ''.join(f'`{p}`, ' for p in off)}


def fill(text):
    """The text with the machine's placeholders filled in."""
    if '{{' not in text:
        return text
    for k, v in placeholders().items():
        text = text.replace(k, v)
    return text


def summary(check=False):
    out = {'file': str(_file()), 'exists': _file().is_file()}
    for key in KEYS:
        try:
            value = get(key)
        except MachineConfigError as e:
            value = f'MISSING: {e}'
        out[key] = value
        if check and isinstance(value, str) and value.startswith('/'):
            out[key] = f'{value}  ({"ok" if os.path.exists(value) else "not found"})'
    return out


if __name__ == '__main__':
    print(json.dumps(summary('--check' in sys.argv), indent=1))
