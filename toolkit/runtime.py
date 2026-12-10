"""Runtime helpers shared by all toolkit tools: logging and cache locations.

The log path is passed in (no module-level project path, so a shared live Blender cannot redirect it), and caches
go to one shared folder for all runs (ASTRA_CACHE) instead of a cache per run.
"""
import datetime
import json
import os
import pathlib
import re

from toolkit import machine

_CACHE_VARS = {'XDG_CACHE_HOME': 'xdg', 'PYTHONPYCACHEPREFIX': 'pycache', 'MPLCONFIGDIR': 'matplotlib',
               'HF_HOME': 'huggingface', 'TORCH_HOME': 'torch', 'CUDA_CACHE_PATH': 'cuda', 'NUMBA_CACHE_DIR': 'numba'}


def configure_cache(root=None):
    """Point library caches at the shared cache folder (on the HDD). Returns the environment."""
    root = pathlib.Path(root or machine.get('cache'))  # ASTRA_CACHE (a trial's cache) overrides it
    for var, sub in _CACHE_VARS.items():
        (root / sub).mkdir(parents=True, exist_ok=True)
        os.environ[var] = str(root / sub)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    return os.environ.copy()


class RunLog:
    """Append-only JSONL log. Every row carries time, stage, action and the producing tool."""

    def __init__(self, path, producer):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.producer = producer

    def __call__(self, stage, action, **details):
        row = dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), stage=stage, action=action,
                   producer=self.producer, **details)
        with self.path.open('a') as f:
            f.write(json.dumps(row, default=str) + '\n')


HARNESS_FILE = '.astra_harness.json'  # a trial's feature list, written by the harness (agent/new_workspace.py)


def feature_enabled(name, run=None):
    """Whether a switchable toolkit feature is on. Inside a harness trial, the feature list in .astra_harness.json (in the
    project root, the folder holding the project, or in the working folder) decides; outside trials every feature is on."""
    for d in ([pathlib.Path(run).resolve().parent] if run else []) + [pathlib.Path.cwd()]:
        f = d / HARNESS_FILE
        if f.is_file():
            try:
                return name in json.loads(f.read_text()).get('features', [])
            except (ValueError, AttributeError):
                return False  # an unreadable list switches features off rather than leaking them into a trial
    return True


UNACCEPTABLE = {'contact': 'strict_contact',  # audit checks that cannot be accepted, and the feature that says so
                'vehicle_fronts': 'vehicle_fronts'}  # every front checked


def round_limit(run=None):
    """The most audited builds a trial allows (`max_rounds` in .astra_harness.json, found
    as feature_enabled finds it); None outside trials or without one."""
    for d in ([pathlib.Path(run).resolve().parent] if run else []) + [pathlib.Path.cwd()]:
        f = d / HARNESS_FILE
        if f.is_file():
            try:
                n = json.loads(f.read_text()).get('max_rounds')
            except (ValueError, AttributeError):
                return None
            return int(n) if n else None
    return None


def audited_rounds(run):
    """The rounds of the build-audit-fix loop so far: one per .blend audited (its latest audit), in the order the builds
    were made (the .blend's time the audit recorded), as [{'audit': tag, 'blend': path, 'passed': bool}]."""
    val = pathlib.Path(run) / 'outputs' / 'validation'
    by_blend = {}
    for p in val.glob('audit_*.json'):
        try:
            rep = json.loads(p.read_text())
        except ValueError:
            continue
        if not isinstance(rep, dict) or 'results' not in rep or not rep.get('blend'):
            continue
        key = (rep.get('blend_mtime_ns') or 0, p.stat().st_mtime_ns)  # a re-audit of the same .blend: the newer one
        if rep['blend'] not in by_blend or key > by_blend[rep['blend']][0]:
            by_blend[rep['blend']] = (key, {'audit': p.stem[len('audit_'):], 'blend': rep['blend'], 'passed': bool(rep.get('passed'))})
    return [r for _, r in sorted(by_blend.values(), key=lambda x: x[0])]


def at_round_limit(run):
    """When the trial's round limit is reached: {'limit', 'rounds', 'last': the last round}; else None. Its last audited
    build is then rendered and delivered with that audit's failures accepted."""
    limit = round_limit(run)
    if not limit:
        return None
    rounds = audited_rounds(run)
    return {'limit': limit, 'rounds': len(rounds), 'last': rounds[-1]} if len(rounds) >= limit else None


def refused_accepts(accept, run=None):
    """The --accept entries this trial's toolkit version refuses (contact must be fixed, not accepted)."""
    return [a for a in accept if a in UNACCEPTABLE and feature_enabled(UNACCEPTABLE[a], run)]


PROJECT_FILE = 'astra_project.json'


def scene_id(run_dir):
    """The project's scene id (`scene_0230`) from astra_project.json; without a marker, scene_0103.
    Output names are <scene id>_<version>.blend and .glb."""
    try:
        return json.loads((pathlib.Path(run_dir) / PROJECT_FILE).read_text()).get('scene_id', 'scene_0103')
    except (OSError, ValueError):
        return 'scene_0103'


def dataset_kind(path):
    """'ss3dm' for an SS3DM sequence converted to nuScenes tables (its log names the CARLA vehicle), 'kitti360' for a
    KITTI-360 clip converted to them (its log names the KITTI-360 vehicle), else 'nuscenes'.
    `path`: a project (its data/ link) or a dataset folder."""
    tables = pathlib.Path(path) / 'data' / 'v1.0-trainval'
    if not tables.is_dir():
        tables = pathlib.Path(path) / 'v1.0-trainval'
    try:
        logs = json.loads((tables / 'log.json').read_text())
    except (OSError, ValueError):
        return 'nuscenes'
    vehicles = {l.get('vehicle') for l in logs}
    return 'ss3dm' if 'carla' in vehicles else 'kitti360' if 'kitti360' in vehicles else 'nuscenes'


def scene_name(run_dir):
    """The scene's name in the dataset and in outdoor3D's folders: scene-0230 for the scene id scene_0230; an SS3DM id
    (Town01_150) is its own name."""
    sid = scene_id(run_dir)
    return sid.replace('_', '-') if re.fullmatch(r'scene_\d{4}', sid) else sid


# the scene inputs (masks, cross-view groups, SAM3D assets) in outdoor3D's layout, read and never written: the machine
# config's inputs_root (ASTRA_OUTDOOR3D overrides it), and outdoor3D's bucket configs for inputs whose stages another
# bucket holds (inputs_configs; none for inputs the scene pre-processing made)
OUTDOOR3D = machine.path('inputs_root')
OUTDOOR3D_CONFIGS = machine.path('inputs_configs')
# the bucket each dataset's inputs are read through
OUTDOOR3D_BUCKETS = {'nuscenes': 'data_01', 'ss3dm': 'ss3dm_01', 'kitti360': 'kitti360_01'}
# outdoor3D stage -> (section, key) of a bucket's config naming the bucket it takes that stage from
BORROWED = {'01_image_seg': ('ma_support', 'seg_from'), '02_cross_view': ('ma_support', 'seg_from'),
            '02_cross_view_selected': ('ma_support', 'seg_from'), '02_segmentation_selected': ('ma_support', 'seg_from'),
            '03_assets': ('data_proc', 'assets_from')}


def _config_value(path, section, key):
    """`section: {key: value}` from one of outdoor3D's flat YAML configs (two levels, scalar values), or None."""
    try:
        text = pathlib.Path(path).read_text()
    except OSError:
        return None
    block = re.search(rf'^{section}:[^\n]*\n((?:[ \t]+[^\n]*\n?|[ \t]*\n)*)', text, re.M)
    value = re.search(rf'^[ \t]+{key}:[ \t]*([\w.-]+)', block.group(1), re.M) if block else None
    return value.group(1) if value else None


def outdoor3d_bucket(stage, bucket):
    """The bucket outdoor3D keeps `stage` of `bucket` in: the one its config borrows the stage from, or itself
    (ss3dm_01 takes its masks and assets from ss3dm_00)."""
    section, key = BORROWED[stage]
    if OUTDOOR3D_CONFIGS is None:
        return bucket
    return _config_value(OUTDOOR3D_CONFIGS / f'{bucket}.yaml', section, key) or bucket


def outdoor3d_dir(run_dir, stage):
    """outdoor3D's `stage` folder for the project's scene (e.g. 01_image_seg/data_01/scene-0230)."""
    bucket = OUTDOOR3D_BUCKETS[dataset_kind(run_dir)]
    return OUTDOOR3D / stage / outdoor3d_bucket(stage, bucket) / scene_name(run_dir)


def frame_number(frame):
    """A camera frame's keyframe number in the source sequence, which names outdoor3D's masks (`<number>_<object>`):
    its index, unless ingest thinned the drive (SS3DM), which keeps it as source_index."""
    return frame.get('source_index', frame['index'])


CAMERA_SPECS = 'derived/cameras/camera_specs_v001.json'  # the cameras with photos: what the photo tools read
CAMERA_RIG = 'derived/cameras/camera_rig_v001.json'  # every camera, when some have no photos (toolkit.ingest)


def camera_rig(run_dir):
    """The camera specs of every camera the scene replays from (the build, the full render, the videos, the GLB, the
    delivery): the rig file when some cameras have no photos, else the camera specs."""
    run = pathlib.Path(run_dir)
    return json.loads((run / (CAMERA_RIG if (run / CAMERA_RIG).is_file() else CAMERA_SPECS)).read_text())


def review_frames(n):
    """First, middle and last of a drive of n keyframes (0, 19, 39 for nuScenes' 40)."""
    return [0, max(0, n // 2 - 1), n - 1]


def quarter_frames(n):
    """Five keyframes a quarter of the drive apart, first and last included (0, 10, 20, 30, 39 for 40)."""
    return sorted({0, n // 4, n // 2, 3 * n // 4, n - 1})


PREVIEW_KEYFRAMES = 10  # keyframes per camera in a preview (feature preview_keyframes)


def spread_frames(n, k):
    """k keyframes of a drive of n, evenly spaced, first and last included (0, 4, 9, 13, 17, 22, 26, 30, 35, 39 for 10 of
    40); all n when k >= n."""
    k = max(1, min(int(k), n))
    return [0] if k == 1 else sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


class NotAProjectError(SystemExit):
    pass


def require_project(run_dir):
    """Every toolkit command run from the command line (astra <cmd>) works only on a project made by `astra setup`.

    Checks <run>/astra_project.json: written by toolkit.setup, for this very folder, with its data link in place. A layout
    built by hand, or a marker copied from another project, is refused with a message that says what to do."""
    run = pathlib.Path(run_dir).resolve()
    f = run / PROJECT_FILE
    hint = 'Run `astra setup --dataset <data folder>` from your working folder; do not create the project layout by hand.'
    try:
        m = json.loads(f.read_text())
    except (OSError, ValueError):
        raise NotAProjectError(f'{run} is not a project made by astra setup (no readable {PROJECT_FILE}). {hint}')
    if m.get('producer') != 'toolkit.setup' or pathlib.Path(m.get('project', '')).resolve() != run:
        raise NotAProjectError(f'{f} was not written by astra setup for this folder. {hint}')
    data = run / 'data'
    if not data.is_symlink() or str(data.resolve()) != m.get('data_target'):
        raise NotAProjectError(f'{data} is not the data link astra setup made ({m.get("data_target")}). {hint}')
    return m


def write_new_json(path, obj):
    """Write JSON to a new file; never overwrite."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, indent=2)


NO_GPU_HINT = ('No GPU is visible here: this command needs the NVIDIA driver. If you run inside a sandbox that hides '
               'it, run this toolkit command outside the sandbox (escalated permissions).')


class NoGPUError(RuntimeError):
    pass


def gpu_status(min_free_gib=8.0, busy_util=10):
    """GPUs by role, from nvidia-smi.

    free:    utilisation below busy_util % and at least min_free_gib of free VRAM (main render work)
    helpers: busy (other jobs) but still at least min_free_gib of free VRAM (smaller tasks; slower)
    Returns {'free': [...], 'helpers': [...], 'all': [{index, free_gib, util}, ...]}.
    With ASTRA_GPUS set (comma-separated indices), only those GPUs are considered: trials run side by side each keep to
    their own.
    """
    import subprocess
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise NoGPUError(f'nvidia-smi failed ({type(e).__name__}). {NO_GPU_HINT}') from None
    if r.returncode != 0:
        raise NoGPUError(f'nvidia-smi: {(r.stdout + r.stderr).strip()[:200]}. {NO_GPU_HINT}')
    rows = []
    for line in r.stdout.strip().splitlines():
        i, total, used, util = [x.strip() for x in line.split(',')]
        rows.append({'index': int(i), 'free_gib': round((float(total) - float(used)) / 1024, 1), 'util': float(util)})
    pinned = os.environ.get('ASTRA_GPUS', '').strip()
    if pinned:
        keep = {int(x) for x in pinned.split(',') if x.strip()}
        rows = [r for r in rows if r['index'] in keep]
    ok = [r for r in rows if r['free_gib'] >= min_free_gib]
    return {'free': [r['index'] for r in ok if r['util'] < busy_util],
            'helpers': [r['index'] for r in ok if r['util'] >= busy_util], 'all': rows}
