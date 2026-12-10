"""The scene inputs for a trial's scene (outdoor3D's processed_data layout): which bucket holds each image stage, and
where. A scene names the bucket its inputs are read through (`outdoor3d` in config/agent_trials.json, default
data_01). The inputs the scene pre-processing makes (harness/scene_inputs/run.py) hold every stage in that bucket; inputs
made by outdoor3D itself may borrow a stage from another bucket, named in its bucket config (the machine config's
inputs_configs), as outdoor3D reads it: ss3dm_01 takes its masks (`ma_support.seg_from`) and its assets
(`data_proc.assets_from`) from ss3dm_00. The toolkit has the same rule in toolkit.runtime; this copy serves the harness
(workspace, sandbox).
"""
import json
import pathlib
import re
import sys

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))  # the checkout, for the machine config
from toolkit import machine  # noqa: E402

PROCESSED = machine.path('inputs_root')
CONFIGS = machine.path('inputs_configs')  # None: every stage in the scene's own bucket
DEFAULT_BUCKET = 'data_01'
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


def buckets(bucket=DEFAULT_BUCKET):
    """{stage: the bucket outdoor3D keeps that stage of `bucket` in}."""
    if CONFIGS is None:
        return {stage: bucket for stage in BORROWED}
    return {stage: _config_value(CONFIGS / f'{bucket}.yaml', *where) or bucket for stage, where in BORROWED.items()}


def scene_name(scene_id):
    """outdoor3D's folder name for a scene id: scene-0230 for scene_0230; an SS3DM id (Town01_150) is its own."""
    return scene_id.replace('_', '-') if re.fullmatch(r'scene_\d{4}', scene_id) else scene_id


def scene_dirs(scene_id, bucket=DEFAULT_BUCKET):
    """{stage: outdoor3D's folder of that stage for the scene}."""
    return {stage: PROCESSED / stage / b / scene_name(scene_id) for stage, b in buckets(bucket).items()}


def project_bucket(project):
    """The bucket a project's inputs are read through, from its dataset: ss3dm_01 for an SS3DM sequence (its log names
    the CARLA vehicle), kitti360_01 for a KITTI-360 clip (its log names the KITTI-360 vehicle),
    else data_01."""
    try:
        logs = json.loads((pathlib.Path(project) / 'data' / 'v1.0-trainval' / 'log.json').read_text())
    except (OSError, ValueError):
        return DEFAULT_BUCKET
    vehicles = {log.get('vehicle') for log in logs}
    return 'ss3dm_01' if 'carla' in vehicles else 'kitti360_01' if 'kitti360' in vehicles else DEFAULT_BUCKET
