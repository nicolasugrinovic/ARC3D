"""The build modules' runtime environment.

The build modules do `from hdd_runtime_environment import configure, log`.
Here PROJECT and the log path come from the launcher (toolkit/build.py) through ASTRA_RUN_DIR and ASTRA_LOG,
not from this file's location, so a shared Blender session can never redirect them to another project.
Log rows: time, stage, action, details.
"""
import datetime
import json
import os
import pathlib
import re
import sys

PROJECT = pathlib.Path(os.environ['ASTRA_RUN_DIR'])
_LOG = pathlib.Path(os.environ.get('ASTRA_LOG', str(PROJECT / 'logs' / 'main_logs.txt')))


def _marker():
    try:
        return json.loads((PROJECT / 'astra_project.json').read_text())
    except (OSError, ValueError):
        return {}


# The scene and project the build is for, from the project marker astra setup wrote; without a marker,
# scene-0103. Output names are <SCENE_ID>_<version>.blend / .glb.
SCENE_ID = _marker().get('scene_id', 'scene_0103')
SCENE_NAME = SCENE_ID.replace('_', '-') if re.fullmatch(r'scene_\d{4}', SCENE_ID) else SCENE_ID  # nuScenes scene-0230; SS3DM Town01_150
PROJECT_NAME = _marker().get('project_name', 'project')


def log(stage, action, **details):
    _LOG.parent.mkdir(parents=True, exist_ok=True)
    with _LOG.open('a') as f:
        f.write(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), stage=stage, action=action,
                                **details), default=str) + '\n')


def ground_model(project, world):
    """The scene's ground for a build module: toolkit.ground.Ground (the measured surface when ingest wrote one, feature
    measured_ground; else the plane). `world`: the spec's copy of world_v001.json, or the file's content."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from toolkit.ground import Ground
    return Ground.load(project, world)


def configure():
    """Shared library caches (toolkit.runtime) and a per-run temp folder."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from toolkit.runtime import configure_cache
    env = configure_cache()
    tmp = PROJECT / 'runtime' / 'tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(tmp)
    import tempfile
    tempfile.tempdir = str(tmp)
    return env
