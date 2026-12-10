"""setup: create a project's folder layout on the HDD, linked from the agent's working folder.

    python -m toolkit.setup --dataset <the scene's data folder>
                            [--workspace .] [--date YYYYMMDD] [--hdd-root <projects_root>]

Project name = the working folder's name; scene id = the dataset folder's name with '_' for '-'. Creates, never
overwriting:
    <hdd root>/<project name>/<scene id>_<date>/              the project (a real folder on the HDD)
        data -> <dataset>                                     checked: resolves, has v1.0-trainval/ and samples/
        scripts/ derived/ logs/ outputs/ checkpoints/ runtime/ cache/
        logs/main_logs.txt                                    first rows: layout and data-link target
        astra_project.json                                    the marker every other toolkit command requires
    <workspace>/<scene id>_<date> -> the project              directory symlink (nothing real on the SSD)
"""
import argparse
import datetime
import json
import pathlib
import re

from toolkit import machine
from toolkit.runtime import PROJECT_FILE, RunLog, write_new_json

HDD_ROOT = machine.path('projects_root')
FOLDERS = ['scripts', 'derived', 'logs', 'outputs', 'checkpoints', 'runtime', 'cache']
REQUIRED = ['v1.0-trainval', 'samples']
PRODUCER = 'toolkit.setup'


class SetupError(RuntimeError):
    pass


def setup(dataset, workspace='.', date=None, hdd_root=HDD_ROOT):
    """Create the layout. Returns {project, link, data_target, scene_id, folders}."""
    ws = pathlib.Path(workspace).resolve()
    data = pathlib.Path(dataset)
    target = data.resolve()
    missing = [r for r in REQUIRED if not (target / r).is_dir()]
    if not target.is_dir() or missing:
        raise SetupError(f'dataset {dataset} does not resolve to a nuScenes scene folder (missing: {missing or "the folder"})')
    scene_id = data.name.replace('-', '_')
    date = date or datetime.date.today().strftime('%Y%m%d')
    if not re.fullmatch(r'\d{8}', date):
        raise SetupError(f'date must be YYYYMMDD, got {date!r}')
    name = f'{scene_id}_{date}'
    project = pathlib.Path(hdd_root) / ws.name / name
    link = ws / name
    for p in (project, link):
        if p.exists() or p.is_symlink():
            raise SetupError(f'{p} exists; never overwrite (a project for {scene_id} was already set up today)')

    project.mkdir(parents=True)
    (project / 'data').symlink_to(target, target_is_directory=True)
    for f in FOLDERS:
        (project / f).mkdir()
    link.symlink_to(project, target_is_directory=True)
    write_new_json(project / PROJECT_FILE, {
        'producer': PRODUCER, 'project': str(project), 'project_name': ws.name, 'scene_id': scene_id,
        'workspace_link': str(link), 'data_target': str(target), 'folders': ['data'] + FOLDERS,
        'created': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'note': 'Toolkit commands refuse a project without this file. Written by astra setup; do not edit or copy.'})

    log = RunLog(project / 'logs' / 'main_logs.txt', PRODUCER)
    tree = {'data': f'-> {target}', **{f: 'folder' for f in FOLDERS}}
    log('setup', 'project_created', project=str(project), workspace_link=str(link), project_name=ws.name, scene_id=scene_id)
    log('setup', 'layout', structure=tree, data_link=str(project / 'data'), data_link_target=str(target),
        data_checked=REQUIRED)
    return {'project': str(project), 'link': str(link), 'data_target': str(target), 'scene_id': scene_id,
            'folders': ['data'] + FOLDERS}


def main():
    ap = argparse.ArgumentParser(description='Create the project folder layout on the HDD, linked from the working folder')
    ap.add_argument('--dataset', required=True, help='the scene folder the user gave you')
    ap.add_argument('--workspace', default='.', help='your working folder (default: the current folder)')
    ap.add_argument('--date', help='YYYYMMDD (default: today)')
    ap.add_argument('--hdd-root', default=str(HDD_ROOT))
    a = ap.parse_args()
    print(json.dumps(setup(a.dataset, a.workspace, a.date, a.hdd_root), indent=2))


if __name__ == '__main__':
    main()
