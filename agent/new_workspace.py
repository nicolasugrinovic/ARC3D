"""Create an agent's working folder: AGENTS.md (the guide) and the project skills, plus the empty HDD project root.

    python agent/new_workspace.py <project name>

Creates, never overwriting:
    <workspaces_root>/<name>/<name>/AGENTS.md         the guide for a harness version, with a marker line
    <workspaces_root>/<name>/<name>/.agents/skills/   copy of agent/skills/
    <projects_root>/<name>/                           empty; the agent creates <scene id>_<date>/ in it
    .astra_harness.json in both folders               the trial's feature list, for the toolkit's switchable features
                                                      (toolkit.runtime.feature_enabled)
(the roots from the machine config, toolkit/machine.py)

The working folder sits in a folder of its own (<name>/<name>), so its parent holds nothing else: an agent otherwise
opens every sibling folder of the working folder's parent. The inner folder keeps the trial's name, so `astra setup`
names the HDD project after it.

Codex reads AGENTS.md from its working folder at start, so the user's prompt can be one line. The copy carries a marker
(`astra-guide sha256:<first 16 hex>`) so a trial can check from the transcript that this exact guide was loaded. Edit the
guide, never the copy. Codex truncates AGENTS.md beyond 32 KiB (project_doc_max_bytes), so a longer guide is refused.

Harness versions (config/harness_versions.json): a version is a list of features, each a piece of guide text in
agent/features/<name>.md that goes in place of its `<!-- slot:<name> -->` line in the guide; slots without a feature
vanish. The feature with a `guide` (guide_split) makes the guide a small core (agent/<guide>) and brings stage skills
(its `skills`) whose SKILL.md files hold slots too; a feature goes to its `split_slot` when it has one, else to its `slot`.
    python agent/new_workspace.py <name> [--harness 2] [--with F ...] [--without F ...] [--scene scene-0230]

The guide and the skills name scene-0103 in their examples and input paths; for another scene (--scene) every
`scene-0103` / `scene_0103` in AGENTS.md and in the skills' text files becomes that scene, so scene-0103's copies are
the files as they are. A scene is a nuScenes scene (scene-0230), an SS3DM sequence (Town01_150) or a KITTI-360 clip
(kitti360_0009_02890_02996). The skills also name outdoor3D's bucket `data_01` in their input paths; with `outdoor3d`
({stage: bucket}, harness/outdoor3d_inputs.py) each stage's path names the bucket that holds it for the scene (Town01_150: ss3dm_00, through ss3dm_01).
The guide and the skills name this machine's folders by placeholders ({{toolkit}}, {{projects_root}}, ...), filled from
the machine config when the workspace is written (toolkit.machine.fill); {{toolkit}} is this checkout.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys

AGENT = pathlib.Path(__file__).resolve().parent
FEATURES = AGENT / 'features'
VERSIONS = AGENT.parent / 'config' / 'harness_versions.json'
SLOT = re.compile(r'^<!-- slot:([\w-]+) -->\n', re.M)
sys.path.append(str(AGENT.parent))  # the checkout, for the machine config
from toolkit import machine  # noqa: E402

HOME_ROOT = machine.path('workspaces_root')
HDD_ROOT = machine.path('projects_root')
MAX_AGENTS_BYTES = 32 * 1024
SCENE = 'scene-0103'  # the scene the guide's and skills' examples name
SCENE_NAMES = re.compile(r'scene-\d{4}|Town\d{2}_\d+|kitti360_\d{4}_\d{5}_\d{5}')  # nuScenes scenes, SS3DM and KITTI-360 clips
BUCKET = 'data_01'  # outdoor3D's bucket the skills' input paths name


def for_scene(text, scene=SCENE):
    """The text with scene-0103 (and scene_0103) replaced by `scene`."""
    return text.replace(SCENE, scene).replace(SCENE.replace('-', '_'), scene.replace('-', '_'))


def resolve(version=None, with_=(), without=()):
    """(version, features): a harness version's features plus `with_` minus `without`, in the config's order."""
    cfg = json.loads(VERSIONS.read_text())
    version = str(version or cfg['default'])
    if version not in cfg['versions']:
        raise ValueError(f'no harness version {version!r}; known: {sorted(cfg["versions"])}')
    unknown = [f for f in [*with_, *without] if f not in cfg['features']]
    if unknown:
        raise ValueError(f'unknown features {unknown}; known: {list(cfg["features"])}')
    chosen = (set(cfg['versions'][version]['features']) | set(with_)) - set(without)
    return version, [f for f in cfg['features'] if f in chosen]


def _layout(cfg, features, root):
    """(guide file, {skill name: SKILL.md path} of the split skills, slot of each feature) for these features."""
    split = [f for f in features if cfg['features'][f].get('guide')]
    if not split:
        raise ValueError('the guide needs guide_split (the core guide and its stage skills)')
    guide = root / 'agent' / cfg['features'][split[0]]['guide']
    skills = {s: root / 'agent' / 'skills' / s / 'SKILL.md' for f in split for s in cfg['features'][f].get('skills', [])}
    slot = {f: (cfg['features'][f].get('split_slot') if split else None) or cfg['features'][f].get('slot') for f in features}
    return guide, skills, slot


def _fill(text, features, cfg, slot, root):
    return SLOT.sub(lambda m: ''.join((root / 'agent' / 'features' / f'{f}.md').read_text() for f in cfg['features']
                                      if f in features and slot.get(f) == m.group(1)), text)


def _assemble_all(features):
    """(the guide text, {skill name: SKILL.md text}) with every feature's text in its slot and its `replace` rewrites
    applied where the old text is (exactly once over the guide and the split skills)."""
    root = AGENT.parent
    cfg = json.loads((root / 'config' / 'harness_versions.json').read_text())
    path, skills, slot = _layout(cfg, features, root)
    texts = {None: path.read_text(), **{s: p.read_text() for s, p in skills.items()}}
    slots = [s for x in texts.values() for s in SLOT.findall(x)]
    missing = [f for f in features if slot[f] and slot[f] not in slots]
    if missing:
        raise ValueError(f'features {missing} name slots that are not in the guide')
    texts = {k: _fill(x, features, cfg, slot, root) for k, x in texts.items()}
    for f in cfg['features']:
        for old, new in cfg['features'][f].get('replace', []) if f in features else []:
            where = [k for k, x in texts.items() if old in x]
            if len(where) != 1 or texts[where[0]].count(old) != 1:
                raise ValueError(f'feature {f} replaces {old[:50]!r}, found {sum(x.count(old) for x in texts.values())} times in the guide')
            texts[where[0]] = texts[where[0]].replace(old, new)
    return texts.pop(None), texts


def skill_texts(features=()):
    """{skill name: SKILL.md text with its slots filled} of the split skills these features bring."""
    return _assemble_all(features)[1]


def assemble(features=()):
    """The core guide with each feature's text in place of its slot line; slots without a feature vanish. A feature may
    also carry `replace` [[old, new], ...]: guide text it changes (each old text must occur exactly once). skill_texts
    gives the stage skills."""
    return _assemble_all(features)[0]


def for_outdoor3d(text, outdoor3d=None):
    """The text with each outdoor3D stage path's bucket (`03_assets/data_01/`) the one `outdoor3d` gives for that stage,
    and the default bucket of the skills' scripts the masks' (unchanged without `outdoor3d`)."""
    if not outdoor3d or set(outdoor3d.values()) == {BUCKET}:
        return text
    text = re.sub(r'\b(01_image_seg|02_cross_view_selected|02_cross_view|02_segmentation_selected|03_assets)/' + BUCKET + '/',
                  lambda m: f'{m.group(1)}/{outdoor3d[m.group(1)]}/', text)
    return text.replace(f'default="{BUCKET}"', f'default="{outdoor3d["01_image_seg"]}"')


def guide_text(features=(), scene=SCENE):
    """(AGENTS.md text, marker) for the guide with these features, its examples naming `scene`."""
    guide = machine.fill(for_scene(assemble(features), scene))
    marker = f'astra-guide sha256:{hashlib.sha256(guide.encode()).hexdigest()[:16]}'
    root = AGENT.parent
    name = _layout(json.loads((root / 'config' / 'harness_versions.json').read_text()), features, root)[0].name
    text = f'<!-- {marker} · copy of agent/{name} -->\n{guide}'
    if len(text.encode()) > MAX_AGENTS_BYTES:
        raise ValueError(f'guide is {len(text.encode())} bytes; Codex reads only {MAX_AGENTS_BYTES} of AGENTS.md')
    return text, marker


def workspace_path(name, home_root=HOME_ROOT):
    """A trial's working folder: <home_root>/<name>/<name> (its parent, the trial's home, holds nothing else)."""
    return pathlib.Path(home_root) / name / name


def new_workspace(name, home_root=HOME_ROOT, hdd_root=HDD_ROOT, features=(), scene=SCENE, outdoor3d=None, max_rounds=None):
    if not re.fullmatch(r'[A-Za-z0-9][\w.-]*', name):
        raise ValueError(f'bad project name: {name!r}')
    ws, proj = workspace_path(name, home_root), pathlib.Path(hdd_root) / name
    for p in (ws.parent, proj):
        if p.exists() or p.is_symlink():
            raise FileExistsError(f'{p} exists; never overwrite: choose a new name')
    if not SCENE_NAMES.fullmatch(scene):
        raise ValueError(f'bad scene name: {scene!r} (nuScenes names look like scene-0230, SS3DM ones like Town01_150, '
                         f'KITTI-360 clips like kitti360_0009_02890_02996)')
    text, marker = guide_text(features, scene)
    ws.parent.mkdir(parents=True)
    ws.mkdir()
    (ws / 'AGENTS.md').write_text(text)
    skills = AGENT.parent / 'agent' / 'skills'
    cfg = json.loads(VERSIONS.read_text())
    off = {s for f, d in cfg['features'].items() if f not in features for s in d.get('skills', [])}  # a feature's own skills
    shutil.copytree(skills, ws / '.agents' / 'skills', ignore=lambda d, names: [n for n in names if n == '__pycache__'
                                                                                 or (pathlib.Path(d) == skills and n in off)])
    for d, subs, files in os.walk(ws / '.agents' / 'skills'):  # the copies writable, whatever the source's modes
        os.chmod(d, 0o755)
        for n in files:
            os.chmod(os.path.join(d, n), 0o644 if not n.endswith(('.py', '.sh')) else 0o755)
    for s, body in skill_texts(features).items():  # the split skills, their feature slots filled
        (ws / '.agents' / 'skills' / s / 'SKILL.md').write_text(body)
    for f in (ws / '.agents' / 'skills').rglob('*'):  # the scene, the buckets and the machine's folders
        if f.is_file() and f.suffix in ('.md', '.py', '.json', '.txt', '.yaml'):
            text = f.read_text()
            new = for_outdoor3d(machine.fill(for_scene(text, scene)), outdoor3d)
            if new != text:
                f.write_text(new)
    proj.mkdir(parents=True)
    for d in (ws, proj):
        (d / '.astra_harness.json').write_text(json.dumps({'features': list(features), **({'max_rounds': max_rounds} if max_rounds else {})})
                                               + '\n')  # max_rounds: the build-audit-fix rounds allowed
    return {'workspace': str(ws), 'trial_home': str(ws.parent), 'project_root': str(proj), 'marker': marker, 'agents_md_bytes': len(text.encode()),
            'features': list(features), 'scene': scene}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('name')
    ap.add_argument('--harness', help='harness version (config/harness_versions.json; default: its "default")')
    ap.add_argument('--with', dest='with_', nargs='+', default=[], help='add features')
    ap.add_argument('--without', nargs='+', default=[], help='leave features out')
    ap.add_argument('--scene', default=SCENE, help='the nuScenes scene the guide and skills name (default scene-0103)')
    a = ap.parse_args()
    version, features = resolve(a.harness, a.with_, a.without)
    print(json.dumps({'harness': version, **new_workspace(a.name, features=features, scene=a.scene)}, indent=1))


if __name__ == '__main__':
    main()
