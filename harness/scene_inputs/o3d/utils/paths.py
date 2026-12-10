"""Where one scene's results live.

Each stage of the pipeline has a root of its own under `output/processed_data/`,
holding one named *bucket* per run of it, and one directory per scene under that:

    01_image_seg/<bucket>/<scene>/
        segmentation/            segment_sequence.py: every object, every camera
    02_segmentation_selected/<bucket>/<scene>/
                                 select_best_view.py: one frame per object
    02_cross_view/<bucket>/<scene>/
                                 cross_view_assoc.py: which selected masks are the
                                 same object, across cameras
    02_cross_view_selected/<bucket>/<scene>/
                                 select_best_crossview.py: one frame per group
    03_assets/<bucket>/<scene>/
        assets/                  asset_from_mask{,_scene}.py: one SAM 3D run each
        assets_from_lidar/       the same, conditioned on the lidar pointmap
        sam3d/                   the per-GPU worker exchange of a scene batch
        scene_info.json          the index of the scene's asset run
    04_pointclouds/<bucket>/<scene>/
        lidar/                   acc_lidar.py: every keyframe's sweep in one cloud,
                                 in the frame every stage measures in
        ma/                      run_nuscenes.py: MapAnything's reconstruction
    05_pc_seg/<bucket>/<scene>/
        instance_segmentation/   instances.py: the lidar labelling, the buildings it
                                 keeps, and their oriented boxes
    06_placed/, 07_filtered/, 08_plane/   place.py, filter.py, road_plane.py

The `01_`-`05_` roots are one run of the data pipeline over one scene and share a
bucket name; `03_assets/<bucket>/<scene>` is the *scene directory* every reader is
handed, and `stage_dir_in` takes it to whichever root a stage lives under. Separate
roots because the stages are re-run at different rates and over different subsets: a
second filtering of one placement is a second bucket under `07_filtered/`, and an
experiment names which bucket of each stage it wants.

A run outside `processed_data/` -- `output/<run>/<scene>/`, every script's `--name`,
defaulting to `sam3d_assets` -- keeps the older layout, the data stages under
`<scene>/data_proc/` or directly under `<scene>/`, and every reader falls back to it.
Each script also keeps an explicit override (`--seg_root`, `--instances_root`,
`--out_root`) for reading one.

The nuScenes split is not a level here: below `<scene>` there is nothing for it to
disambiguate, and the lidar stages record the split they read in their `meta.json`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[4]))  # the checkout, for the machine config
from toolkit import machine  # noqa: E402

# The scene inputs live in the machine config's inputs_root (outdoor3D's processed_data/ layout, which the toolkit
# reads); the records name their files relative to its parent, as outdoor3D's name them relative to output/.
PROCESSED_ROOT = machine.path("inputs_root")
OUTPUT_ROOT = PROCESSED_ROOT.parent
REPO_ROOT = OUTPUT_ROOT.parent


def _repo_symlinks():
    """{link target: the repo path that points at it}, for the repo's own symlinks.
    `output/`, `data/` and `checkpoints/` point out of the checkout, so a directory
    has two names and only the repo one opens from the editor.
    """
    table = {}
    try:
        entries = sorted(REPO_ROOT.iterdir())
    except OSError:                                        # repo gone: no table
        return table
    return {os.path.realpath(entry): entry
            for entry in entries if entry.is_symlink()}


#: Longest target first, so a link inside a linked directory wins over its parent.
_REPO_SYMLINKS = sorted(_repo_symlinks().items(), key=lambda kv: -len(kv[0]))


def repo_path(path):
    """`path` absolute and *through the repo*, rather than through its symlinks.

    `Path.resolve()` would rewrite `output/` into `/data/.../output/`, and a path
    printed like that names a directory outside the checkout. This absolutises
    without following symlinks and re-expresses a path that already names a link
    target under the repo. Idempotent, and anything outside the repo's links is left
    alone.
    """
    path = Path(os.path.abspath(os.path.expanduser(str(path))))
    real = os.path.realpath(path)
    for target, link in _REPO_SYMLINKS:
        if real == target:
            return link
        if real.startswith(target + os.sep):
            return link / os.path.relpath(real, target)
    return path


#: The run directory under `output/` every stage writes its scene into.
DEFAULT_RUN = "sam3d_assets"

# The stage directories, named once here because a stage's writer and its
# readers live in different packages.
SEGMENTATION = "segmentation"
# The class list a VLM read off the scene, which the segmentation above is prompted
# with. Under the same root: it is that stage's input, written per bucket.
OPEN_VOCAB = "open_vocab"
SEGMENTATION_SELECTED = "segmentation_selected"
INSTANCE_SEGMENTATION = "instance_segmentation"
CROSS_VIEW = "cross_view"
CROSS_VIEW_SELECTED = "cross_view_selected"
ASSETS = "assets"
# The same per-object runs, conditioned on the object's lidar returns. A stage of
# its own: an asset from one is not a re-run of the other.
ASSETS_FROM_LIDAR = "assets_from_lidar"
# The accumulated lidar cloud: the scene's first stage, and the reference frame
# every later one measures in.
LIDAR = "lidar"
# MapAnything over the whole sequence: a reconstruction of the scene the objects
# stand in, one subdirectory per input condition.
MA = "ma"
# The same three labellings the lidar cloud gets -- instances, buildings, boxes --
# read off MapAnything's cloud instead, so the two can be compared file for file.
MA_SUPPORT = "ma_support"

#: The level the data stages were grouped under inside a scene directory, before
#: they became roots of `processed_data/` in their own right. Still read for a run
#: outside `processed_data/`; never written there.
DATA_PROC = "data_proc"

#: The stages that live under `data_proc/` in such a run. Everything else
#: (`assets/`, `placed/`, `filtered/`, `experiments/`, ...) stays directly under
#: the scene.
DATA_PROC_STAGES = frozenset({
    LIDAR,
    MA,
    SEGMENTATION,
    SEGMENTATION_SELECTED,
    CROSS_VIEW,
    CROSS_VIEW_SELECTED,
    INSTANCE_SEGMENTATION,
})


# --- The pipeline's stage roots ---
#: The stages of the pipeline, each under its own root and each holding one named
#: *bucket* per run of it:
#:
#:     output/processed_data/01_image_seg/<bucket>/<scene>/segmentation/
#:     output/processed_data/02_segmentation_selected/<bucket>/<scene>/
#:     output/processed_data/02_cross_view/<bucket>/<scene>/
#:     output/processed_data/02_cross_view_selected/<bucket>/<scene>/
#:     output/processed_data/03_assets/<bucket>/<scene>/{assets,sam3d,scene_info.json}
#:     output/processed_data/04_pointclouds/<bucket>/<scene>/{lidar,ma}/
#:     output/processed_data/05_pc_seg/<bucket>/<scene>/instance_segmentation/
#:     output/processed_data/06_placed/<bucket>/<scene>/
#:     output/processed_data/07_filtered/<bucket>/<scene>/
#:     output/processed_data/08_plane/<bucket>/<scene>/
#:     output/processed_data/09_ma_support/<bucket>/<scene>/
#:
#: Separate roots because they are re-run at different rates and over different
#: subsets: a second filtering of one placement is a second bucket under
#: `07_filtered/`, and an experiment names which bucket of each stage it wants.
#: The `01_`-`05_` ones are one run of the data pipeline: they share a bucket name, and
#: `03_assets/<bucket>/<scene>` is the scene directory every one of them hangs off
#: (`stage_dir_in`).

#: One run of the fit, over one scene. The experiment is the top level because
#: the question asked of these results is almost always across scenes.
EXPERIMENTS_ROOT = OUTPUT_ROOT / "experiments"

DATA_STAGE = "data"
PLACED_STAGE = "placed"
FILTERED_STAGE = "filtered"
PLANE_STAGE = "plane"

#: The directory each stage's buckets live in, numbered so they list in the order
#: the pipeline runs them. The data stage is `03_assets/`: the scene directory the
#: data pipeline writes its assets and its per-scene files into.
STAGE_DIRS = {
    DATA_STAGE: "03_assets",
    PLACED_STAGE: "06_placed",
    FILTERED_STAGE: "07_filtered",
    PLANE_STAGE: "08_plane",
}

#: Which root of `processed_data/` each data stage is written under. A stage not
#: named here (`assets/`, `assets_from_lidar/`, an arbitrary `--assets_dir`) stays
#: in the scene directory itself, under `03_assets/`.
STAGE_GROUPS = {
    SEGMENTATION: "01_image_seg",
    OPEN_VOCAB: "01_image_seg",
    SEGMENTATION_SELECTED: "02_segmentation_selected",
    CROSS_VIEW: "02_cross_view",
    CROSS_VIEW_SELECTED: "02_cross_view_selected",
    LIDAR: "04_pointclouds",
    MA: "04_pointclouds",
    INSTANCE_SEGMENTATION: "05_pc_seg",
    MA_SUPPORT: "09_ma_support",
}

#: The stages whose root holds nothing else, so the root *is* the stage and its
#: files sit directly under `<root>/<bucket>/<scene>/`. The three view-selection
#: stages shared one root before and were told apart by a subdirectory under the
#: scene; a root each keeps a scene's directories from nesting a level deeper than
#: every other stage's.
FLAT_STAGES = frozenset({SEGMENTATION_SELECTED, CROSS_VIEW, CROSS_VIEW_SELECTED,
                         MA_SUPPORT})

#: Their roots, to recognise one from a path handed back in (`scene_dir_of`).
FLAT_GROUPS = frozenset(STAGE_GROUPS[stage] for stage in FLAT_STAGES)


#: What each stage's bucket is called when nothing names one. Only a caller with
#: no Hydra run to ask (a test, a notebook) falls back to these.
DEFAULT_BUCKETS = {
    DATA_STAGE: "data_00",
    PLACED_STAGE: "placed_all",
    FILTERED_STAGE: "filtered_all",
    PLANE_STAGE: "plane",
}
DEFAULT_DATA_BUCKET = DEFAULT_BUCKETS[DATA_STAGE]


def bucket_scene_of(directory):
    """`(bucket, scene)` when `directory` is a scene of `processed_data/`, else None."""
    parts = repo_path(directory).parts
    root = PROCESSED_ROOT.parts
    if len(parts) == len(root) + 3 and parts[:len(root)] == root:
        return parts[-2], parts[-1]
    return None


def stage_root(stage, bucket, create=False):
    """`output/processed_data/<NN_stage>/<bucket>`: one run of one stage."""
    try:
        stage_dirname = STAGE_DIRS[stage]
    except KeyError:
        raise ValueError(f"no such pipeline stage: {stage!r} "
                         f"(have {', '.join(sorted(STAGE_DIRS))})") from None
    path = PROCESSED_ROOT / stage_dirname / bucket
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def stage_scene_dir(stage, bucket, scene, create=False):
    """One scene of one bucket of one stage."""
    path = stage_root(stage, bucket) / scene
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def stage_scenes(stage, bucket):
    """The scene names a bucket holds, sorted -- for the data stage, every scene any of
    its roots holds. Raises if the bucket is not there.
    """
    roots = [stage_root(stage, bucket)]
    if stage == DATA_STAGE:
        roots += [PROCESSED_ROOT / group / bucket
                  for group in sorted(set(STAGE_GROUPS.values()))]
    roots = [root for root in roots if root.is_dir()]
    if not roots:
        raise FileNotFoundError(f"no such {stage} bucket: "
                                f"{repo_path(stage_root(stage, bucket))}")
    return sorted({path.name for root in roots for path in root.iterdir()
                   if path.is_dir() and not path.name.startswith("_")})


def stage_name(stage, bucket):
    """The bucket as a `--name`, for a stage script that takes one -- `scene_dir`'s
    `name` may carry separators, so no data-stage script needs to know about stage
    roots.
    """
    return f"{stage_root(stage, bucket).relative_to(OUTPUT_ROOT)}"


def experiment_dir(experiment, scene, create=False):
    """`output/experiments/<experiment>/<scene>`: what one run of the fit writes. Flat,
    so re-running an experiment replaces its previous answer; keeping two means
    naming the second one differently.
    """
    path = EXPERIMENTS_ROOT / experiment / scene
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def dir_in(root, value, default=None):
    """A directory argument that may be a bare name or a path of its own.

    An *absolute* path is taken as the directory itself, which is what lets
    `--placed_dir`/`--filtered_dir`/`--assets_dir` name a directory outside the scene
    now that the stages live under four roots. Only an absolute one: a relative path
    keeps resolving under `root`, that meaning already being in use.
    """
    value = value or default
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    return repo_path(path) if path.is_absolute() else Path(root) / path


def scene_dir(scene, name=DEFAULT_RUN, create=False):
    """The directory holding everything about one scene. `name` is the run directory
    under `output/`; it may carry separators, and an empty one puts the scene
    directly under `output/`.
    """
    path = Path(OUTPUT_ROOT)
    if name:
        path = path / name
    path = path / scene
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def assets_scene_dir(scene_directory):
    """The scene directory the *assets* of `scene_directory` are in.

    Its own, unless its bucket's config names another with `data_proc.assets_from` --
    a bucket that generates no assets reads the ones a bucket that did holds. Only
    the assets move: every other stage of the scene stays under the bucket handed in,
    which is what makes this a config key rather than a symlink (a symlinked bucket
    redirects the writes too, silently).
    """
    return Path(scene_directory)  # the harness port generates its own assets: no borrowed bucket


def asset_dir(scene_directory, instance):
    """One asset of a scene: `<scene>/assets/<object>_<camera>`, under whichever
    bucket holds the assets. Every reader of an asset goes through this, so a bucket
    that borrows them borrows them everywhere.
    """
    return assets_scene_dir(scene_directory) / instance


#: Assets built outside the data pipeline, swapped into a run file by file
#: (`inputs.asset_replacement_source`). Module-level because every stage of one run
#: reads the same source, while the readers are handed a scene directory, never a config.
_ASSET_REPLACEMENT = None

#: What such a source is allowed to replace: the mesh, and the two files placement
#: derives its pose from. Never `mask.png` -- the silhouette placement selects the
#: lidar inside and scores itself against, and stage 2 fits to, describes the object in
#: the *dataset's* frame, which a re-generated mesh knows nothing about.
REPLACEABLE_FILES = frozenset({"layout.json", "pointmap.npz", "asset.glb", "asset.ply"})


def set_asset_replacement(source):
    """Point every later `asset_file` at a directory of `<scene>/<object>_<index>/`,
    or clear it with None. Set once, by the entry point, from the run's config.
    """
    global _ASSET_REPLACEMENT
    _ASSET_REPLACEMENT = repo_path(Path(source).expanduser()) if source else None


def asset_file(asset_directory, name):
    """One file of one asset: the replacement source's copy where it has one, the
    asset's own otherwise. A source names its assets without the camera the crop came
    from, so `building_04` there is `building_04_CAM_FRONT_LEFT` here, and one it does
    not carry is simply not replaced -- which is what lets a handful of regenerated
    objects stand in a scene of original ones.
    """
    asset_directory = Path(asset_directory)
    original = asset_directory / name
    if _ASSET_REPLACEMENT is None or name not in REPLACEABLE_FILES:
        return original
    scene = next((located[1] for parent in asset_directory.parents
                  for located in [bucket_scene_of(parent)] if located), None)
    if scene is None:
        return original
    stem = asset_directory.name.split("_CAM_")[0]
    candidate = _ASSET_REPLACEMENT / scene / stem / name
    return candidate if candidate.is_file() else original


def stage_dir_in(scene_directory, stage, create=False):
    """One stage of a scene directory already in hand. Under `processed_data/` a data
    stage resolves under its own root, `<group>/<bucket>/<scene>/<stage>` -- or
    `<group>/<bucket>/<scene>` where the group is the stage (`FLAT_STAGES`); in a run
    outside it, under `data_proc/`, falling back to the bare `<scene>/` for a scene
    processed before that level existed -- never for `create=True`.
    """
    scene_directory = Path(scene_directory)
    located = bucket_scene_of(scene_directory)
    group = STAGE_GROUPS.get(str(stage))
    if group and located:
        path = PROCESSED_ROOT / group / located[0] / located[1]
        if str(stage) not in FLAT_STAGES:
            path = path / stage
    elif str(stage) in DATA_PROC_STAGES:
        path = scene_directory / DATA_PROC / stage
        if not create and not path.exists() and (scene_directory / stage).is_dir():
            return scene_directory / stage
    else:
        path = scene_directory / stage
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _flat_scene(path):
    """`(bucket, scene)` when `path` is a scene of a root that is one stage in its own
    right -- there being no stage directory below the scene to walk up from.
    """
    located = bucket_scene_of(path)
    return located if located and repo_path(path).parts[-3] in FLAT_GROUPS else None


def scene_dir_of(stage_directory):
    """The scene directory a stage directory belongs to, whichever root it sits under.
    Readers that walk up from a stage go through this rather than counting levels.
    """
    path = Path(stage_directory)
    located = bucket_scene_of(path.parent) or _flat_scene(path)
    if located:
        return stage_root(DATA_STAGE, located[0]) / located[1]
    return path.parents[1] if path.parent.name == DATA_PROC else path.parent


def stage_dir(scene, stage, name=DEFAULT_RUN, create=False):
    """One stage of one scene, e.g. `<scene>/data_proc/segmentation`."""
    return stage_dir_in(scene_dir(scene, name), stage, create=create)


# --- The accumulated cloud ---
#: Where `acc_lidar.py` wrote before the cloud became a stage of the scene: one
#: flat directory per sequence, keyed on whatever string it was invoked with, so
#: a scene could appear twice. Still read, never written.
LEGACY_ACC_ROOT = OUTPUT_ROOT / "data_process"

ACCUMULATED_NPZ = "accumulated.npz"


def accumulated_dir(scene, name=DEFAULT_RUN, create=False):
    """Where a scene's accumulated cloud is written: `<scene>/data_proc/lidar/`."""
    return stage_dir(scene, LIDAR, name=name, create=create)


def accumulated_candidates(scene, name=DEFAULT_RUN, sequence=None):
    """Every directory a scene's accumulated cloud could be in, best first: its own
    `lidar/` stage, then the two legacy flat ones.
    """
    candidates = [accumulated_dir(scene, name)]
    candidates.append(LEGACY_ACC_ROOT / scene)
    if sequence and sequence != scene:
        candidates.append(LEGACY_ACC_ROOT / sequence)
    return candidates


def accumulated_npz(scene, name=DEFAULT_RUN, sequence=None):
    """The scene's `accumulated.npz`: the first that exists, else where it goes -- so a
    caller can say "no cloud at <path>, run acc_lidar.py" and name the right one.
    """
    candidates = [d / ACCUMULATED_NPZ
                  for d in accumulated_candidates(scene, name, sequence)]
    return next((p for p in candidates if p.is_file()), candidates[0])


def accumulated_npz_in(scene_directory, sequence=None):
    """The same, for a caller that already holds `<run>/<scene>`."""
    scene_directory = Path(scene_directory)
    candidates = [stage_dir_in(scene_directory, LIDAR) / ACCUMULATED_NPZ,
                  scene_directory / LIDAR / ACCUMULATED_NPZ,
                  LEGACY_ACC_ROOT / scene_directory.name / ACCUMULATED_NPZ]
    if sequence and sequence != scene_directory.name:
        candidates.append(LEGACY_ACC_ROOT / sequence / ACCUMULATED_NPZ)
    return next((p for p in candidates if p.is_file()), candidates[0])
