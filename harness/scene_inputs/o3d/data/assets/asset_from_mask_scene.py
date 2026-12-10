"""Every selected object of one scene -> SAM 3D assets, on every free GPU.

`asset_from_mask.py` turns one (scene, camera, object) into an asset and pays ~90 s of
weight loading to do it, so looping it over a reduced scene's tens of objects would
spend most of its wall clock loading the same 12 GB again. This does the whole scene:

    <the scene's segmentation_selected stage>/<CAMERA>/<object>/
        --[--objects building car ...]-->  N (camera, object) pairs
        --[SAM 3D, one process per GPU]--> N assets

The weights load once per GPU, never once per object: a worker's request carries an
`items` list and each item names its own frame, so one load covers objects from
different cameras and keyframes. And the objects are dealt over the free GPUs, each
shard an independent worker pinned with CUDA_VISIBLE_DEVICES. `--max_gpus` caps how
many are taken, one somebody else is using never is, and with none free the run stops
unless `--wait` (`o3d/utils/gpu.py`).

Everything else is `asset_from_mask.py`'s own code, so a run here is exactly N runs of
that script minus the N-1 extra weight loads:

    output/<name>/<scene>/assets/<object>_<camera>/   one per object, as before
    output/<name>/<scene>/scene_info.json             the index of the whole run
    output/<name>/<scene>/sam3d/gpu<i>/               one shard's request/result/log

Only what is not built yet is built: an object whose `asset.ply` is in place is skipped
and its `run_info.json` left untouched, so re-running after an interruption costs only
the missing objects. `--overwrite` rebuilds all of them.

`--lidar_in` carries over unchanged -- the runs go to `assets_from_lidar/` and an object
the lidar never measured becomes one more entry in the index's skip list. The
accumulated cloud is read once for the scene and shared by every object.

    python -m o3d.data.assets.asset_from_mask_scene scene-0012 --objects building car
    python -m o3d.data.assets.asset_from_mask_scene scene-0012 --objects all --dry_run
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if p.name == "o3d").parent))

import numpy as np

from o3d.utils import paths as scene_paths
from o3d.utils.timing import Timer
from o3d.data.objects.segmentation import Detection, load_image
from o3d.data.assets import lidar_pointmap
from o3d.data.assets.asset_from_mask import (
    ASSETS_DIRNAME,
    ASSETS_FROM_LIDAR_DIRNAME,
    asset_run_dir,
    build_lidar_pointmap,
    load_mask,
    resolve_camera,
    resolve_image,
    segmentation_run_info,
    selected_mask,
    selection_dir,
)
from o3d.data.assets.sam3d import cli
from o3d.data.assets.sam3d import env as sam3d_env
from o3d.data.assets.sam3d import paths as sam3d_paths
from o3d.data.segmentation import outputs as out_utils

# Which GPUs a run may take, and with --wait when. Re-exported here because this
# module was where they lived.
from o3d.utils.gpu import (  # noqa: F401  (re-exported)
    DEFAULT_MAX_UTIL,
    DEFAULT_MIN_FREE_MB,
    add_wait_args,
    choose_gpus,
    query_gpus,
)

ALL_VIEWS = "ALL_VIEWS"


def build_parser():
    parser = argparse.ArgumentParser(
        description="Reconstruct every selected object of a scene with SAM 3D, "
                    "loading the weights once per GPU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("scene", help="Scene name, e.g. scene-0012")
    parser.add_argument("--objects", nargs="+", default=["all"], metavar="CLASS", help="Classes to generate; 'all' takes every object")

    group = parser.add_argument_group("inputs")
    group.add_argument("--seg_root", type=str, default=None, help="The selection run to read, by path or stage name")
    group.add_argument("--cameras", nargs="+", default=None, help="Camera channels to process")
    group.add_argument("--dataroot", type=str, default=None, help="nuScenes dataroot")
    group.add_argument("--version", type=str, default=None, help="nuScenes version")

    group = parser.add_argument_group("which objects")
    group.add_argument("--min_area", type=int, default=0, help="Skip masks smaller than this, in px")
    group.add_argument("--overwrite", action="store_true", help="Rebuild objects that already have an asset.ply")
    group.add_argument("--skip_existing", action="store_true", help=argparse.SUPPRESS)  # now the default
    group.add_argument("--limit", type=int, default=None, help="Generate at most this many, largest masks first")

    group = parser.add_argument_group("parallelism")
    group.add_argument("--max_gpus", type=int, default=None, help="Cap on the GPUs used, one worker each")
    group.add_argument("--gpus", type=int, nargs="+", default=None, help="Use exactly these GPU indices, free or not")
    group.add_argument("--min_free_mem", type=int, default=DEFAULT_MIN_FREE_MB, help="MiB a GPU must have free to count as free")
    group.add_argument("--max_util", type=int, default=None, help=f"Percent utilization above which a GPU is taken (default: off, {DEFAULT_MAX_UTIL} under --wait)")
    add_wait_args(group)
    group.add_argument("--prep_workers", type=int, default=8,
                       help="Threads preparing masks/cutouts before generation starts")

    cli.add_mask_args(parser)
    lidar_pointmap.add_lidar_args(parser)
    cli.add_generation_args(parser)
    cli.add_run_args(parser, default_name="sam3d_assets")
    return parser


# --- which (camera, object) pairs ---
def scene_cameras(seg_run, wanted=None):
    """The camera directories of a selection run, in a fixed order."""
    found = sorted(p.name for p in Path(seg_run).iterdir() if p.is_dir())
    if wanted is None:
        return found
    missing = [camera for camera in wanted if camera not in found]
    if missing and ALL_VIEWS in found:
        # `cross_view_selected/ALL_VIEWS` pools objects from many real cameras,
        # so the source-camera filter is applied after selection.json is read.
        selected = [camera for camera in wanted if camera in found]
        return selected + ([] if ALL_VIEWS in selected else [ALL_VIEWS])
    if missing:
        raise SystemExit(f"{seg_run} has no camera(s) {missing}; found {found}")
    return [camera for camera in wanted if camera in found]


def camera_objects(camera_dir, classes):
    """One camera's object folders, restricted to the requested classes. A folder is
    `<class slug>_<id>`, so the filter is a prefix test on the slug.
    """
    found = sorted(p.name for p in Path(camera_dir).iterdir()
                   if p.is_dir() and p.name != "inspect")
    if classes is None:
        return found
    prefixes = tuple(f"{out_utils.slugify(name)}_" for name in classes)
    return [name for name in found if name.startswith(prefixes)]


def selection_index(seg_run, camera):
    """selection.json entries for one selection directory, keyed by object name."""
    selection = Path(seg_run) / camera / "selection.json"
    if not selection.is_file():
        return {}
    payload = json.loads(selection.read_text())
    return {
        item["object"]: item
        for item in payload.get("objects", [])
        if "object" in item
    }


def collect_objects(seg_run, cameras, classes, wanted_cameras=None):
    """One record per (camera, object) the selection holds, with its mask found. The
    record carries the whole run: the mask, then the preparation's report fragment,
    then the generation's result. An object whose folder holds no single mask is kept
    with `skipped` set, so it still appears in the index.
    """
    records = []
    wanted_cameras = set(wanted_cameras or [])
    if ALL_VIEWS in wanted_cameras:
        wanted_cameras = set()
    for camera in cameras:
        picks = selection_index(seg_run, camera)
        for asset in camera_objects(Path(seg_run) / camera, classes):
            pick = picks.get(asset, {})
            source_camera = pick.get("camera", camera)
            if wanted_cameras and camera == ALL_VIEWS and source_camera not in wanted_cameras:
                continue

            record = {"camera": source_camera, "selection_camera": camera,
                      "asset": asset, "skipped": None, "area_px": 0,
                      "generation": None}
            try:
                mask_path, frame_idx = selected_mask(seg_run, camera, asset)
            except SystemExit as error:  # `selected_mask` speaks in SystemExit
                record["skipped"] = str(error).splitlines()[0]
            else:
                record.update(mask_source=str(mask_path),
                              frame_idx=int(pick.get("frame_idx", frame_idx)))
            records.append(record)
    return records


def resolve_selection_run(scene, name, seg_root=None):
    """Resolve the selection root, including stage-name shorthands: `--seg_root
    cross_view_selected` means the stage inside the scene directory, while a
    filesystem path is taken as it stands. A caller pointing at `.../ALL_VIEWS` is
    stepped back to the stage root.
    """
    seg_run = selection_dir(scene, name, seg_root)
    raw = Path(seg_root) if seg_root else None
    if raw and not raw.is_absolute() and len(raw.parts) == 1 and not seg_run.is_dir():
        staged = scene_paths.stage_dir(scene, raw.as_posix(), name)
        if staged.is_dir():
            seg_run = staged

    if seg_run.name == ALL_VIEWS and (seg_run / "selection.json").is_file():
        parent_selection = seg_run.parent / "selection.json"
        if parent_selection.is_file():
            seg_run = seg_run.parent
    return seg_run


# --- GPUs ---
def gpus_for(args, wait=None):
    """The GPUs this run gets, from `o3d/utils/gpu.py` and this run's flags. `--wait`
    turns "no GPU is free" from an error into a wait and brings the utilization test
    with it; `--max_util` given outright wins either way, and `wait=False` is for the
    dry run.
    """
    waiting = args.wait if wait is None else wait
    max_util = args.max_util
    if max_util is None and waiting:
        max_util = DEFAULT_MAX_UTIL
    return choose_gpus(args.gpus, args.max_gpus, args.min_free_mem,
                       max_util=max_util, wait=waiting,
                       poll_s=args.wait_poll, timeout_s=args.wait_timeout)


def shard(items, n_shards):
    """Deal items over n_shards, largest first, so the shards finish together."""
    ordered = sorted(items, key=lambda item: -item["area_px"])
    shards = [[] for _ in range(max(1, min(n_shards, len(ordered))))]
    for position, item in enumerate(ordered):
        shards[position % len(shards)].append(item)
    return [group for group in shards if group]


# --- preparation (no weights) ---
class FrameCache:
    """The scene's frames, decoded once each: objects of one camera usually share a
    keyframe, so the same JPEG is asked for repeatedly during preparation.
    """

    def __init__(self):
        self._images = {}
        self._lock = threading.Lock()

    def get(self, path):
        with self._lock:
            image = self._images.get(path)
        if image is None:
            image = load_image(path)
            with self._lock:
                self._images[path] = image
        return image

    def clear(self):
        with self._lock:
            self._images.clear()


def prepare_object(record, context, args):
    """Everything `asset_from_mask.main` does before SAM 3D, for one object. Fills the
    record in place; an object not worth generating gets `skipped` set rather than
    raising.
    """
    if record["skipped"]:
        return record

    image_path = context["frames"].get((record["camera"], record["frame_idx"]))
    if image_path is None or not Path(image_path).is_file():
        record["skipped"] = f"nuScenes image not found: {image_path}"
        return record

    image = context["cache"].get(image_path)
    mask = load_mask(record["mask_source"], image)
    area = int(mask.sum())
    record.update(image=str(image_path), area_px=area,
                  image_size=[image.width, image.height])
    if not area:
        record["skipped"] = "the mask is empty"
        return record
    if area < args.min_area:
        record["skipped"] = f"mask {area} px < --min_area {args.min_area}"
        return record

    # The lidar this object is to be conditioned on, if any. Before the run
    # directory, as in `asset_from_mask.py`: an object the lidar never measured
    # is a skip, not a half-written run.
    pointmap = intrinsics = None
    if context["scene_lidar"]:
        camera_frame = context["cameras"][(record["camera"], record["frame_idx"])]
        pointmap, intrinsics, record["lidar"] = build_lidar_pointmap(
            args, camera_frame, mask, (image.width, image.height),
            scene_lidar=context["scene_lidar"], quiet=True)
        if pointmap is None:
            record["skipped"] = (f"{record['lidar']['num_points']} lidar return(s) < "
                                 f"--lidar_min_points {args.lidar_min_points}")
            return record

    results_dir = asset_run_dir(
        args.name, args.scene, record["asset"], record["camera"],
        assets_dirname=ASSETS_FROM_LIDAR_DIRNAME if pointmap is not None
        else ASSETS_DIRNAME)
    record["dir"] = str(results_dir)
    if not args.overwrite and (results_dir / "asset.ply").is_file():
        # `existing` and not just `skipped`: the object's run_info.json describes
        # the asset that is on disk, and must not be replaced by this run's
        # (which never got past preparation).
        record["skipped"] = "asset.ply already exists (--overwrite rebuilds it)"
        record["existing"] = True
        return record

    # The mask is already chosen, so a Detection's score/rank fields are
    # placeholders here -- only the mask is read downstream.
    ys, xs = np.nonzero(mask)
    detection = Detection(
        index=0, score=1.0, prompt=record["asset"],
        box=np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float),
        mask=mask,
    )
    record.update(cli.prepare_instance(image, detection, [detection], args, results_dir,
                                       quiet=True))
    cli.write_frame_image(image, results_dir / "image.png")
    if pointmap is not None:
        record["pointmap"] = str(lidar_pointmap.save(
            results_dir / lidar_pointmap.POINTMAP_FILENAME, pointmap, record["lidar"],
            intrinsics=intrinsics))
        record["lidar"]["inspect"] = lidar_pointmap.write_inspect(
            sam3d_paths.get_inspect_dir(results_dir), image, pointmap, mask,
            crop_box=record["conditioning_box_xyxy"])
    return record


def prepare_all(records, context, args):
    """Prepare every object, in parallel. Threads rather than processes: the work is
    PIL/numpy/OpenCV, which drop the GIL, and each object writes to its own
    directory.
    """
    workers = max(1, min(args.prep_workers, len(records)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda record: _prepare_safely(record, context, args), records))
    return records


def _prepare_safely(record, context, args):
    """`prepare_object`, with an unexpected failure recorded as a skip."""
    try:
        return prepare_object(record, context, args)
    except Exception as error:  # noqa: BLE001 -- one object, not the scene
        record["skipped"] = f"preparation failed: {type(error).__name__}: {error}"
        return record


# --- generation ---
def run_shard(group, gpu, scene_dir, config, options, args):
    """One GPU's objects, one worker, one weight load. Never raises: a shard that dies
    must not take the other GPUs' objects with it, so the failure is folded into the
    report.
    """
    from o3d.data.assets.sam3d.generation import Sam3dError, run_sam3d_batch

    items = [{"image": record["image"], "mask": Path(record["dir"]) / "mask.png",
              "output_dir": record["dir"], "stem": "asset",
              "pointmap": record.get("pointmap")} for record in group]
    try:
        return run_sam3d_batch(
            group[0]["image"],
            items,
            sam3d_paths.get_worker_dir(scene_dir) / f"gpu{gpu}",
            config=config,
            python=args.sam3d_python,
            seed=args.seed,
            options=options,
            force_subprocess=True,
            env_overrides={"CUDA_VISIBLE_DEVICES": gpu},
            prefix=f"[gpu{gpu}]",
        )
    except Sam3dError as error:
        print(f"[gpu{gpu}] [error] SAM 3D failed: {error}")
        return {"ok": False, "items": [], "error": str(error)}


def generate(shards, gpus, scene_dir, args, timer):
    """Run every shard at once and return each object's result, in shard order."""
    config = sam3d_env.resolve_config(args.sam3d_config)
    print(f"[sam3d] checkpoint: {config}")
    options = cli.generation_options(args)
    # No `shared_pointmap`: it is a property of the frame, and the objects of a
    # scene batch come from different frames.

    with timer("sam3d"):
        with ThreadPoolExecutor(max_workers=len(shards)) as pool:
            results = list(pool.map(
                lambda pair: run_shard(pair[0], pair[1], scene_dir, config, options, args),
                zip(shards, gpus),
            ))

    per_object = []
    for group, result in zip(shards, results):
        items = result.get("items") or []
        for position, record in enumerate(group):
            if position < len(items):
                per_object.append((record, items[position]))
            else:
                per_object.append((record, {"ok": False, "artifacts": {},
                                            "error": result.get("error", "shard failed")}))
    return per_object, config, options


# --- reports ---
def object_report(record, context, args):
    """The per-object `run_info.json`, byte-for-byte what `asset_from_mask` writes."""
    report = {
        "scene": args.scene, "camera": record["camera"],
        "selection_camera": record.get("selection_camera", record["camera"]),
        "frame_idx": record.get("frame_idx"), "asset": record["asset"],
        "image": record.get("image"), "mask_source": record.get("mask_source"),
        "image_size": record.get("image_size"),
        "generator": "sam3d-objects",
        "conditioning": "lidar" if record.get("pointmap") else "moge",
        "lidar": record.get("lidar"),
        "pointmap_input": record.get("pointmap"),
        "segmentation_run": str(context["run_info_path"]),
        # Recorded so `place_asset.py` knows which nuScenes install to open;
        # the default is the mini split, and these runs are usually trainval.
        "dataroot": context["dataroot"], "version": context["version"],
    }
    for key in ("mask", "crop_box_xyxy", "conditioning_box_xyxy", "quality"):
        if key in record:
            report[key] = record[key]
    report["generation"] = record["generation"]
    # `asset_from_mask.py` times one object end to end. Here the only per-object
    # clock is the worker's own -- the rest (nuScenes, preparation) is paid once
    # for the whole scene and is reported in scene_info.json.
    report["timings_s"] = (record["generation"] or {}).get("worker_timings_s", {})
    return report


def write_json(path, payload):
    with open(Path(path), "w") as handle:
        json.dump(payload, handle, indent=2)


# --- driver ---
def main(args):
    timer = Timer()
    seg_run = resolve_selection_run(args.scene, args.name, args.seg_root)
    if not seg_run.is_dir():
        raise SystemExit(
            f"no selection run at {seg_run} -- run select_best_view.py or "
            "select_best_crossview.py first"
        )

    classes = None if any(name.lower() == "all" for name in args.objects) else args.objects
    cameras = scene_cameras(seg_run, args.cameras)
    records = collect_objects(seg_run, cameras, classes, args.cameras)
    if not records:
        raise SystemExit(f"no object of {classes or 'any class'} in {seg_run} "
                         f"(cameras: {', '.join(cameras)})")
    source_cameras = sorted({record["camera"] for record in records})
    print(f"[scene] {args.scene}: {len(records)} object(s) over "
          f"{len(source_cameras)} source camera(s)")

    # --- the nuScenes install the masks were computed on ---------------------
    run_info_path, run_info = segmentation_run_info(seg_run)
    dataroot = args.dataroot or run_info.get("dataroot")
    version = args.version or run_info.get("version")
    if not dataroot or not version:
        raise SystemExit(f"no dataroot/version in {run_info_path}; pass --dataroot/--version")

    # --- resolve every frame, with nuScenes opened once ----------------------
    # `resolve_image` would otherwise reparse the split's JSON per object, which
    # on trainval is longer than generating the object.
    from o3d.data.nuscenes_io import open_nuscenes

    from_lidar = lidar_pointmap.enabled(args)
    with timer("nuscenes"):
        nusc = open_nuscenes(dataroot, version)
        frames, cameras_by_frame = {}, {}
        for record in records:
            if record["skipped"]:
                continue
            key = (record["camera"], record["frame_idx"])
            if key in frames:
                continue
            if from_lidar:
                # The calibration too, and off the same tables: the cloud has to
                # be projected through it.
                cameras_by_frame[key] = resolve_camera(
                    args.scene, *key, dataroot, version, nusc=nusc)
                frames[key] = cameras_by_frame[key].image_path
            else:
                frames[key] = resolve_image(args.scene, *key, dataroot, version, nusc=nusc)
    print(f"[nuscenes] {version} @ {scene_paths.repo_path(dataroot)}: "
          f"{len(frames)} distinct frame(s)")

    # Once for the scene, not once per object: 1.4 M points and their labelling.
    scene_lidar = None
    if from_lidar:
        with timer("lidar"):
            scene_lidar = lidar_pointmap.open_scene(args.scene, args)
        print(f"[lidar] {scene_lidar[2]['accumulated']}: "
              f"{scene_lidar[2]['num_points']} point(s), labelling "
              f"{scene_lidar[2]['instance_ids']}")

    context = {"seg_run": seg_run, "frames": frames, "cache": FrameCache(),
               "cameras": cameras_by_frame, "scene_lidar": scene_lidar,
               "run_info_path": run_info_path, "dataroot": dataroot, "version": version}

    # --- prepare (masks, cutouts, inspect/, SAM 3D inputs) -------------------
    scene_dir = scene_paths.scene_dir(args.scene, args.name, create=True)

    with timer("prepare"):
        prepare_all(records, context, args)
    context["cache"].clear()

    todo = [record for record in records if not record["skipped"]]
    todo.sort(key=lambda record: -record["area_px"])
    if args.limit is not None and len(todo) > args.limit:
        for record in todo[args.limit:]:
            record["skipped"] = f"beyond --limit {args.limit}"
        todo = todo[:args.limit]

    for record in records:
        state = f"SKIP: {record['skipped']}" if record["skipped"] else "queued"
        print(f"  {record['asset']:<20} {record['camera']:<16} "
              f"{record['area_px']:>8} px  {state}")

    report = {
        "scene": args.scene, "cameras": source_cameras,
        "selection_cameras": cameras, "objects": classes or "all",
        "segmentation_run": str(run_info_path), "selection_root": str(seg_run),
        "dataroot": dataroot, "version": version,
        "generator": "sam3d-objects",
        "conditioning": "lidar" if from_lidar else "moge",
        "n_objects": len(records), "n_selected": len(todo),
        "n_skipped": len(records) - len(todo),
        "n_existing": sum(1 for record in records if record.get("existing")),
    }

    if args.list_only or args.dry_run:
        # A dry run is the way to inspect the inputs; a machine whose GPUs are
        # all busy right now must not make that fail.
        gpus = []
        if todo:
            try:
                gpus = gpus_for(args, wait=False)
            except SystemExit as error:
                print(f"[gpus] {error}")
        print(f"[gpus] would use {gpus or 'none'} for {len(todo)} object(s) "
              f"in {len(shard(todo, len(gpus))) if gpus and todo else 0} shard(s)")
        report.update(gpus=gpus, instances=records, timings_s=timer.as_dict())
        _write_reports(scene_dir, report, records, context, args)
        print(f"[done] dry run -- {len(todo)} object(s) prepared, SAM 3D not loaded")
        print(f"[out] {scene_dir}")
        return scene_dir
    if not todo:
        report.update(instances=records, timings_s=timer.as_dict())
        _write_reports(scene_dir, report, records, context, args)
        if report["n_existing"] == report["n_skipped"]:
            # Everything asked for is already on disk: a re-run of a finished
            # scene, which a pipeline script must be able to treat as success.
            print(f"[done] all {report['n_existing']} object(s) already built -- "
                  "nothing to do (--overwrite rebuilds them)")
            print(f"[out] {scene_dir / 'scene_info.json'}")
            return scene_dir
        print("[error] every object was skipped -- relax --min_area / --overwrite")
        return None

    # --- generate, one worker per GPU ---------------------------------------
    gpus = gpus_for(args)
    shards = shard(todo, len(gpus))
    gpus = gpus[:len(shards)]
    print(f"[gpus] {len(gpus)} worker(s): " + ", ".join(
        f"gpu{gpu} x{len(group)}" for gpu, group in zip(gpus, shards)))

    per_object, config, options = generate(shards, gpus, scene_dir, args, timer)

    # --- fold the results back into the per-object reports ------------------
    for record, result in per_object:
        record["generation"] = {
            "ok": result.get("ok", False), "seed": args.seed, "config": str(config),
            "options": options,
            "artifacts": result.get("artifacts", {}),
            "layout": result.get("layout", {}),
            "worker_timings_s": result.get("timings_s", {}),
            "error": result.get("error"),
        }

    ok = [record for record, _ in per_object if record["generation"]["ok"]]
    report.update(
        gpus=gpus,
        shards=[[record["dir"] for record in group] for group in shards],
        n_generated=len(ok), n_failed=len(per_object) - len(ok),
        instances=records, timings_s=timer.as_dict(),
    )
    _write_reports(scene_dir, report, records, context, args)

    for record in ok:
        print(f"[out] {Path(record['dir']) / 'asset.ply'}")
    print(f"[done] {len(ok)}/{len(per_object)} object(s) reconstructed on "
          f"{len(gpus)} GPU(s), {report['n_skipped']} skipped "
          f"({report['n_existing']} already built) -- {timer.as_dict()}")
    print(f"[out] {scene_dir / 'scene_info.json'}")
    return scene_dir if ok else None


def _write_reports(scene_dir, report, records, context, args):
    """The scene index, plus one `run_info.json` per prepared object."""
    write_json(Path(scene_dir) / "scene_info.json", report)
    for record in records:
        if record.get("dir") and not record.get("existing"):
            write_json(Path(record["dir"]) / "run_info.json",
                       object_report(record, context, args))


if __name__ == "__main__":
    sys.exit(0 if main(build_parser().parse_args()) is not None else 1)
