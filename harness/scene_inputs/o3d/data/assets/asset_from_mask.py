"""One nuScenes (scene, camera, object) -> one SAM 3D asset.

The segmentation has already been run over the whole sequence by
`segment_sequence.py` and reduced to one frame per object by `select_best_view.py`, so
this script only finds the two files SAM 3D needs and hands them over: the selected
mask, and the frame it was computed on. Which frame that is is not asked for -- the
selection left exactly one mask in the object folder, and its `<step>_` prefix *is* the
keyframe index, resolved against nuScenes with the dataroot and version the
segmentation run recorded.

The run directory holds the same files every other object-centric run does
(`sam3d/paths.py`); only the key differs -- the object suffixed with the camera it was
seen from -- and it sits under the scene's `assets/`, which keeps the objects apart
from what a scene run writes *about* them:

    output/<name>/<scene>/assets/<object>_<camera>/

`--lidar_in` replaces MoGe's predicted pointmap with the object's *measured* geometry:
the accumulated cloud is projected into the selected keyframe and the returns the mask
claims are splatted into a pointmap (`lidar_pointmap.py`). Three things follow. The runs
go to `assets_from_lidar/` rather than `assets/`, so an object's two reconstructions can
sit side by side. The returns are those of the lidar *instance* the mask voted for
rather than everything inside it, the cloud being sparse enough that a mask catches the
background between scan lines -- the election is sanity-checked, and `--lidar_source
mask` keeps every in-mask return outright. And an object the lidar never returned from,
or returned fewer than `--lidar_min_points` times, is skipped: falling back to MoGe
would quietly put a MoGe asset in a directory whose whole meaning is that it did not.
The returns are collected before any directory is written, so a skipped object leaves
nothing behind.

    python -m o3d.data.assets.asset_from_mask scene-0012 CAM_FRONT_RIGHT building_00
    python -m o3d.data.assets.asset_from_mask scene-0012 CAM_FRONT_RIGHT building_00 --lidar_in
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if p.name == "o3d").parent))

import numpy as np
from PIL import Image

from o3d.utils import paths as scene_paths
from o3d.utils.timing import Timer
from o3d.data.objects.segmentation import Detection, load_image
from o3d.data.assets import lidar_pointmap
from o3d.data.assets.sam3d import cli
from o3d.data.assets.sam3d import env as sam3d_env
from o3d.data.assets.sam3d import paths as sam3d_paths

# Where a scene's per-object runs live, below what is written about the scene.
ASSETS_DIRNAME = scene_paths.ASSETS

# ... and where they go when SAM 3D was conditioned on the lidar pointmap: two
# reconstructions of one object, not two versions of one reconstruction.
ASSETS_FROM_LIDAR_DIRNAME = scene_paths.ASSETS_FROM_LIDAR


def selection_dir(scene, name, seg_root=None):
    """The selection this run reconstructs from: the `segmentation_selected/` stage of
    the same scene directory, or `--seg_root` somewhere else entirely.
    """
    if seg_root:
        return scene_paths.repo_path(seg_root)
    return scene_paths.stage_dir(scene, scene_paths.SEGMENTATION_SELECTED, name)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Reconstruct one already-segmented nuScenes object with SAM 3D.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("scene", help="Scene name, e.g. scene-0012")
    parser.add_argument("camera", help="Camera channel, e.g. CAM_FRONT_RIGHT")
    parser.add_argument("asset", help="Object folder, e.g. building_00")

    group = parser.add_argument_group("inputs")
    group.add_argument("--seg_root", type=str, default=None,
                       help="The selection run to read (default: the "
                            "segmentation_selected/ stage of the same scene directory)")
    group.add_argument("--dataroot", type=str, default=None,
                       help="nuScenes dataroot (default: the one the segmentation used)")
    group.add_argument("--version", type=str, default=None,
                       help="nuScenes version (default: the one the segmentation used)")

    cli.add_mask_args(parser)
    lidar_pointmap.add_lidar_args(parser)
    cli.add_generation_args(parser)
    cli.add_run_args(parser, default_name="sam3d_assets")
    return parser


def asset_run_dir(name, scene, asset, camera, assets_dirname=ASSETS_DIRNAME):
    """Return (and create) the run directory for one object of one scene.

    Not `sam3d_paths.get_output_dir`, which keys a run by the source image -- here a
    60-character sample_data name whose only informative part is the camera. The frame
    is in `run_info.json` anyway, so the folder keeps just what tells two runs of one
    object apart:

        output/<name>/<scene>/assets/<asset>_<camera>/

    `assets_dirname` is the one thing a caller varies: `assets_from_lidar/` holds the
    runs SAM 3D was given a lidar pointmap for.
    """
    run_dir = scene_paths.scene_dir(scene, name) / assets_dirname / f"{asset}_{camera}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def selected_mask(seg_run, camera, asset):
    """(mask path, keyframe index) for the one selected view of an object. Whatever mask
    sits in the folder *is* the selection, and its `<ttt>_` prefix is the keyframe;
    more than one means a raw segmentation run, which is refused.
    """
    object_dir = Path(seg_run) / camera / asset
    masks = sorted(p for p in object_dir.glob(f"*_{asset}_mask.*")
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not masks:
        available = sorted(p.name for p in object_dir.parent.iterdir()) \
            if object_dir.parent.is_dir() else []
        raise SystemExit(f"no selected mask in {object_dir}\n"
                         f"objects available: {available or 'the camera directory does not exist'}")
    if len(masks) > 1:
        raise SystemExit(f"{object_dir} holds {len(masks)} masks "
                         f"({', '.join(p.name for p in masks)}); expected the single "
                         f"view select_best_view.py picked -- is --seg_root a raw "
                         f"segmentation run?")

    step = masks[0].name.split("_", 1)[0]
    if not step.isdigit():
        raise SystemExit(f"cannot read the keyframe index off {masks[0].name} "
                         f"(expected <ttt>_{asset}_mask.<ext>)")
    return masks[0], int(step)


def segmentation_run_info(seg_run):
    """(path, contents) of the run_info.json recording the nuScenes install.
    `select_best_view.py` copies the masks but not that file; its `selection.json`
    names the run they came from.
    """
    direct = Path(seg_run) / "run_info.json"
    if direct.is_file():
        return direct, json.loads(direct.read_text())

    selection = Path(seg_run) / "selection.json"
    if selection.is_file():
        source = json.loads(selection.read_text()).get("run")
        if source:
            inherited = Path(source) / "run_info.json"
            if inherited.is_file():
                return inherited, json.loads(inherited.read_text())
    return direct, {}


def resolve_image(scene_name, camera, frame_idx, dataroot, version, nusc=None):
    """The original nuScenes frame the mask was computed on. `nusc` is an already-open
    NuScenes, opening one costing tens of seconds on trainval.
    """
    from o3d.data.nuscenes_io import open_nuscenes, resolve_scene, scene_samples

    nusc = nusc or open_nuscenes(dataroot, version)
    samples = scene_samples(nusc, resolve_scene(nusc, scene_name))
    if not 0 <= frame_idx < len(samples):
        raise SystemExit(f"keyframe {frame_idx} out of range: {scene_name} has "
                         f"{len(samples)} keyframes (0..{len(samples) - 1})")
    sample_data = nusc.get("sample_data", samples[frame_idx]["data"][camera])
    return Path(dataroot) / sample_data["filename"]


def resolve_camera(scene_name, camera, frame_idx, dataroot, version, nusc=None):
    """The fully calibrated keyframe the mask was computed on -- `resolve_image` plus
    `cam_to_ref` and `K`, which is what the lidar cloud is projected through. Only
    the `--lidar_in` path needs it, and nuScenes is opened once for both.
    """
    from o3d.data.nuscenes_io import build_camera_frame, load_sequence, open_nuscenes

    nusc = nusc or open_nuscenes(dataroot, version)
    _, samples, global_to_ref = load_sequence(nusc, scene_name)
    if not 0 <= frame_idx < len(samples):
        raise SystemExit(f"keyframe {frame_idx} out of range: {scene_name} has "
                         f"{len(samples)} keyframes (0..{len(samples) - 1})")
    return build_camera_frame(nusc, samples[frame_idx], frame_idx, camera, global_to_ref)


def build_lidar_pointmap(args, camera_frame, mask, image_size, scene_lidar=None,
                         quiet=False):
    """(pointmap, normalized intrinsics, report) for one object, or (None, None, ...). A
    None pointmap is a decision, not a failure: with `--lidar_in` an object the lidar
    never measured is one this run has nothing to say about. `scene_lidar` is the
    cloud a whole-scene caller read once.
    """
    points, instance_ids, sources = (scene_lidar
                                     or lidar_pointmap.open_scene(args.scene, args))
    projection = lidar_pointmap.project(
        points, camera_frame, args, instance_ids=instance_ids, image_size=image_size)
    selection, info = lidar_pointmap.object_points(
        projection, mask, args, instance_ids=instance_ids,
        frame_idx=camera_frame.frame_idx, point_frames=points[:, 4].astype(np.int64),
    )
    pointmap, cam_xyz = lidar_pointmap.build(
        points, selection, camera_frame, image_size, radius=args.lidar_radius)
    intrinsics = lidar_pointmap.normalized_intrinsics(camera_frame, image_size)

    report = {**lidar_pointmap.stats(pointmap, cam_xyz, info), "sources": sources,
              "intrinsics_normalized": intrinsics.tolist(),
              "params": {"source": args.lidar_source, "points": args.lidar_points,
                         "dilate": args.lidar_dilate, "radius": args.lidar_radius,
                         "instance_growth": args.lidar_instance_growth,
                         "frame_window": args.lidar_frame_window,
                         "max_range": args.lidar_max_range,
                         "depth_cell": args.lidar_depth_cell}}
    enough = report["num_points"] >= args.lidar_min_points
    if not quiet:
        # `--lidar_source instance` is only as good as the identity the mask
        # voted for, so the vote count is printed.
        voted = (f" (lidar instance {info['instance_id']}, elected by "
                 f"{info['instance_votes']}/{info['labelled_votes']} of the labelled "
                 f"returns inside the mask)"
                 if info.get("instance_id") is not None and not info.get("fallback")
                 else "")
        print(f"[lidar] {sources['accumulated']}")
        print(f"[lidar] {info['projected']} return(s) in this view, "
              f"{info.get('in_mask', 0)} inside the mask -> "
              f"{report['num_points']} kept{voted}")
        if info.get("fallback"):
            print(f"[warn] --lidar_source instance fell back to the mask: "
                  f"{info['fallback']}")
        if enough:
            print(f"[lidar] pointmap covers {report['coverage_px']} px "
                  f"({report['coverage_frac']:.2%} of the frame), depth "
                  f"{report['depth_m']['min']}..{report['depth_m']['max']} m")
    return (pointmap, intrinsics, report) if enough else (None, None, report)


def load_mask(mask_path, image):
    """The saved mask as a bool array at the frame's resolution. The masks are JPEG,
    which is lossy on a binary image, hence the threshold.
    """
    mask_image = Image.open(mask_path).convert("L")
    if mask_image.size != image.size:
        mask_image = mask_image.resize(image.size, Image.Resampling.NEAREST)
    return np.asarray(mask_image) > 127


def main(args):
    timer = Timer()
    seg_run = selection_dir(args.scene, args.name, args.seg_root)

    # --- locate the mask, and with it the frame it was chosen from -----------
    mask_path, frame_idx = selected_mask(seg_run, args.camera, args.asset)

    # --- the nuScenes install the mask was computed on -----------------------
    run_info_path, run_info = segmentation_run_info(seg_run)
    dataroot = args.dataroot or run_info.get("dataroot")
    version = args.version or run_info.get("version")
    if not dataroot or not version:
        raise SystemExit(f"no dataroot/version in {run_info_path}; pass --dataroot/--version")

    from_lidar = lidar_pointmap.enabled(args)
    with timer("nuscenes"):
        # The lidar path needs the calibration too, off the same record.
        camera_frame = (resolve_camera(args.scene, args.camera, frame_idx, dataroot, version)
                        if from_lidar else None)
        image_path = (camera_frame.image_path if camera_frame is not None else
                      resolve_image(args.scene, args.camera, frame_idx, dataroot, version))
    if not image_path.is_file():
        raise SystemExit(f"nuScenes image not found: {image_path}")

    image = load_image(image_path)
    mask = load_mask(mask_path, image)
    print(f"[image] {image_path}  {image.width}x{image.height}  (keyframe {frame_idx:03d})")
    print(f"[mask]  {mask_path}  {int(mask.sum())} px "
          f"({mask.sum() / float(mask.size):.2%} of the frame)")
    if not mask.any():
        raise SystemExit("the mask is empty -- nothing to reconstruct")

    # --- the lidar this object is to be conditioned on ----------------------
    # Before the run directory: a skipped object leaves nothing behind.
    lidar_map, lidar_intrinsics, lidar_report = None, None, None
    if from_lidar:
        with timer("lidar"):
            lidar_map, lidar_intrinsics, lidar_report = build_lidar_pointmap(
                args, camera_frame, mask, (image.width, image.height))
        if lidar_map is None:
            print(f"[skip] {args.asset}_{args.camera}: {lidar_report['num_points']} lidar "
                  f"return(s), below --lidar_min_points {args.lidar_min_points} -- "
                  f"nothing to condition on, so nothing is generated")
            return None

    # --- run directory, and what SAM 3D is given ----------------------------
    # `prepare_instance` speaks Detection; the mask is chosen, so the score and
    # rank fields are placeholders.
    ys, xs = np.nonzero(mask)
    detection = Detection(
        index=0, score=1.0, prompt=args.asset,
        box=np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float),
        mask=mask,
    )
    results_dir = asset_run_dir(
        args.name, args.scene, args.asset, args.camera,
        assets_dirname=ASSETS_FROM_LIDAR_DIRNAME if from_lidar else ASSETS_DIRNAME)
    print(f"[out] {results_dir}")

    instance = cli.prepare_instance(image, detection, [detection], args, results_dir)
    cli.write_frame_image(image, results_dir / "image.png")

    pointmap_path = None
    if from_lidar:
        pointmap_path = lidar_pointmap.save(
            results_dir / lidar_pointmap.POINTMAP_FILENAME, lidar_map, lidar_report,
            intrinsics=lidar_intrinsics)
        lidar_report["inspect"] = lidar_pointmap.write_inspect(
            sam3d_paths.get_inspect_dir(results_dir), image, lidar_map, mask,
            crop_box=instance["conditioning_box_xyxy"])
        print(f"[lidar] {pointmap_path}")

    report = {
        "scene": args.scene, "camera": args.camera, "frame_idx": frame_idx,
        "asset": args.asset, "image": str(image_path), "mask_source": str(mask_path),
        "image_size": [image.width, image.height],
        "generator": "sam3d-objects",
        "conditioning": "lidar" if from_lidar else "moge",
        "lidar": lidar_report,
        "pointmap_input": str(pointmap_path) if pointmap_path else None,
        "segmentation_run": str(run_info_path),
        # So `place_asset.py` knows which nuScenes install to open.
        "dataroot": dataroot, "version": version,
        **instance,
        "generation": None,
    }

    if args.list_only or args.dry_run:
        report["timings_s"] = timer.as_dict()
        _write_report(results_dir, report)
        print("[done] dry run -- SAM 3D inputs and inspect/ written, SAM 3D not loaded")
        return results_dir

    # --- generate -----------------------------------------------------------
    from o3d.data.assets.sam3d.generation import Sam3dError, run_sam3d

    config = sam3d_env.resolve_config(args.sam3d_config)
    print(f"[sam3d] checkpoint: {config}")
    options = cli.generation_options(args)

    try:
        with timer("sam3d"):
            result = run_sam3d(
                results_dir / "image.png", results_dir / "mask.png", results_dir,
                config=config, python=args.sam3d_python, seed=args.seed,
                options=options, force_subprocess=args.force_subprocess,
                pointmap=pointmap_path,
            )
    except Sam3dError as error:
        print(f"[error] SAM 3D generation failed: {error}")
        report["generation"] = {"ok": False, "error": str(error)}
        report["timings_s"] = timer.as_dict()
        _write_report(results_dir, report)
        return None

    report["generation"] = {
        "ok": True, "seed": args.seed, "config": str(config), "options": options,
        "artifacts": result.get("artifacts", {}),
        "layout": result.get("layout", {}),
        "worker_timings_s": result.get("timings_s", {}),
    }
    report["timings_s"] = timer.as_dict()
    _write_report(results_dir, report)

    for kind, path in result.get("artifacts", {}).items():
        print(f"[out] {kind}: {results_dir / path}")
    print(f"[done] {timer.as_dict()}")
    return results_dir


def _write_report(results_dir, report):
    with open(Path(results_dir) / "run_info.json", "w") as handle:
        json.dump(report, handle, indent=2)


if __name__ == "__main__":
    sys.exit(0 if main(build_parser().parse_args()) is not None else 1)
