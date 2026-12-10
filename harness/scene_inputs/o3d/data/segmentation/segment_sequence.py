"""Segment every object, in every camera, over a whole nuScenes sequence.

    scene --[keyframes x cameras]--> images
          --[SAM 3 video tracking, one pass per phrase]--> objects with stable ids
          --> <the scene's segmentation stage>/<camera>/<object>/<frames>

It stops at the masks, what it produces being segmentation data rather than geometry,
and writes into the scene's own output directory as the pipeline's first stage, so the
masks sit next to the selection, the lidar instances and the assets made from them.
`--name` moves the whole scene directory, not this stage alone.

The output is grouped by object rather than by frame, which only means anything if an
object keeps its identity between frames -- so the default mode is SAM 3's *video*
tracker, not the per-frame image model. `--mode per_frame` gives the frame-level
behaviour instead, where the number in `car_02` is a per-frame detection rank.

Each (object, frame) pair is written twice: the mask at full frame size, which is the
artifact and still says *where* in the frame the object was, and a cutout cropped to the
object, which is for looking at.

    python -m o3d.data.segmentation.segment_sequence scene-0103
    python -m o3d.data.segmentation.segment_sequence scene-0103 --cameras CAM_FRONT \
        --objects car truck bus --max_frames 10
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if p.name == "o3d").parent))

import numpy as np
from PIL import Image

from o3d.utils import paths as scene_paths
from o3d.data.objects import masks as mask_utils
from o3d.data.nuscenes_io import (
    camera_channels,
    collect_frames,
    load_sequence,
    open_nuscenes,
)
from o3d.data.segmentation import inspect_video
from o3d.data.segmentation import outputs as out_utils
from o3d.data.segmentation import tracking

DEFAULT_DATAROOT = str(scene_paths.machine.path("datasets_root") / "nuscenes" / "mini")
DEFAULT_VERSION = "v1.0-mini"

#: The ten nuScenes detection classes, phrased the way SAM 3 wants them.
# DEFAULT_OBJECTS = (
#     "car",
#     "truck",
#     "bus",
#     "trailer",
#     "construction vehicle",
#     "pedestrian",
#     "motorcycle",
#     "bicycle",
#     "traffic cone",
#     "barrier",
# )

DEFAULT_OBJECTS = (
    "building",
    "house",
    "tree",
    "pole",
    "traffic light",
    "traffic sign",
    "road",
    "car",
    "truck",
    "bus",
    "trailer",
    "construction vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic cone",
    "barrier",
    "fence",
    "fire hydrant",
)

BACKGROUNDS = {"black": (0, 0, 0), "white": (255, 255, 255), "grey": (128, 128, 128)}


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("sequence", help="Scene name or log name")
    parser.add_argument("--name", "--experiment", dest="name", default=scene_paths.DEFAULT_RUN, help="Run directory under output/; the scene is the resolved name")

    data = parser.add_argument_group("nuScenes")
    data.add_argument("--dataroot", default=DEFAULT_DATAROOT)
    data.add_argument("--version", default=DEFAULT_VERSION)
    data.add_argument("--cameras", nargs="+", default=None, metavar="CHANNEL", help="Cameras to segment (default: the data's)")
    data.add_argument("--frames", type=int, nargs="+", default=None, help="Keyframe indices to segment; default the whole scene")
    data.add_argument("--frame_stride", type=int, default=1, help="Take every Nth keyframe; ignored with --frames")
    data.add_argument("--max_frames", type=int, default=None, help="Stop after this many keyframes")

    what = parser.add_argument_group("what to segment")
    what.add_argument("--objects", "--prompts", dest="objects", nargs="+", default=list(DEFAULT_OBJECTS), metavar="PHRASE", help="Open-vocabulary phrases, one folder family each")
    what.add_argument("--mode", default="track", choices=("track", "per_frame"), help="Video tracking with stable ids, or per-frame detection ranks")
    what.add_argument("--prompt_frame", type=int, default=0, help="Keyframe the tracker is prompted on; it propagates both ways")

    sam = parser.add_argument_group("SAM 3")
    sam.add_argument("--sam_threshold", type=float, default=0.5, help="Detection/output confidence threshold")
    sam.add_argument("--sam_checkpoint", default=None, help="Path to sam3.pt; default resolves from the HF cache")
    sam.add_argument("--sam_version", default="sam3", choices=("sam3", "sam3.1"))
    sam.add_argument("--sam_resolution", type=int, default=1008, help="Side the image model resizes to; per_frame only")
    sam.add_argument("--gpus", type=int, nargs="+", default=None, help="GPU ids for the tracker")
    sam.add_argument("--offload_video_to_cpu", action="store_true", help="Keep decoded frames in host memory: slower, but leaves the GPU to the model")

    keep = parser.add_argument_group("filtering and mask cleanup")
    keep.add_argument("--min_area_px", type=int, default=64, help="Drop masks smaller than this many pixels")
    keep.add_argument("--min_area_frac", type=float, default=0.0, help="Drop masks below this fraction of the frame")
    keep.add_argument("--min_frames", type=int, default=1, help="Discard objects seen in fewer frames than this")
    keep.add_argument("--fill_holes", action="store_true", help="Fill interior holes in every mask")
    keep.add_argument("--mask_components", default="all", choices=mask_utils.COMPONENT_MODES, help="Keep all blobs, prune the small ones, or keep the largest")
    keep.add_argument("--min_component_frac", type=float, default=0.02, help="Blob size below which --mask_components prune drops it")

    render = parser.add_argument_group("output")
    render.add_argument("--mask_format", default="jpg", choices=("jpg", "png"), help="JPEG for the layout, PNG for a mask read back by code")
    render.add_argument("--crop_margin", type=float, default=0.05, help="Fraction of the object's box kept around the cutout")
    render.add_argument("--cutout_background", default="black", choices=tuple(BACKGROUNDS), help="What replaces the scene outside the mask")
    render.add_argument("--jpeg_quality", type=int, default=95)
    render.add_argument("--no_overlays", action="store_true", help="Skip the inspect video of the run")
    render.add_argument("--keep_frames", action="store_true", help="Keep the staged symlink folders the video loader reads")
    render.add_argument("--overwrite", action="store_true", help="Clear each camera's directory first")
    render.add_argument("--dry_run", action="store_true", help="Resolve the scene, print the plan, load nothing")
    return parser


# --- helpers ---
class ImageCache:
    """Frames are revisited once per phrase; hold the last one decoded."""

    def __init__(self):
        self._path = None
        self._image = None

    def get(self, path):
        path = Path(path)
        if path != self._path:
            self._image = Image.open(path).convert("RGB")
            self._path = path
        return self._image


class Timings(dict):
    def record(self, key, seconds):
        self[key] = round(self.get(key, 0.0) + seconds, 2)


def select_frame_indices(n_keyframes, args):
    if args.frames is not None:
        indices = list(args.frames)
        for index in indices:
            if not 0 <= index < n_keyframes:
                raise SystemExit(f"Keyframe {index} out of range (0..{n_keyframes - 1})")
    else:
        indices = list(range(0, n_keyframes, max(args.frame_stride, 1)))
    if args.max_frames is not None:
        indices = indices[:args.max_frames]
    if not indices:
        raise SystemExit("No keyframes selected")
    return indices


def clean_mask(mask, args):
    if not args.fill_holes and args.mask_components == "all":
        return np.asarray(mask, dtype=bool)
    return mask_utils.refine_mask(
        mask,
        fill=args.fill_holes,
        components=args.mask_components,
        min_component_frac=args.min_component_frac,
    )


def keep_mask(mask, args):
    area = int(mask.sum())
    return area >= args.min_area_px and area >= args.min_area_frac * mask.size


# --- writing ---
def write_instance(image, instance, mask, exp_dir, channel, frame_idx, args):
    """The two files of one (object, frame), plus the record describing them."""
    name = out_utils.object_name(instance.prompt, instance.object_id)
    stem = f"{out_utils.time_step(frame_idx)}_{name}"
    obj_dir = out_utils.object_dir(exp_dir, channel, name)

    mask_path = obj_dir / f"{stem}_mask.{args.mask_format}"
    cutout_path = obj_dir / f"{stem}.jpg"
    out_utils.save_mask(mask, mask_path, quality=args.jpeg_quality)
    out_utils.save_cutout(
        image, mask, cutout_path,
        crop_margin=args.crop_margin,
        background=BACKGROUNDS[args.cutout_background],
        quality=args.jpeg_quality,
    )

    area = int(mask.sum())
    return name, {
        "frame_idx": int(frame_idx),
        "time_step": out_utils.time_step(frame_idx),
        "score": round(float(instance.score), 4),
        "box_xyxy": [int(v) for v in out_utils.mask_box(mask)],
        "area_px": area,
        "area_frac": round(area / float(mask.size), 6),
        "mask": mask_path.name,
        "cutout": cutout_path.name,
    }


def record_instance(records, name, instance, appearance):
    entry = records.setdefault(name, {
        "object": name,
        "prompt": instance.prompt,
        "object_id": int(instance.object_id),
        "appearances": [],
    })
    entry["appearances"].append(appearance)


def finalize_camera(exp_dir, channel, records, frames, args):
    """Write the per-object and per-camera reports, dropping objects that are too rare.
    Returns the objects that survived, keyed by name.
    """
    kept = {}
    for name, entry in sorted(records.items()):
        appearances = sorted(entry["appearances"], key=lambda a: a["frame_idx"])
        if args.mode == "track" and len(appearances) < args.min_frames:
            _remove_object(exp_dir, channel, name)
            continue
        entry["appearances"] = appearances
        entry["n_frames"] = len(appearances)
        entry["first_frame"] = appearances[0]["frame_idx"]
        entry["last_frame"] = appearances[-1]["frame_idx"]
        entry["mean_score"] = round(
            float(np.mean([a["score"] for a in appearances])), 4)
        entry["max_area_px"] = max(a["area_px"] for a in appearances)
        out_utils.write_json(
            out_utils.object_dir(exp_dir, channel, name) / "object_info.json", entry)
        kept[name] = entry

    out_utils.write_json(out_utils.camera_dir(exp_dir, channel) / "objects.json", {
        "channel": channel,
        "mode": args.mode,
        "frames": [
            {"frame_idx": frame.frame_idx,
             "time_step": out_utils.time_step(frame.frame_idx),
             "timestamp": frame.timestamp,
             "sample_token": frame.sample_token,
             "image": str(frame.image_path)}
            for frame in frames
        ],
        "n_objects": len(kept),
        "objects": [
            {k: v for k, v in entry.items() if k != "appearances"}
            for entry in kept.values()
        ],
    })
    return kept


def prepare_camera_dir(exp_dir, channel, args):
    """Start a camera from a known state, or say plainly that we are not. Object folders
    are named after tracker ids, and a rerun with different settings produces
    different ids, so without `--overwrite` the directory holds two runs at once.
    """
    path = out_utils.camera_dir(exp_dir, channel, create=False)
    if not path.exists() or not any(path.iterdir()):
        return
    if args.overwrite:
        shutil.rmtree(path)
        return
    print(f"  [warn] {path} is not empty; objects from an earlier run that this "
          "one does not find will be left in place (pass --overwrite to clear it)")


def _remove_object(exp_dir, channel, name):
    path = out_utils.object_dir(exp_dir, channel, name, create=False)
    if path.exists():
        shutil.rmtree(path)


# --- the two modes ---
def segment_camera_tracked(segmenter, exp_dir, channel, frames, images, args, timings):
    """One video session per camera, one propagation per phrase."""
    staged = tracking.stage_frames(
        [frame.image_path for frame in frames], Path(exp_dir) / "_frames" / channel)

    start = time.time()
    session = segmenter.open_video(staged)
    timings.record("video_load_s", time.time() - start)

    records = {}
    try:
        for prompt in args.objects:
            start = time.time()
            n_written = 0
            for position, instances in segmenter.track(
                session, prompt, prompt_frame=args.prompt_frame
            ):
                frame = frames[position]
                for instance in instances:
                    mask = clean_mask(instance.mask, args)
                    if not keep_mask(mask, args):
                        continue
                    name, appearance = write_instance(
                        images.get(frame.image_path), instance, mask,
                        exp_dir, channel, frame.frame_idx, args)
                    record_instance(records, name, instance, appearance)
                    n_written += 1
            timings.record("track_s", time.time() - start)
            n_objects = sum(1 for e in records.values() if e["prompt"] == prompt)
            print(f"    {prompt:>22}: {n_objects:3d} object(s), {n_written:4d} mask(s)")
    finally:
        segmenter.close_video(session)
    return records


def segment_camera_per_frame(segmenter, exp_dir, channel, frames, images, args, timings):
    """No tracker: every frame segmented on its own, phrases sharing the backbone."""
    records = {}
    counts = {prompt: 0 for prompt in args.objects}
    for frame in frames:
        start = time.time()
        for prompt, instances in segmenter.segment_frame(frame.image_path, args.objects):
            for instance in instances:
                mask = clean_mask(instance.mask, args)
                if not keep_mask(mask, args):
                    continue
                name, appearance = write_instance(
                    images.get(frame.image_path), instance, mask,
                    exp_dir, channel, frame.frame_idx, args)
                record_instance(records, name, instance, appearance)
                counts[prompt] += 1
        timings.record("segment_s", time.time() - start)
    for prompt, count in counts.items():
        print(f"    {prompt:>22}: {count:4d} mask(s)")
    return records


# --- main ---
def main(args):
    timings = Timings()

    start = time.time()
    nusc = open_nuscenes(args.dataroot, args.version)
    timings.record("nuscenes_s", time.time() - start)

    # The calibration `collect_frames` returns is unused here, but resolving the
    # sample tokens and image paths the same way keeps the runs comparable.
    scene, samples, _ = load_sequence(nusc, args.sequence)
    args.cameras = args.cameras or camera_channels(nusc)
    # `sequence` may be a log name, and the scene directory is keyed by scene.
    exp_dir = out_utils.experiment_dir(scene["name"], args.name)
    frame_indices = select_frame_indices(len(samples), args)
    frames_by_camera = {
        channel: collect_frames(nusc, args.sequence, [channel], frame_indices)[0]
        for channel in args.cameras
    }

    print(f"[scene] {scene['name']}  {len(samples)} keyframe(s), "
          f"segmenting {len(frame_indices)}: {frame_indices[0]}..{frame_indices[-1]}")
    print(f"[cameras] {', '.join(args.cameras)}")
    print(f"[objects] {', '.join(args.objects)}")
    print(f"[mode] {args.mode}")
    print(f"[out] {exp_dir}")

    report = {
        "run": args.name,
        "sequence": args.sequence,
        "scene": {"name": scene["name"], "token": scene["token"],
                  "description": scene.get("description", "")},
        "dataroot": args.dataroot,
        "version": args.version,
        "cameras": list(args.cameras),
        "objects": list(args.objects),
        "mode": args.mode,
        "frame_indices": frame_indices,
        "n_keyframes": len(samples),
        "sam_threshold": args.sam_threshold,
        "min_area_px": args.min_area_px,
        "min_area_frac": args.min_area_frac,
        "min_frames": args.min_frames,
        "mask_format": args.mask_format,
        "layout": "<camera>/<object>/<time_step>_<object>[_mask].<ext>",
    }

    if args.dry_run:
        report["dry_run"] = True
        report["images"] = {
            channel: [str(frame.image_path) for frame in frames]
            for channel, frames in frames_by_camera.items()
        }
        out_utils.write_json(exp_dir / "run_info.json", report)
        n_images = sum(len(f) for f in frames_by_camera.values())
        print(f"[done] dry run -- {n_images} image(s) x {len(args.objects)} phrase(s), "
              "SAM 3 not loaded")
        return exp_dir

    start = time.time()
    if args.mode == "track":
        segmenter = tracking.SequenceTracker(
            checkpoint=args.sam_checkpoint, version=args.sam_version,
            score_threshold=args.sam_threshold, gpus=args.gpus,
            offload_video_to_cpu=args.offload_video_to_cpu,
        )
    else:
        segmenter = tracking.FrameSegmenter(
            checkpoint=args.sam_checkpoint, version=args.sam_version,
            score_threshold=args.sam_threshold, resolution=args.sam_resolution,
        )
    timings.record("sam3_load_s", time.time() - start)
    print(f"[sam3] checkpoint: {segmenter.checkpoint_path or '<hub download>'}")
    report["sam_checkpoint"] = segmenter.checkpoint_path

    cameras = {}
    try:
        for channel in args.cameras:
            frames = frames_by_camera[channel]
            print(f"[{channel}] {len(frames)} frame(s)")
            prepare_camera_dir(exp_dir, channel, args)
            images = ImageCache()
            if args.mode == "track":
                records = segment_camera_tracked(
                    segmenter, exp_dir, channel, frames, images, args, timings)
            else:
                records = segment_camera_per_frame(
                    segmenter, exp_dir, channel, frames, images, args, timings)

            kept = finalize_camera(exp_dir, channel, records, frames, args)
            cameras[channel] = {
                "n_frames": len(frames),
                "n_objects": len(kept),
                "n_masks": sum(len(e["appearances"]) for e in kept.values()),
                "objects": sorted(kept),
            }
            print(f"  -> {cameras[channel]['n_objects']} object(s), "
                  f"{cameras[channel]['n_masks']} mask(s)")
    finally:
        segmenter.unload()
        if not args.keep_frames:
            _cleanup_staging(exp_dir)

    if not args.no_overlays:
        # One video of every camera this run holds, rather than a folder of overlay
        # frames per camera: it is read as one moment of the drive at a time.
        start = time.time()
        inspect_video.write_video(exp_dir)
        timings.record("overlays_s", time.time() - start)

    report["cameras_summary"] = cameras
    report["n_objects"] = sum(c["n_objects"] for c in cameras.values())
    report["n_masks"] = sum(c["n_masks"] for c in cameras.values())
    report["timings_s"] = dict(timings)
    out_utils.write_json(exp_dir / "run_info.json", report)

    print(f"[done] {report['n_objects']} object(s), {report['n_masks']} mask(s) "
          f"across {len(cameras)} camera(s) -- {dict(timings)}")
    print(f"[out] {exp_dir}")
    return exp_dir


def _cleanup_staging(exp_dir):
    staging = Path(exp_dir) / "_frames"
    if staging.exists():
        shutil.rmtree(staging)


if __name__ == "__main__":
    sys.exit(0 if main(build_parser().parse_args()) is not None else 1)
