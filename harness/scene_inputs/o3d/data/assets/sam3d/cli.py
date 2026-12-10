"""The parts `segment_to_asset.py` and `batch_assets.py` share.

The two entry points differ only in which instances they reconstruct -- one, or all of
them -- so the flags, the segmentation call and the per-instance artifacts live here.
That is not only tidiness: a mask tuned with `--mask_close` on a single instance must
mean exactly the same thing when the batch runs it.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from o3d.data.objects import cutout as cutout_utils
from o3d.data.objects import masks as mask_utils
from o3d.data.objects import selection as selection_utils
from o3d.data.objects import visualization as viz
from o3d.data.objects.segmentation import Sam3Segmenter
from o3d.data.assets.sam3d import env as sam3d_env
from o3d.data.assets.sam3d import paths as sam3d_paths
from o3d.data.assets.sam3d import preview as preview_utils


# --- flags ---
def add_segmentation_args(parser):
    group = parser.add_argument_group("segmentation (SAM 3)")
    group.add_argument("--prompt", type=str, default="building", help="Phrase SAM 3 segments every instance of")
    group.add_argument("--sam_threshold", type=float, default=0.5, help="Detection confidence threshold")
    group.add_argument("--sam_checkpoint", type=str, default=None, help="Path to sam3.pt; default resolves from the HF cache")
    group.add_argument("--sam_version", type=str, default="sam3", choices=("sam3", "sam3.1"))
    group.add_argument("--sam_resolution", type=int, default=1008, help="Side SAM 3 resizes the image to internally")
    group.add_argument("--max_image_size", type=int, default=None, help="Downscale the long side before segmenting")
    group.add_argument("--box", type=float, nargs=4, action="append", default=None, metavar=("X0", "Y0", "X1", "Y1"), help="Positive box exemplar in px; repeatable")
    group.add_argument("--min_area_frac", type=float, default=0.001, help="Discard detections smaller than this share of the image")
    return group


def add_mask_args(parser):
    group = parser.add_argument_group("mask cleanup")
    group.add_argument("--no_fill_holes", action="store_true", help="Keep interior holes; they become tunnels in the asset")
    group.add_argument("--mask_components", type=str, default="prune", choices=mask_utils.COMPONENT_MODES, help="Disconnected blobs: prune, keep the largest, or keep all")
    group.add_argument("--min_component_frac", type=float, default=0.02, help="Blob size below which prune drops it")
    group.add_argument("--mask_close", type=int, default=0, help="Bridge occluder cuts up to N px wide")
    group.add_argument("--mask_erode", type=int, default=0, help="Shrink the mask by N px, dropping the background fringe")
    group.add_argument("--mask_dilate", type=int, default=0, help="Grow the mask by N px before eroding")
    group.add_argument("--mask_feather", type=int, default=0, help="Blur radius on cutout.png's alpha edge; inspection only")
    group.add_argument("--crop_margin", type=float, default=0.05, help="Fraction of the mask box kept around the cutout")
    return group


def add_generation_args(parser):
    group = parser.add_argument_group("generation (SAM 3D Objects)")
    group.add_argument("--sam3d_config", type=str, default=None, help="Path to the checkpoint's pipeline.yaml")
    group.add_argument("--sam3d_python", type=str, default=None, help=f"Interpreter of the sam3d-objects env (default {sam3d_env.DEFAULT_ENV_PREFIX})")
    group.add_argument("--seed", type=int, default=42)
    group.add_argument("--stage1_steps", type=int, default=None, help="Sparse-structure sampling steps")
    group.add_argument("--stage2_steps", type=int, default=None, help="Structured-latent sampling steps")
    group.add_argument("--no_layout_postprocess", action="store_true", help="Skip the render-based refinement of the pose")
    group.add_argument("--texture_baking", action="store_true", help="Bake a texture atlas instead of vertex colours")
    group.add_argument("--mesh_postprocess", action="store_true", help="Run upstream's mesh simplification on the GLB")
    group.add_argument("--no_pointmap", action="store_true", help="Do not save the pointmap SAM 3D conditioned on")
    group.add_argument("--no_video", action="store_true", help="Skip the turntable render")
    group.add_argument("--video_frames", type=int, default=120)
    group.add_argument("--compile", action="store_true", help="torch.compile the generators; only worth it for a batch")
    group.add_argument("--force_subprocess", action="store_true", help="Always hop to the sam3d-objects env")
    group.add_argument("--box_size_factor", type=float, default=preview_utils.SAM3D_BOX_SIZE_FACTOR, help="The checkpoint's crop factor around the mask")
    return group


def add_run_args(parser, default_name):
    group = parser.add_argument_group("run")
    group.add_argument("--name", type=str, default=default_name,
                       help="Sub-directory of output/ the run is written to")
    group.add_argument("--device", type=str, default="cuda")
    group.add_argument("--dry_run", action="store_true",
                       help="Segment and write the inspection images and the SAM 3D "
                            "inputs; never load SAM 3D")
    group.add_argument("--list_only", action="store_true",
                       help="Print the detections and stop (implies --dry_run)")
    return group


def generation_options(args):
    """The options dict the worker is handed."""
    return {
        "layout_postprocess": not args.no_layout_postprocess,
        "texture_baking": args.texture_baking,
        "mesh_postprocess": args.mesh_postprocess,
        "vertex_color": not args.texture_baking,
        "stage1_steps": args.stage1_steps,
        "stage2_steps": args.stage2_steps,
        "save_pointmap": not args.no_pointmap,
        "video": not args.no_video,
        "video_frames": args.video_frames,
        "compile": args.compile,
    }


# --- stages ---
def segment(image, args, timer=None):
    """Load SAM 3, prompt it, and return (segmenter, filtered detections). The load and
    the inference are timed separately: they differ by two orders of magnitude and
    only one is paid per image.
    """
    stage = timer or (lambda _name: nullcontext())

    with stage("sam3_load"):
        segmenter = Sam3Segmenter(
            checkpoint=args.sam_checkpoint,
            version=args.sam_version,
            device=args.device,
            confidence_threshold=args.sam_threshold,
            resolution=args.sam_resolution,
        )
    print(f"[sam3] checkpoint: {segmenter.checkpoint_path or '<hub download>'}")

    boxes = None
    if args.box:
        # SAM 3 exemplars are normalized to the image.
        boxes = [
            (x0 / image.width, y0 / image.height, x1 / image.width, y1 / image.height, True)
            for x0, y0, x1, y1 in args.box
        ]

    with stage("sam3_infer"):
        detections = segmenter.segment(image, args.prompt, boxes=boxes)
    detections = selection_utils.filter_detections(detections, min_area_frac=args.min_area_frac)
    print(f"[sam3] '{args.prompt}': {len(detections)} instance(s) above threshold "
          f"{args.sam_threshold} / min area {args.min_area_frac}")
    return segmenter, detections


def prepare_instance(image, detection, detections, args, results_dir, quiet=False):
    """Clean one detection's mask and write everything SAM 3D and a human need:
    `mask.png` (the model's input), `cutout.png` and the four per-instance `inspect/`
    images. Returns the report fragment describing them.
    """
    refined = mask_utils.refine_mask(
        detection.mask,
        fill=not args.no_fill_holes,
        components=args.mask_components,
        min_component_frac=args.min_component_frac,
        close_px=args.mask_close,
        erode=args.mask_erode,
        dilate=args.mask_dilate,
    )
    stats = mask_utils.mask_stats(detection.mask, refined)

    inspect_dir = sam3d_paths.get_inspect_dir(results_dir)
    Image.fromarray(refined.astype(np.uint8) * 255).save(results_dir / "mask.png")

    rgba, crop_box = cutout_utils.build_cutout(
        image, refined, feather=args.mask_feather, crop_margin=args.crop_margin
    )
    rgba.save(results_dir / "cutout.png")
    cutout_utils.checkerboard_preview(rgba).save(inspect_dir / "cutout_preview.png")
    viz.draw_selected_mask(image, refined, crop_box=crop_box).save(
        inspect_dir / "selected_mask.png")

    conditioning_rgb, conditioning_mask = preview_utils.conditioning_images(
        image, refined, box_size_factor=args.box_size_factor
    )
    conditioning_rgb.save(inspect_dir / "sam3d_input.png")
    conditioning_mask.save(inspect_dir / "sam3d_input_mask.png")
    box_coverage = preview_utils.coverage(refined, box_size_factor=args.box_size_factor)

    truncated = selection_utils.touches_border(refined)
    occlusion = selection_utils.occlusion_report(detection, detections)
    if not quiet:
        print(f"[mask] {stats['raw_area_px']} -> {stats['refined_area_px']} px "
              f"({stats['area_delta_frac']:+.1%}), components "
              f"{stats['n_components_raw']} -> {stats['n_components_refined']}")
        if truncated:
            print("[warn] the mask touches the image border -- the object is cut off in "
                  "view; SAM 3D will complete it, but its extent is a guess")
        if occlusion["n_overlapping"]:
            print(f"[warn] {occlusion['n_overlapping']} other instance(s) overlap "
                  f"{occlusion['overlap_frac']:.1%} of this mask -- likely occluders")
        if box_coverage < 0.9:
            print(f"[warn] only {box_coverage:.0%} of the conditioning crop is real "
                  "image; the rest is black padding outside the frame")

    return {
        "mask": stats,
        "crop_box_xyxy": [int(v) for v in crop_box],
        "conditioning_box_xyxy": [
            int(v) for v in preview_utils.crop_box(refined, args.box_size_factor)
        ],
        "quality": {
            "truncated_by_frame": truncated,
            "conditioning_box_coverage": box_coverage,
            **occlusion,
        },
    }


def write_frame_image(image, path, allow_link=False):
    """Write the frame SAM 3D sees into an instance directory. Every instance directory
    needs one, but in a batch it is the same file N times, so `allow_link` replaces
    the copies with symlinks. Off by default: a single run must not adopt a frame
    some earlier run left there.
    """
    path = Path(path)
    if path.is_symlink():
        path.unlink()
    shared = path.parent.parent / path.name
    if allow_link and shared.is_file():
        path.symlink_to(Path("..") / path.name)
    else:
        image.save(path)
