"""The SAM 3D Objects generation stage. Runs **inside the sam3d-objects env**.

Invoked by `generation.run_sam3d` / `run_sam3d_batch`, normally as a subprocess, with a
JSON request naming the image, the mask(s) and the output directory. A request may carry
an `items` list -- every object in one frame, reconstructed with the weights loaded
once. Deliberately standalone: it imports nothing from the rest of the repo, so it stays
runnable under an interpreter that knows nothing about it.

    python o3d/data/assets/sam3d/sam3d_worker.py --request run/sam3d/request.json
    python o3d/data/assets/sam3d/sam3d_worker.py --image image.png --mask mask.png \
        --output_dir out/

SAM 3D wants the whole frame plus a full-resolution mask, not a cutout. It runs MoGe
over the image for a pointmap, crops a 1.2x square box around the mask for the shape
branch, and returns the object both in its own canonical frame (the asset) and as a
pose/scale mapping it back into the camera (`layout.json`) -- the piece the TRELLIS path
never had, and what putting completed buildings back into the scene needs.

An item may name a `pointmap` .npz, in which case MoGe is not run and the map in the file
is what conditions the generator (see `lidar_pointmap.py`). It must be (H, W, 3) in
PyTorch3D camera space, NaN where nothing was measured. If the file also carries
normalized `intrinsics`, they replace the ones the pipeline would infer from the map --
which it can only do well for a dense one.

The pipeline is instantiated straight from the checkpoint's `pipeline.yaml`, without
upstream's gradio / kaolin / matplotlib imports, which are for its notebook UI.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

# Both must be set before `sam3d_objects` is imported, as upstream does.
os.environ.setdefault("LIDRA_SKIP_INIT", "true")
if "CONDA_PREFIX" in os.environ:
    os.environ.setdefault("CUDA_HOME", os.environ["CONDA_PREFIX"])

DEFAULT_STEM = "asset"


# --- pipeline ---
def use_gsplat_backend():
    """Make the gaussian rasterizer default to gsplat instead of `inria`, which is not
    built in this env. Most callers name a backend, but `to_glb`'s texture baking
    does not, so patching the module attribute fixes every path that forgot to.
    """
    from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils

    if getattr(render_utils.render_frames, "_gsplat_default", False):
        return
    original = render_utils.render_frames

    def render_frames(sample, extrinsics, intrinsics, options=None, *args, **kwargs):
        options = {"backend": "gsplat", **(options or {})}
        return original(sample, extrinsics, intrinsics, options, *args, **kwargs)

    render_frames._gsplat_default = True
    render_utils.render_frames = render_frames


def check_options(options):
    """Reject the export options this env cannot honour, before anything is sampled --
    the failure they prevent costs a full generation pass per object.
    """
    import importlib.util

    problems = []
    if options.get("mesh_postprocess"):
        if importlib.util.find_spec("nvdiffrast") is None:
            problems.append(
                "mesh_postprocess needs nvdiffrast (to_glb fills holes through "
                "utils3d.torch.RastContext, and pipeline.run gives no way to turn "
                "hole filling off), which is not installed in this env"
            )
    if options.get("texture_baking"):
        if importlib.util.find_spec("xatlas") is None:
            problems.append("texture_baking needs xatlas to parametrize the mesh")
        if (importlib.util.find_spec("gsplat") is None
                and importlib.util.find_spec("diff_gaussian_rasterization") is None):
            problems.append("texture_baking needs a gaussian rasterizer to render "
                            "the views it bakes from; neither gsplat nor "
                            "diff_gaussian_rasterization is installed")
    if problems:
        raise RuntimeError("; ".join(problems))


def build_pipeline(config_path, compile_model=False, rendering_engine="pytorch3d"):
    """Instantiate `InferencePipelinePointMap` from a checkpoint's pipeline.yaml, whose
    directory is the workspace its relative `*.ckpt` entries resolve against.
    `compile_model` pays ~10 min of autotuning for a faster steady state, worth it
    for a batch and never for one run; "pytorch3d" avoids nvdiffrast, not built here.
    """
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    import sam3d_objects  # noqa: F401  -- registers the hydra targets

    config = OmegaConf.load(config_path)
    config.rendering_engine = rendering_engine
    config.compile_model = compile_model
    config.workspace_dir = os.path.dirname(os.path.abspath(config_path))
    return instantiate(config)


def load_inputs(image_path, mask_path):
    """Read the frame and its mask as SAM 3D wants them: (H, W, 3) u8, (H, W) bool."""
    import numpy as np
    from PIL import Image

    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    if mask.shape != image.shape[:2]:
        raise ValueError(
            f"mask {mask.shape} does not match image {image.shape[:2]} -- SAM 3D "
            "needs the mask at the frame's own resolution"
        )
    if not mask.any():
        raise ValueError("mask is empty -- nothing to reconstruct")
    return image, mask


#: The frame `pipeline.run(pointmap=...)` takes a supplied pointmap to be in --
#: it skips its own `camera_to_pytorch3d_camera` rotation for one it is handed.
POINTMAP_CONVENTION = "pytorch3d_camera"


def load_pointmap(path):
    """(pointmap, intrinsics) of a supplied pointmap file, as `run` wants them. The
    convention is checked rather than assumed: getting it wrong costs a full pass and
    returns a plausible-looking mirrored object.
    """
    import numpy as np
    import torch

    data = np.load(path)
    convention = str(data["convention"]) if "convention" in data.files else None
    if convention is not None and convention != POINTMAP_CONVENTION:
        raise ValueError(
            f"{path} is in the {convention!r} frame; this pipeline takes a "
            f"pointmap in {POINTMAP_CONVENTION!r}"
        )
    pointmap = np.asarray(data["pointmap"], dtype=np.float32)
    if pointmap.ndim != 3 or pointmap.shape[-1] != 3:
        raise ValueError(f"{path} holds a {pointmap.shape} pointmap; expected (H, W, 3)")
    if not np.isfinite(pointmap).any():
        raise ValueError(f"{path} has no finite point -- nothing to condition on")

    intrinsics = None
    if "intrinsics" in data.files:
        intrinsics = np.asarray(data["intrinsics"], dtype=np.float32)
        if intrinsics.shape != (3, 3):
            raise ValueError(f"{path} holds {intrinsics.shape} intrinsics; expected (3, 3)")
        intrinsics = torch.from_numpy(intrinsics)
    return torch.from_numpy(pointmap), intrinsics


@contextmanager
def supplied_intrinsics(pipeline, intrinsics):
    """Run the pipeline with `intrinsics` in place of the ones it would infer. That
    inference is MoGe's, written for a dense map of the whole frame, and a sparse map
    of one object gives it nothing to work with. Wrapping the method keeps this a
    property of the *request*.
    """
    if intrinsics is None:
        yield
        return

    original = pipeline.compute_pointmap

    def compute_pointmap(image, pointmap=None):
        result = original(image, pointmap)
        if pointmap is not None:
            result["intrinsics"] = intrinsics.to(result["pointmap"].device)
        return result

    pipeline.compute_pointmap = compute_pointmap
    try:
        yield
    finally:
        pipeline.compute_pointmap = original


def generate(pipeline, image, mask, seed=42, options=None, pointmap=None,
             intrinsics=None):
    """Run the pipeline on one (frame, mask) pair and return its output dict."""
    import numpy as np

    options = options or {}
    # The mask travels as the alpha channel, as a plain uint8, so 0/255 here.
    alpha = mask.astype(np.uint8) * 255
    with supplied_intrinsics(pipeline, intrinsics):
        return pipeline.run(
            image,
            alpha,
            pointmap=pointmap,
            seed=seed,
            stage1_only=False,
            with_mesh_postprocess=options.get("mesh_postprocess", False),
            with_texture_baking=options.get("texture_baking", False),
            with_layout_postprocess=options.get("layout_postprocess", True),
            use_vertex_color=options.get("vertex_color", True),
            stage1_inference_steps=options.get("stage1_steps"),
            stage2_inference_steps=options.get("stage2_steps"),
        )


# --- artifacts ---
def _as_list(value):
    """Tensor/array/scalar -> plain JSON-able Python."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def save_layout(output, path):
    """Write the object's pose and scale in the camera frame. `rotation` is a w-first
    quaternion taking the asset's canonical frame to the camera's, `translation` is
    in the pointmap's metric units, `scale` is isotropic; `iou` says how well the
    placed asset re-projects onto the mask.
    """
    layout = {
        key: _as_list(output[key])
        for key in (
            "rotation",
            "translation",
            "scale",
            "translation_scale",
            "downsample_factor",
            "iou",
            "iou_before_optim",
            "optim_accepted",
        )
        if key in output and output[key] is not None
    }
    with open(path, "w") as handle:
        json.dump(layout, handle, indent=2)
    return layout


def save_pointmap(output, path):
    """Save the MoGe pointmap SAM 3D conditioned on, with its colours."""
    import numpy as np

    np.savez_compressed(
        path,
        pointmap=output["pointmap"].numpy().astype(np.float32),
        colors=output["pointmap_colors"].numpy().astype(np.float32),
    )


def _link_shared(path, shared_path, write):
    """Point `path` at `shared_path`, writing the shared file the first time."""
    shared_path.parent.mkdir(parents=True, exist_ok=True)
    if not shared_path.exists():
        write(shared_path)
    if path.is_symlink() or path.exists():
        path.unlink()
    path.symlink_to(os.path.relpath(shared_path, path.parent))


def _normalize_gaussian(gaussian):
    """Recentre/rescale a splat to the unit cube, for rendering only. Opacity > 0.9
    selects the gaussians carrying the surface, so a few stray blobs cannot shrink
    the object to a dot.
    """
    from copy import deepcopy

    import torch

    gaussian = deepcopy(gaussian)
    xyz, scaling = gaussian.get_xyz, gaussian.get_scaling
    active = (gaussian.get_opacity > 0.9).squeeze()
    if active.sum() < 8:  # degenerate splat: leave it as it is
        return gaussian

    extent = (xyz[active].max(dim=0)[0] - xyz[active].min(dim=0)[0]).max()
    xyz = xyz / extent
    center = (
        torch.min(xyz[active], dim=0)[0] + torch.max(xyz[active], dim=0)[0]
    ) / 2
    gaussian.from_xyz(xyz - center)
    gaussian.from_scaling(scaling / extent)
    gaussian.mininum_kernel_size /= extent.item()
    return gaussian


def render_turntable(gaussian, resolution=512, num_frames=120, radius=2.0, fov=40.0):
    """Orbit the object and return the frames -- the check that the back exists."""
    import math

    import torch
    import utils3d
    from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils

    gaussian = _normalize_gaussian(gaussian)
    extrinsics, intrinsics = [], []
    for i in range(num_frames):
        yaw = torch.tensor(2 * math.pi * i / num_frames).cuda()
        pitch = torch.tensor(math.radians(15.0)).cuda()
        origin = (
            torch.stack(
                [
                    torch.sin(yaw) * torch.cos(pitch),
                    torch.sin(pitch),
                    torch.cos(yaw) * torch.cos(pitch),
                ]
            )
            * radius
        )
        extrinsics.append(
            utils3d.torch.extrinsics_look_at(
                origin,
                torch.zeros(3).float().cuda(),
                torch.tensor([0.0, 1.0, 0.0]).cuda(),
            )
        )
        intrinsics.append(
            utils3d.torch.intrinsics_from_fov_xy(
                torch.deg2rad(torch.tensor(fov)).cuda(),
                torch.deg2rad(torch.tensor(fov)).cuda(),
            )
        )

    return render_utils.render_frames(
        gaussian,
        extrinsics,
        intrinsics,
        {"resolution": resolution, "bg_color": (0, 0, 0), "backend": "gsplat"},
        verbose=False,
    )["color"]


def write_video(path, frames, fps=30):
    """Write an mp4 if a video writer is available; return whether it worked. A missing
    video never fails a run -- the contact sheet answers the same question.
    """
    import imageio

    try:
        imageio.mimsave(str(path), frames, fps=fps)
        return True
    except Exception as ffmpeg_error:  # noqa: BLE001 -- any backend failure
        try:
            import imageio.v3 as iio
            import numpy as np

            iio.imwrite(str(path), np.stack(frames), plugin="pyav",
                        fps=fps, codec="libx264")
            return True
        except Exception as pyav_error:  # noqa: BLE001
            print(f"[warn] no video written ({ffmpeg_error}; {pyav_error})")
            return False


def write_contact_sheet(path, frames, cols=4, rows=2, tile=256):
    """A grid of evenly-spaced orbit views -- readable without a video player."""
    import numpy as np
    from PIL import Image

    picks = np.linspace(0, len(frames), cols * rows, endpoint=False).astype(int)
    tiles = [
        np.asarray(Image.fromarray(frames[i]).resize((tile, tile),
                                                     Image.Resampling.LANCZOS))
        for i in picks
    ]
    sheet = np.concatenate(
        [np.concatenate(tiles[r * cols:(r + 1) * cols], axis=1) for r in range(rows)],
        axis=0,
    )
    Image.fromarray(sheet).save(path)


def export(output, results_dir, stem=DEFAULT_STEM, options=None):
    """Write every artifact the run produced; returns {kind: relative path}. Each export
    is independent: a GLB that fails on a degenerate mesh must not cost the splat.
    """
    options = options or {}
    results_dir = Path(results_dir)
    written = {}

    def _try(kind, filename, action):
        path = results_dir / filename
        try:
            action(path)
        except Exception as error:  # noqa: BLE001 -- report and keep the rest
            print(f"[warn] {kind} export failed: {error}")
            return
        written[kind] = filename

    if output.get("gs") is not None:
        _try("ply", f"{stem}.ply", lambda p: output["gs"].save_ply(str(p)))
    if output.get("glb") is not None:
        _try("glb", f"{stem}.glb", lambda p: output["glb"].export(str(p)))
    _try("layout", "layout.json", lambda p: save_layout(output, p))
    if options.get("save_pointmap", True) and "pointmap" in output:
        # The pointmap is a property of the frame, so every object in a batch
        # gets a byte-identical copy; store it once and link each directory.
        shared = options.get("shared_pointmap")
        if shared:
            _try("pointmap", "pointmap.npz",
                 lambda p: _link_shared(p, Path(shared), lambda q: save_pointmap(output, q)))
        else:
            _try("pointmap", "pointmap.npz", lambda p: save_pointmap(output, p))

    if options.get("video", True) and output.get("gs") is not None:
        try:
            frames = render_turntable(
                output["gs"],
                resolution=options.get("video_resolution", 512),
                num_frames=options.get("video_frames", 120),
            )
        except Exception as error:  # noqa: BLE001
            print(f"[warn] turntable render failed: {error}")
        else:
            if write_video(results_dir / f"{stem}.mp4", frames):
                written["video"] = f"{stem}.mp4"
            inspect_dir = results_dir / "inspect"
            inspect_dir.mkdir(parents=True, exist_ok=True)
            _try("turntable", "inspect/turntable.png",
                 lambda p: write_contact_sheet(p, frames))

    return written


# --- entry point ---
def normalize_request(request):
    """Accept both the one-object and the many-objects request shapes. A batch exists
    for one reason: the 12 GB of weights take ~90 s to load.
    """
    if "items" in request:
        return request
    keys = ("image", "mask", "pointmap", "output_dir", "stem")
    return {**request, "items": [{k: request[k] for k in keys if k in request}]}


def run_item(pipeline, item, request):
    """Reconstruct one object with an already-loaded pipeline."""
    timings = {}
    options = request.get("options", {})
    results_dir = Path(item["output_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    image, mask = load_inputs(item["image"], item["mask"])
    print(f"[worker] {results_dir.name}: image {image.shape[1]}x{image.shape[0]}, "
          f"mask {int(mask.sum())} px")

    pointmap, intrinsics = None, None
    if item.get("pointmap"):
        pointmap, intrinsics = load_pointmap(item["pointmap"])
        import numpy as np  # local: the MoGe path never needs it here

        measured = int(np.isfinite(pointmap.numpy()[..., 2]).sum())
        focal = "inferred from the pointmap" if intrinsics is None else \
            f"fx={float(intrinsics[0, 0]):.3f} fy={float(intrinsics[1, 1]):.3f} (supplied)"
        print(f"[worker] {results_dir.name}: supplied pointmap "
              f"{tuple(pointmap.shape)}, {measured} measured px -- MoGe not run; "
              f"normalized intrinsics {focal}")

    start = time.time()
    output = generate(pipeline, image, mask,
                      seed=item.get("seed", request.get("seed", 42)), options=options,
                      pointmap=pointmap, intrinsics=intrinsics)
    timings["sam3d_run"] = time.time() - start

    start = time.time()
    written = export(output, results_dir, stem=item.get("stem", DEFAULT_STEM),
                     options=options)
    timings["export"] = time.time() - start

    return {
        "ok": True,
        "output_dir": str(results_dir),
        "artifacts": written,
        "layout": {k: _as_list(output[k]) for k in ("rotation", "translation", "scale")
                   if k in output},
        "timings_s": {k: round(v, 2) for k, v in timings.items()},
        "error": None,
    }


def run_request(request):
    """Execute a request -- one object or a batch -- and return the result dict."""
    request = normalize_request(request)
    items = request["items"]
    options = request.get("options", {})
    print(f"[worker] config {request['config']}")
    print(f"[worker] {len(items)} object(s)")
    check_options(options)

    start = time.time()
    pipeline = build_pipeline(request["config"], compile_model=options.get("compile", False))
    use_gsplat_backend()
    load_seconds = time.time() - start

    results = []
    for index, item in enumerate(items):
        print(f"[worker] --- object {index + 1}/{len(items)}")
        try:
            results.append(run_item(pipeline, item, request))
        except Exception as error:  # noqa: BLE001 -- one bad object must not
            # cost the rest of the batch, and the weights stay loaded.
            traceback.print_exc()
            results.append({
                "ok": False,
                "output_dir": item.get("output_dir"),
                "artifacts": {},
                "error": f"{type(error).__name__}: {error}",
            })
            _free_gpu()

    n_failed = sum(not result["ok"] for result in results)
    return {
        "ok": n_failed == 0,
        "n_failed": n_failed,
        "items": results,
        "timings_s": {"sam3d_load": round(load_seconds, 2)},
        "error": f"{n_failed}/{len(items)} object(s) failed" if n_failed else None,
    }


def _free_gpu():
    """Drop whatever a failed object left behind before starting the next one."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_parser():
    parser = argparse.ArgumentParser(
        description="SAM 3D Objects generation stage (runs in the sam3d-objects env).",
    )
    parser.add_argument("--request", type=str, default=None,
                        help="JSON request written by o3d/data/assets/sam3d/generation.py")
    parser.add_argument("--image", type=str, default=None, help="RGB frame")
    parser.add_argument("--mask", type=str, default=None, help="Object mask, frame resolution")
    parser.add_argument("--pointmap", type=str, default=None,
                        help="Pointmap .npz to condition on instead of running MoGe")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--config", type=str, default=None, help="Path to pipeline.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stem", type=str, default=DEFAULT_STEM)
    parser.add_argument("--no_video", action="store_true")
    return parser


def request_from_args(args):
    if args.request:
        with open(args.request) as handle:
            return json.load(handle)
    missing = [n for n in ("image", "mask", "output_dir", "config")
               if getattr(args, n) is None]
    if missing:
        raise SystemExit(f"--request, or all of: --{', --'.join(missing)}")
    return {
        "image": args.image,
        "mask": args.mask,
        "pointmap": args.pointmap,
        "output_dir": args.output_dir,
        "config": args.config,
        "seed": args.seed,
        "stem": args.stem,
        "options": {"video": not args.no_video},
    }


def main(args):
    request = request_from_args(args)
    # The host always sets `result`; a hand-written request falls back.
    result_path = request.get("result")
    if result_path is None:
        items = request.get("items") or [request]
        result_path = Path(items[0]["output_dir"]) / "result.json"
    result_path = Path(result_path)
    try:
        result = run_request(request)
    except Exception as error:  # noqa: BLE001 -- the host reads this back
        result = {
            "ok": False,
            "items": [],
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        traceback.print_exc()

    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as handle:
        json.dump(result, handle, indent=2)
    return result["ok"]


if __name__ == "__main__":
    sys.exit(0 if main(build_parser().parse_args()) else 1)
