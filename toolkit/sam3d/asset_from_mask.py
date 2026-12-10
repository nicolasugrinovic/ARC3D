"""One image + one object mask -> one SAM 3D Objects asset.

SAM 3D takes the whole frame and a full-resolution mask of the object; internally it
runs MoGe on the frame for a pointmap, then generates the object. Written to
`<out_dir>/`:

    asset.glb      the mesh (vertex colours), in SAM 3D's canonical object frame
    layout.json    the object's pose/scale in the camera frame (rotation is a w-first
                   quaternion, translation in MoGe's units) and the mask re-projection iou
    run_info.json  inputs, seed, outputs, ok/error

`sam3d_objects` only imports in its own conda env (`env.py` finds it). Started
from any other interpreter, the script re-runs itself under that one, so it can be
called with any python:

    python tools/sam3d/asset_from_mask.py --image frame.jpg --mask mask.png \
        --out_dir out/car_00
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env as sam3d_env  # noqa: E402

# Set before `sam3d_objects` is imported, as upstream does.
os.environ.setdefault("LIDRA_SKIP_INIT", "true")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Reconstruct one masked object from one image with SAM 3D Objects.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", required=True, help="The RGB frame")
    parser.add_argument("--mask", required=True,
                        help="Binary mask of the object (white = object), any image format")
    parser.add_argument("--out_dir", required=True, help="Directory the outputs are written to")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sam3d_config", default=None,
                        help="Checkpoint's pipeline.yaml (default: found by env.py)")
    parser.add_argument("--sam3d_python", default=None,
                        help=f"Interpreter of the sam3d-objects env "
                             f"(default {sam3d_env.DEFAULT_ENV_PREFIX})")
    return parser


def rerun_in_sam3d_env(args):
    """Run this same command under the sam3d-objects interpreter; return its exit code."""
    if os.environ.get("_ASSET_FROM_MASK_REEXEC"):
        raise SystemExit("sam3d_objects is not importable even in the sam3d-objects env")
    python = sam3d_env.resolve_python(args.sam3d_python)
    environment = sam3d_env.worker_environment(python)
    environment["_ASSET_FROM_MASK_REEXEC"] = "1"
    print(f"[sam3d] re-running under {python}", flush=True)
    return subprocess.call([python, str(Path(__file__).resolve()), *sys.argv[1:]],
                           env=environment)


def load_inputs(image_path, mask_path):
    """(H, W, 3) uint8 frame and (H, W) uint8 0/255 mask, at the frame's resolution."""
    import numpy as np
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if mask.size != image.size:
        print(f"[warn] mask {mask.size} resized to the image's {image.size}")
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    mask = (np.asarray(mask) > 127).astype(np.uint8) * 255
    if not mask.any():
        raise SystemExit(f"{mask_path} is empty -- nothing to reconstruct")
    return np.asarray(image, dtype=np.uint8), mask


def build_pipeline(config_path):
    """SAM 3D's inference pipeline, instantiated from the checkpoint's pipeline.yaml
    (whose directory holds the weights it names)."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    import sam3d_objects  # noqa: F401  -- registers the hydra targets

    config = OmegaConf.load(config_path)
    config.rendering_engine = "pytorch3d"  # nvdiffrast is not built in the env
    config.compile_model = False
    config.workspace_dir = os.path.dirname(os.path.abspath(config_path))
    pipeline = instantiate(config)

    # The default gaussian rasterizer (`inria`) is not built in the env either.
    from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils

    render_frames = render_utils.render_frames

    def render_frames_gsplat(sample, extrinsics, intrinsics, options=None, *a, **kw):
        return render_frames(sample, extrinsics, intrinsics,
                             {"backend": "gsplat", **(options or {})}, *a, **kw)

    render_utils.render_frames = render_frames_gsplat
    return pipeline


def save_layout(output, path):
    def plain(value):
        if hasattr(value, "detach"):
            value = value.detach().float().cpu().numpy()
        return value.tolist() if hasattr(value, "tolist") else value

    keys = ("rotation", "translation", "scale", "translation_scale",
            "iou", "iou_before_optim", "optim_accepted")
    layout = {k: plain(output[k]) for k in keys if output.get(k) is not None}
    Path(path).write_text(json.dumps(layout, indent=2))


def generate(args, out_dir):
    start = time.time()
    image, mask = load_inputs(args.image, args.mask)
    config = sam3d_env.resolve_config(args.sam3d_config)
    print(f"[sam3d] checkpoint {config}", flush=True)
    pipeline = build_pipeline(config)

    output = pipeline.run(
        image, mask, seed=args.seed, stage1_only=False,
        with_mesh_postprocess=False, with_texture_baking=False,
        with_layout_postprocess=True, use_vertex_color=True,
    )

    outputs = {}
    if output.get("glb") is not None:
        output["glb"].export(str(out_dir / "asset.glb"))
        outputs["glb"] = "asset.glb"
    save_layout(output, out_dir / "layout.json")
    outputs["layout"] = "layout.json"
    if "glb" not in outputs:
        raise RuntimeError("SAM 3D returned no mesh")
    return outputs, round(time.time() - start, 1)


def main():
    args = build_parser().parse_args()
    if not sam3d_env.sam3d_importable():
        return rerun_in_sam3d_env(args)

    out_dir = Path(args.out_dir).expanduser().absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"image": str(Path(args.image).absolute()),
              "mask": str(Path(args.mask).absolute()),
              "seed": args.seed, "generator": "sam3d-objects"}
    try:
        report["outputs"], report["seconds"] = generate(args, out_dir)
        report["ok"] = True
    except Exception as error:  # noqa: BLE001 -- recorded, and the exit code says so
        traceback.print_exc()
        report.update(ok=False, error=f"{type(error).__name__}: {error}")
    (out_dir / "run_info.json").write_text(json.dumps(report, indent=2))

    for kind, name in report.get("outputs", {}).items():
        print(f"[out] {kind}: {out_dir / name}")
    print(f"[done] ok={report['ok']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
