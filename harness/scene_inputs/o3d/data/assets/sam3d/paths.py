"""Run-directory layout for the SAM 3D object-centric pipeline.

Deliberately the *same* layout as `o3d/data/objects` -- same keying by (image, prompt,
instance), same `inspect/` split, same `asset.*` names -- so a run from either generator
can be browsed, diffed and evaluated by the same tooling.

    output/<name>/<image_stem>/<instance_tag>/
        asset.ply / asset.glb / asset.mp4   the splat, the mesh, the turntable
        cutout.png, image.png, mask.png     the cutout, and the exact RGB and mask
                                            SAM 3D was handed
        layout.json          object pose/scale in the camera frame
        pointmap.npz         the pointmap and colours SAM 3D conditioned on
        run_info.json        prompt, detections, selection, mask stats, timings
        inspect/             the detections, the chosen mask, the cutout preview,
                             the exact 518x518 crop and its alpha, the orbit sheet
        sam3d/               request.json, result.json, worker.log

`image.png` and `mask.png` sit at the run root rather than in `sam3d/` because they *are*
the model input: SAM 3D consumes the whole frame plus a full-resolution mask, so unlike
the TRELLIS path the cutout is an inspection artifact.
"""
from __future__ import annotations

from pathlib import Path

# The layout is shared with `o3d/data/objects` on purpose; reuse its helpers
# rather than re-deriving paths that must stay identical.
from o3d.data.objects.paths import (  # noqa: F401  (re-exported)
    REPO_ROOT,
    get_inspect_dir,
    get_output_dir,
    instance_tag,
)


def get_worker_dir(results_dir):
    """Return (and create) the directory holding the SAM 3D worker exchange --
    machine-only artifacts that would clutter the browsable run root.
    """
    worker_dir = Path(results_dir) / "sam3d"
    worker_dir.mkdir(parents=True, exist_ok=True)
    return worker_dir
