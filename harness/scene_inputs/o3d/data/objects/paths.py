"""Run-directory layout for the object-centric completion pipeline.

Deliberately *not* the scene pipeline's layout: nothing downstream reads these files
yet, and a run here is keyed by (image, prompt, instance) rather than by scene. The rule
that carries over is the split of kinds -- browsable images in `inspect/`, reports and
the deliverable asset at the run root.

    output/<name>/<image_stem>/<instance_tag>/
        asset.glb, cutout.png, run_info.json
        inspect/selected_mask.png, inspect/cutout_preview.png
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def get_output_dir(image_path, output_name, instance_tag=None):
    """Return (and create) the run directory for one image/instance."""
    output_dir = REPO_ROOT / "output"
    if output_name:
        output_dir = output_dir / output_name
    output_dir = output_dir / Path(image_path).stem
    if instance_tag:
        output_dir = output_dir / instance_tag
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def get_inspect_dir(results_dir):
    """Return (and create) the directory holding all `--inspect` images."""
    inspect_dir = Path(results_dir) / "inspect"
    inspect_dir.mkdir(parents=True, exist_ok=True)
    return inspect_dir


def instance_tag(prompt, index):
    """A filesystem-safe folder name for one selected instance of one prompt."""
    slug = "".join(c if c.isalnum() else "_" for c in prompt.strip().lower())
    slug = "_".join(part for part in slug.split("_") if part) or "object"
    return f"{slug}_{index:02d}"
