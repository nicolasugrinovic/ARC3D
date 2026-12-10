"""Where SAM 3D Objects lives on this machine, and how to call into it.

SAM 3D Objects cannot be imported from the `extend3d` env: it needs its own
torch/pytorch3d/kaolin/gsplat stack, already installed in a separate conda env
(`sam3d-objects`) with the upstream repo. Rather than attempting a merge -- which would
put the whole scene pipeline at risk for one generator -- the generation stage runs as a
subprocess under that env's interpreter, with the inputs passed as files.

This module owns the three lookups that makes possible, from the machine config
(toolkit/machine.py) and all overridable:

    interpreter   $SAM3D_PYTHON        --sam3d_python
    checkpoints   $SAM3D_CHECKPOINT_DIR / $SAM3D_CONFIG   --sam3d_config
    repo          $SAM3D_REPO

If the current interpreter can already import `sam3d_objects`, the subprocess hop is
skipped -- see `generation.run_sam3d`.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

sys.path.append(str(next(p for p in Path(__file__).resolve().parents if (p / "toolkit" / "machine.py").is_file())))
from toolkit import machine  # noqa: E402  (the checkout's machine config)

DEFAULT_ENV_PREFIX = str(machine.path("sam3d_env"))
CONFIG_NAME = "pipeline.yaml"

# Checked in order; `hf` is the tag the released checkpoint unpacks into.
_CONFIG_SEARCH_ROOTS = (
    os.environ.get("SAM3D_CHECKPOINT_DIR"),
    os.environ.get("SAM3D_REPO"),
    str(machine.path("sam3d_checkpoints")),
    machine.get("sam3d_repo"),
    os.environ.get("HF_HOME"),
    str(machine.path("hf_home")),
)

_REPO_SEARCH = (
    os.environ.get("SAM3D_REPO"),
    machine.get("sam3d_repo"),
)

# Passed down so the worker reads the caches on the HDD, the root being full.
_CACHE_DEFAULTS = {
    "HF_HOME": str(machine.path("hf_home")),
    "TORCH_HOME": str(machine.path("torch_home")),
}


def sam3d_importable():
    """Whether `sam3d_objects` can be imported by the current interpreter."""
    try:
        return importlib.util.find_spec("sam3d_objects") is not None
    except (ImportError, ValueError):
        return False


def resolve_python(explicit=None):
    """Return the interpreter that can import `sam3d_objects`: `explicit` (a path or a
    conda env prefix), then `$SAM3D_PYTHON`, then the known env.
    """
    for candidate in (explicit, os.environ.get("SAM3D_PYTHON"), DEFAULT_ENV_PREFIX):
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_dir():  # a conda env prefix was given rather than the binary
            path = path / "bin" / "python"
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    raise FileNotFoundError(
        "no interpreter for SAM 3D Objects found -- pass --sam3d_python "
        f"/path/to/env/bin/python or set $SAM3D_PYTHON (looked for {DEFAULT_ENV_PREFIX})"
    )


def resolve_config(explicit=None):
    """Find `pipeline.yaml`, the entry point of the released checkpoint. The other
    weights are referenced from it by relative name, so its directory *is* the
    checkpoint directory.
    """
    for candidate in (explicit, os.environ.get("SAM3D_CONFIG")):
        if candidate:
            path = Path(candidate).expanduser()
            if path.is_dir():
                path = path / CONFIG_NAME
            if not path.is_file():
                raise FileNotFoundError(f"SAM 3D config not found: {path}")
            return str(path)

    tried = []
    for root in _CONFIG_SEARCH_ROOTS:
        if not root:
            continue
        root = Path(root)
        tried.append(str(root))
        patterns = (
            CONFIG_NAME,                                        # a checkpoint dir itself
            f"*/{CONFIG_NAME}",                                 # checkpoints/<tag>/
            f"checkpoints/*/{CONFIG_NAME}",                     # a repo root
            f"hub/models--facebook--sam-3d-objects/snapshots/*/{CONFIG_NAME}",
        )
        for pattern in patterns:
            for match in sorted(root.glob(pattern)):
                # A config is only usable with the generator weights beside it.
                if match.is_file() and (match.parent / "ss_generator.ckpt").is_file():
                    return str(match)
    raise FileNotFoundError(
        "SAM 3D Objects checkpoint not found. Pass --sam3d_config "
        "/path/to/checkpoints/hf/pipeline.yaml or set $SAM3D_CHECKPOINT_DIR. "
        f"Searched: {', '.join(tried)}"
    )


def resolve_repo(explicit=None):
    """Return the upstream repo root, or None. Only used for reporting."""
    for candidate in (explicit, *_REPO_SEARCH):
        if candidate and (Path(candidate) / "sam3d_objects").is_dir():
            return str(Path(candidate))
    return None


def worker_environment(python):
    """The environment the worker subprocess is launched with.

    Three fixups. `CONDA_PREFIX` / `PATH` / `CUDA_HOME` point at the sam3d-objects env,
    since upstream sets `CUDA_HOME = CONDA_PREFIX` and its JIT-compiled extensions need
    that env's nvcc. `PYTHONPATH` is dropped, or the parent env's torch stack would come
    first. And `LIDRA_SKIP_INIT` skips upstream's cluster init, as their notebooks do.
    """
    prefix = str(Path(python).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(
        CONDA_PREFIX=prefix,
        CUDA_HOME=prefix,
        PATH=f"{prefix}/bin:{env.get('PATH', '')}",
        LIDRA_SKIP_INIT="true",
        PYTHONUNBUFFERED="1",
    )
    for key, value in _CACHE_DEFAULTS.items():
        env.setdefault(key, value)
    return env
