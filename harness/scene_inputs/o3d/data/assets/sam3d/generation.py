"""Host side of the SAM 3D generation stage: hand off, wait, read back.

The generator lives in another conda env (see `env.py` for why), so this module's job is
the hand-off: write the frame, the mask and the options where the worker can read them,
run `sam3d_worker.py` under that env's interpreter, stream its output, and load the
result back. The boundary is files rather than pickles on a pipe, so every input the
generator saw is still on disk afterwards and a failed run can be re-run by hand:

    <sam3d env>/bin/python o3d/data/assets/sam3d/sam3d_worker.py \
        --request <run>/sam3d/request.json

If the caller can already import `sam3d_objects`, the subprocess is skipped and the
worker is called in-process -- same code path, one less 60 s model load in the loop.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from o3d.data.assets.sam3d import env as sam3d_env
from o3d.data.assets.sam3d import paths as sam3d_paths

WORKER = Path(__file__).resolve().parent / "sam3d_worker.py"


class Sam3dError(RuntimeError):
    """The generation stage failed; the message carries the worker's own error."""


def build_request(image_path, items, worker_dir, config, seed=42, options=None):
    """The JSON contract between this process and the worker. `items` is one dict per
    object -- mask, output_dir, stem, and optionally a `pointmap` .npz the generator
    is conditioned on instead of running MoGe.
    """
    return {
        "image": str(Path(image_path).resolve()),
        "config": str(config),
        "seed": seed,
        "options": options or {},
        "result": str((Path(worker_dir) / "result.json").resolve()),
        "items": [
            {
                "image": str(Path(item.get("image", image_path)).resolve()),
                "mask": str(Path(item["mask"]).resolve()),
                "output_dir": str(Path(item["output_dir"]).resolve()),
                "stem": item.get("stem", "asset"),
                # Per object: in a batch some have lidar returns and some do
                # not, and the ones that do not are reconstructed as usual.
                **({"pointmap": str(Path(item["pointmap"]).resolve())}
                   if item.get("pointmap") else {}),
            }
            for item in items
        ],
    }


def run_sam3d_batch(
    image_path,
    items,
    worker_dir,
    config=None,
    python=None,
    seed=42,
    options=None,
    force_subprocess=False,
    env_overrides=None,
    prefix="",
):
    """Reconstruct every masked object in one frame, loading the weights once.

    `image_path` is the whole frame; an item naming its own `image` overrides it, which
    is what lets one weight load cover objects seen in different frames. `config` is the
    checkpoint's `pipeline.yaml` and `python` an interpreter that can import
    `sam3d_objects`, both resolved when None. `env_overrides` (e.g. pinning
    CUDA_VISIBLE_DEVICES) implies the subprocess path, an in-process run having already
    initialized CUDA here, and `prefix` tags the worker's lines so parallel batches stay
    readable.

    Returns the worker's result dict, whose `items` mirrors `items` one for one; a
    single object that fails is reported there rather than raised. Raises `Sam3dError`
    only when the worker itself failed.
    """
    config = config or sam3d_env.resolve_config()
    worker_dir = Path(worker_dir)
    worker_dir.mkdir(parents=True, exist_ok=True)
    request = build_request(image_path, items, worker_dir, config,
                            seed=seed, options=options)
    request_path = worker_dir / "request.json"
    with open(request_path, "w") as handle:
        json.dump(request, handle, indent=2)

    if sam3d_env.sam3d_importable() and not force_subprocess and not env_overrides:
        print("[sam3d] sam3d_objects is importable here -- running in-process")
        from o3d.data.assets.sam3d import sam3d_worker

        result = sam3d_worker.run_request(request)
        with open(request["result"], "w") as handle:
            json.dump(result, handle, indent=2)
    else:
        result = _run_worker_subprocess(request_path, worker_dir, python=python,
                                        env_overrides=env_overrides, prefix=prefix)

    if not result.get("items"):
        raise Sam3dError(result.get("error", "unknown SAM 3D failure"))
    return result


def run_sam3d(
    image_path,
    mask_path,
    results_dir,
    config=None,
    python=None,
    seed=42,
    stem="asset",
    options=None,
    force_subprocess=False,
    pointmap=None,
):
    """Reconstruct one masked object; the single-object case of `run_sam3d_batch`.
    `pointmap` is an optional .npz to condition on in place of MoGe's prediction.
    Raises `Sam3dError` if the object could not be reconstructed.
    """
    result = run_sam3d_batch(
        image_path,
        [{"mask": mask_path, "output_dir": results_dir, "stem": stem,
          "pointmap": pointmap}],
        sam3d_paths.get_worker_dir(results_dir),
        config=config,
        python=python,
        seed=seed,
        options=options,
        force_subprocess=force_subprocess,
    )
    item = result["items"][0]
    if not item.get("ok"):
        raise Sam3dError(item.get("error", "unknown SAM 3D failure"))
    return {**item, "timings_s": {**result.get("timings_s", {}),
                                  **item.get("timings_s", {})}}


def _run_worker_subprocess(request_path, worker_dir, python=None, env_overrides=None,
                           prefix=""):
    """Run the worker under the sam3d-objects interpreter, teeing its output."""
    python = sam3d_env.resolve_python(python)
    command = [python, str(WORKER), "--request", str(request_path)]
    log_path = worker_dir / "worker.log"
    tag = f"[sam3d{' ' + prefix if prefix else ''}]"
    print(f"{tag} {python}")
    print(f"{tag} log: {log_path}")

    environment = sam3d_env.worker_environment(python)
    if env_overrides:
        environment.update({key: str(value) for key, value in env_overrides.items()})
        print(f"{tag} env: " + " ".join(f"{k}={v}" for k, v in env_overrides.items()))

    # Line-buffered, so `tail -f` on the log can watch a long batch.
    with open(log_path, "w", buffering=1) as log:
        process = subprocess.Popen(
            command,
            cwd=str(sam3d_paths.REPO_ROOT),
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        # Teed rather than captured: silence is indistinguishable from a hang.
        # Only the terminal copy is prefixed, so the log keeps the worker's own
        # lines and parallel workers stay tellable apart.
        for line in process.stdout:
            sys.stdout.write(f"{prefix} {line}" if prefix else line)
            log.write(line)
        returncode = process.wait()

    with open(request_path) as handle:
        result_path = Path(json.load(handle)["result"])
    if result_path.is_file():
        with open(result_path) as handle:
            result = json.load(handle)
    else:
        result = {"ok": False, "artifacts": {},
                  "error": f"worker wrote no result (exit {returncode}); see {log_path}"}
    if returncode != 0 and result.get("ok"):
        result = {**result, "ok": False,
                  "error": f"worker exited {returncode}; see {log_path}"}
    return result
