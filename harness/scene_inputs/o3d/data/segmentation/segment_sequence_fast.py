"""`segment_sequence.py` on every free GPU, with SAM 3 loaded once per GPU.

The sequence segmentation is embarrassingly parallel and nothing in it is parallel, so
a scene takes six camera-times on one GPU while the rest of the machine sits idle.
This is that script, sharded:

    scene --[cameras dealt over the free GPUs]--> N worker subprocesses
          --[each one `segment_sequence.py`, one SAM 3 load]--> N partial runs
          --[object folders moved, objects.json merged]--> one ordinary run

It guarantees two things. One SAM 3 load per GPU: there is one worker per GPU and it
is handed all of its cameras at once. And an ordinary run as output: workers write into
private directories (`output/<name>/_workers/<scene>/w<i>/`) whose results are moved
into place afterwards, so the final directory has the layout `outputs.py` documents and
`select_best_view.py` reads it without knowing this script exists. Private directories
because two processes on one scene would collide over the staging symlinks, the
per-camera `objects.json` and `--overwrite`.

Cameras are the primary sharding axis -- one video load, one self-contained slice.
Phrases (`--mode track`) or frames (`--mode per_frame`) are split only when there are
more GPUs than cameras, since both cost something. The plan is resolved by one cheap
`--dry_run` subprocess first, so a bad scene name fails in seconds rather than after
four SAM 3 loads. GPU selection is shared with the asset stage (`--max_gpus`, `--gpus`,
`--min_free_mem`, `--wait`; `o3d/utils/gpu.py`), and a GPU somebody else is using is
never taken.

    python -m o3d.data.segmentation.segment_sequence_fast scene-0103
    python -m o3d.data.segmentation.segment_sequence_fast scene-0103 --max_gpus 4
    python -m o3d.data.segmentation.segment_sequence_fast scene-0103 --dry_run
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if p.name == "o3d").parent))

import numpy as np

from o3d.utils import paths as scene_paths
from o3d.utils.gpu import (
    DEFAULT_MAX_UTIL,
    DEFAULT_MIN_FREE_MB,
    add_wait_args,
    choose_gpus,
    query_gpus,
)
from o3d.data.segmentation import inspect_video
from o3d.data.segmentation import outputs as out_utils
from o3d.data.segmentation import segment_sequence as single

WORKER_SCRIPT = Path(__file__).resolve().parent / "segment_sequence.py"

#: The workers' private run directories, removed once the run has succeeded.
WORKERS = "_workers"


def workers_root(name, sequence):
    """This invocation's private subtree of `_workers/`, as a `--name` suffix.

    Keyed by the sequence and not just by `--name`: two pipelines over two scenes of
    one run are the normal way this is used, and they would otherwise share
    `_workers/probe` and `_workers/w<i>`. The sequence as the *user* named it, since
    that is what is known before the dry run resolves it, and deterministic rather
    than a pid, so a re-run clears its own leftovers.
    """
    key = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(sequence))
    return f"{name}/{WORKERS}/{key}" if name else f"{WORKERS}/{key}"


#: A card here has 48 GB, so `--min_free_mem` alone calls a GPU running somebody
#: else's job free. Utilization is what says the card is taken.


def build_parser():
    """Only the flags this wrapper owns; everything else is forwarded verbatim, so a
    flag added to `segment_sequence.py` tomorrow works here today. The exceptions
    below are the ones whose *meaning* changes once there are workers.
    """
    parser = argparse.ArgumentParser(
        prog=Path(__file__).name, add_help=False,
        description="Run segment_sequence.py on several GPUs at once.",
    )
    group = parser.add_argument_group("parallelism")
    group.add_argument("--max_gpus", type=int, default=None, help="Cap on the GPUs used, one worker each")
    group.add_argument("--gpus", type=int, nargs="+", default=None, help="Use exactly these GPU indices, free or not")
    group.add_argument("--min_free_mem", type=int, default=DEFAULT_MIN_FREE_MB, help="MiB a GPU must have free to count as free")
    group.add_argument("--max_util", type=int, default=DEFAULT_MAX_UTIL, help="Percent utilization above which a GPU is taken; negative disables")
    add_wait_args(group)
    group.add_argument("--python", default=sys.executable, help="Interpreter the workers run under")
    group.add_argument("--quiet_workers", action="store_true", help="Do not echo the workers' output; it is logged either way")
    group.add_argument("--keep_worker_dirs", action="store_true", help="Keep the workers' private run directories after the merge")
    group.add_argument("--skip_existing", action="store_true", help="Do nothing when the scene already has a run_info.json")

    group = parser.add_argument_group("forwarded, but applied here")
    group.add_argument("--overwrite", action="store_true", help="Clear each camera's directory first, once, before any worker")
    group.add_argument("--keep_frames", action="store_true", help="Keep the staged symlink folders; implies --keep_worker_dirs")
    return parser


def parse_args(argv=None):
    """(wrapper args, `segment_sequence.py` args, the argv to forward). The forwarded
    argv is parsed again with that script's own parser, which validates it here
    rather than inside four subprocesses and resolves the defaults the merge needs.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or "-h" in argv or "--help" in argv:
        build_parser().print_help()
        print("\nEvery other flag is forwarded to segment_sequence.py:\n")
        single.build_parser().print_help()
        raise SystemExit(0)

    args, forward = build_parser().parse_known_args(argv)
    inner = single.build_parser().parse_args(forward)
    # Still visible to the code borrowed from `segment_sequence.py`.
    inner.overwrite = args.overwrite
    inner.keep_frames = args.keep_frames
    return args, inner, forward


# --- planning ---
@dataclass
class Task:
    """One GPU's share of the run: one worker process, one SAM 3 load."""

    index: int
    gpu: int
    cameras: list
    objects: list
    frames: list
    #: Whether this worker owns its cameras outright, or shares them with another.
    owns_cameras: bool
    name: str = ""
    exp_dir: Path = None
    log: Path = None
    returncode: int = None
    elapsed_s: float = 0.0
    run_info: dict = field(default_factory=dict)

    @property
    def label(self):
        return f"gpu{self.gpu}"


def free_gpus(args, wait=None):
    """The GPUs to shard over: free memory *and* idle, most free memory first.

    `choose_gpus` tests memory; here the cards are large enough that a neighbour's job
    still leaves room for SAM 3, so utilization is tested too -- but only as a
    preference, since a busy card beats not running. `--wait` makes it part of what is
    waited for instead. `wait=False` overrides the flag for the dry run, which must
    never block.
    """
    waiting = args.wait if wait is None else wait
    if waiting:
        max_util = None if args.max_util is None or args.max_util < 0 else args.max_util
        return choose_gpus(args.gpus, args.max_gpus, args.min_free_mem,
                           max_util=max_util, wait=True,
                           poll_s=args.wait_poll, timeout_s=args.wait_timeout)

    if args.gpus or args.max_util is None or args.max_util < 0:
        return choose_gpus(args.gpus, args.max_gpus, args.min_free_mem)

    chosen = choose_gpus(None, None, args.min_free_mem)
    busy = {index for index, _, util in query_gpus() if util > args.max_util}
    idle = [index for index in chosen if index not in busy]
    if not idle:
        print(f"[warn] every free GPU is above {args.max_util}% utilization "
              f"({sorted(busy)}); using them anyway")
    else:
        if len(idle) < len(chosen):
            print(f"[gpus] skipping {sorted(set(chosen) - set(idle))}: busy above "
                  f"{args.max_util}% utilization")
        chosen = idle
    if args.max_gpus is not None:
        chosen = chosen[:max(1, args.max_gpus)]
    return chosen


def deal(items, n_groups):
    """Round-robin `items` into at most `n_groups` non-empty groups."""
    groups = [[] for _ in range(max(1, min(n_groups, len(items))))]
    for position, item in enumerate(items):
        groups[position % len(groups)].append(item)
    return groups


def plan(gpus, cameras, objects, frames, mode):
    """The tasks to run: one per GPU, cameras first, the finer axes only if needed.
    Splitting within a camera is strictly worse, so it only happens with GPUs left
    over. Never more tasks than GPUs, which would mean two SAM 3 copies in one
    memory.
    """
    camera_groups = deal(cameras, len(gpus))
    if len(camera_groups) >= len(gpus):
        return [
            Task(index=index, gpu=gpu, cameras=group, objects=list(objects),
                 frames=list(frames), owns_cameras=True)
            for index, (gpu, group) in enumerate(zip(gpus, camera_groups))
        ]

    # More GPUs than cameras. Phrases in `track` mode and frames in `per_frame`
    # mode are independent of each other, so either list can be dealt out without
    # the shards disagreeing about what an object is. Floor division: a shard too
    # many would have to be dropped, silently losing phrases.
    per_camera = max(1, len(gpus) // len(camera_groups))
    splits = deal(objects if mode == "track" else frames, per_camera)

    tasks = []
    for group in camera_groups:
        for split in splits:
            tasks.append(Task(
                index=len(tasks), gpu=gpus[len(tasks)], cameras=group,
                objects=list(split) if mode == "track" else list(objects),
                frames=list(frames) if mode == "track" else list(split),
                owns_cameras=len(splits) == 1,
            ))
    return tasks


def describe(task):
    phrases = ("|".join(task.objects) if len(task.objects) < 3
               else f"x{len(task.objects)} phrase(s)")
    return (f"{task.label}  {','.join(task.cameras)}  {phrases}  "
            f"x{len(task.frames)} frame(s)")


def plan_entry(task):
    """A task as the report describes it, before it has run."""
    return {
        "gpu": task.gpu,
        "cameras": list(task.cameras),
        "objects": list(task.objects),
        "frames": list(task.frames),
        "owns_cameras": task.owns_cameras,
    }


# --- the probe: the plan, without SAM 3 ---
def probe(forward, name, python, echo=False):
    """Resolve the run with one `--dry_run` subprocess; returns (report, path). It opens
    nuScenes, resolves the scene and writes the keyframe list -- what the sharding
    and the merge need -- for one nuScenes open and no GPU, into a private directory
    so the report is findable before the scene name is known.
    """
    root = scene_paths.OUTPUT_ROOT / name
    shutil.rmtree(root, ignore_errors=True)
    command = [python, "-u", str(WORKER_SCRIPT), *forward, "--name", name, "--dry_run"]
    result = subprocess.run(command, text=True, capture_output=True)
    if echo:
        for line in result.stdout.splitlines():
            print(f"  {line}")
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"the dry run failed (exit {result.returncode}); the "
                         "arguments reported above are segment_sequence.py's own")

    reports = sorted(root.glob(
        f"*/{scene_paths.DATA_PROC}/{scene_paths.SEGMENTATION}/run_info.json"))
    if len(reports) != 1:
        raise SystemExit(
            f"expected one dry-run report under {root}, found {len(reports)}"
            + (" -- another process is writing into this directory; it is this "
               "run's alone, keyed by --name and the sequence, so two runs of "
               "the *same* scene under the same --name are in each other's way "
               "(and would overwrite each other's masks next)"
               if len(reports) > 1 else ""))
    return json.loads(reports[0].read_text()), reports[0]


# --- running the workers ---
def worker_command(task, forward, python):
    """`segment_sequence.py`, restricted to this task and pointed at its own dir. The
    overrides go *after* the forwarded argv so argparse takes them, and `--frames` is
    always explicit so every worker segments exactly what the probe resolved.
    """
    command = [python, "-u", str(WORKER_SCRIPT), *forward,
               "--name", task.name,
               "--cameras", *task.cameras,
               "--objects", *task.objects,
               "--frames", *[str(index) for index in task.frames]]
    # The video is of the whole rig, so it is drawn once here, after the merge.
    command.append("--no_overlays")
    return command


def run_task(task, forward, python, quiet, lock):
    """One worker, start to finish. Never raises: one dead GPU is not a dead run."""
    env = dict(os.environ)
    # The worker sees exactly one GPU, so SAM 3 builds a single model on it.
    env["CUDA_VISIBLE_DEVICES"] = str(task.gpu)
    env["PYTHONUNBUFFERED"] = "1"

    command = worker_command(task, forward, python)
    task.log.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(task.log, "w") as log:
        log.write(" ".join(command) + "\n\n")
        log.flush()
        process = subprocess.Popen(command, env=env, text=True, bufsize=1,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in process.stdout:
            log.write(line)
            if not quiet:
                with lock:
                    print(f"[{task.label}] {line.rstrip()}", flush=True)
        task.returncode = process.wait()
    task.elapsed_s = round(time.time() - start, 2)

    report = Path(task.exp_dir) / "run_info.json"
    if report.is_file():
        task.run_info = json.loads(report.read_text())
    if task.returncode != 0:
        print(f"[{task.label}] [error] exit {task.returncode} -- log: {task.log}")
    return task


def run_tasks(tasks, forward, python, quiet):
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        return list(pool.map(
            lambda task: run_task(task, forward, python, quiet, lock), tasks))


# --- merging the workers' directories into one run ---
def merge_camera(exp_dir, channel, tasks):
    """Move one camera's results out of the workers and into the final run. Returns
    `(frames, objects)`, unioned over the workers that touched this camera.
    """
    final = out_utils.camera_dir(exp_dir, channel)
    frames = {}

    for task in tasks:
        source = out_utils.camera_dir(task.exp_dir, channel, create=False)
        report = source / "objects.json"
        if not report.is_file():
            continue  # the worker died, or found nothing on this camera
        for frame in json.loads(report.read_text()).get("frames", []):
            frames.setdefault(int(frame["frame_idx"]), frame)

        for path in sorted(source.iterdir()):
            if path.is_dir():
                _merge_object(path, final / path.name)

    # Re-read from the merged `object_info.json`: a worker's summary describes
    # only its own half of an object.
    return [frames[index] for index in sorted(frames)], camera_objects(final)


def camera_objects(camera_dir):
    """The `objects.json` entries of one camera: every object's record, minus the
    appearances, in name order -- `finalize_camera`'s own recipe.
    """
    entries = []
    for path in sorted(Path(camera_dir).iterdir()):
        info = path / "object_info.json"
        if path.is_dir() and path.name != "inspect" and info.is_file():
            entry = json.loads(info.read_text())
            entries.append({key: value for key, value in entry.items()
                            if key != "appearances"})
    return entries


def _merge_object(source, dest):
    """One object folder into place: a move when it is new, a union when it is not. The
    union case is `--mode per_frame` with the frames split over workers, where one
    folder name legitimately holds different frames in each.
    """
    if not dest.exists():
        shutil.move(str(source), str(dest))
        return

    merged = None
    info_path = dest / "object_info.json"
    if info_path.is_file() and (source / "object_info.json").is_file():
        merged = _merge_object_info(
            json.loads(info_path.read_text()),
            json.loads((source / "object_info.json").read_text()))
    _merge_files(source, dest)
    if merged is not None:
        out_utils.write_json(info_path, merged)


def _merge_object_info(kept, other):
    """Two halves of one object's record, with the summary fields recomputed by
    `segment_sequence.finalize_camera`'s recipe.
    """
    seen = {}
    for appearance in [*kept.get("appearances", []), *other.get("appearances", [])]:
        seen[int(appearance["frame_idx"])] = appearance
    appearances = [seen[index] for index in sorted(seen)]

    merged = dict(kept)
    merged["appearances"] = appearances
    merged["n_frames"] = len(appearances)
    merged["first_frame"] = appearances[0]["frame_idx"]
    merged["last_frame"] = appearances[-1]["frame_idx"]
    merged["mean_score"] = round(float(np.mean([a["score"] for a in appearances])), 4)
    merged["max_area_px"] = max(a["area_px"] for a in appearances)
    return merged


def _merge_files(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir()):
        if path.is_file():
            shutil.move(str(path), str(dest / path.name))


def write_camera_report(exp_dir, channel, frames, objects, mode):
    """The camera's `objects.json`, in the shape `finalize_camera` writes it."""
    return out_utils.write_json(
        out_utils.camera_dir(exp_dir, channel) / "objects.json", {
            "channel": channel,
            "mode": mode,
            "frames": frames,
            "n_objects": len(objects),
            "objects": objects,
        })


def finished(scene, name):
    """True when `scene` already has a segmentation run under `name`. `run_info.json` is
    written once the workers have been merged, so a run that died is segmented again.
    """
    return (out_utils.experiment_dir(scene, name, create=False)
            / "run_info.json").is_file()


# --- main ---
def main(argv=None):
    args, inner, forward = parse_args(argv)
    timings = single.Timings()

    resume = args.skip_existing and not args.overwrite
    # Before the probe, which loads the nuScenes tables: the sequence is a scene
    # name in every pipeline run, so a run_info.json under it settles it.
    if resume and finished(inner.sequence, inner.name):
        exp_dir = out_utils.experiment_dir(inner.sequence, inner.name, create=False)
        print(f"[skip] {exp_dir / 'run_info.json'} is already there")
        return exp_dir

    private = workers_root(inner.name, inner.sequence)
    forward_to_workers = [*forward, "--keep_frames"] if args.keep_frames else forward

    # --- the plan, from one dry run -----------------------------------------
    start = time.time()
    probe_report, probe_path = probe(forward, f"{private}/probe", args.python,
                                     echo=inner.dry_run)
    timings.record("probe_s", time.time() - start)

    scene = probe_report["scene"]["name"]
    cameras = list(probe_report["cameras"])
    objects = list(probe_report["objects"])
    frames = list(probe_report["frame_indices"])
    mode = probe_report["mode"]

    # The same check, now the sequence is resolved -- and before
    # `experiment_dir(create=True)`, which would hide an old-layout run.
    if resume and finished(scene, inner.name):
        exp_dir = out_utils.experiment_dir(scene, inner.name, create=False)
        _prune(private)   # the probe's own directory, which nothing else reads
        print(f"[skip] {exp_dir / 'run_info.json'} is already there")
        return exp_dir

    exp_dir = out_utils.experiment_dir(scene, inner.name, create=True)

    print(f"[scene] {scene}: {len(cameras)} camera(s) x {len(objects)} phrase(s) "
          f"x {len(frames)} frame(s), mode {mode}")

    gpus = free_gpus(args, wait=args.wait and not inner.dry_run)
    tasks = plan(gpus, cameras, objects, frames, mode)
    gpus = [task.gpu for task in tasks]
    print(f"[gpus] {len(tasks)} worker(s), one SAM 3 load each:")
    for task in tasks:
        print(f"    {describe(task)}")

    if inner.dry_run:
        # Where the single-GPU dry run writes, plus the sharding plan.
        report = dict(probe_report)
        report["parallel"] = {"gpus": gpus, "n_workers": len(tasks),
                              "workers": [plan_entry(task) for task in tasks]}
        out_utils.write_json(exp_dir / "run_info.json", report)
        _prune(private)
        n_images = sum(len(paths) for paths in probe_report["images"].values())
        print(f"[done] dry run -- {n_images} image(s) x {len(objects)} phrase(s) "
              f"over {len(tasks)} GPU(s), SAM 3 not loaded")
        print(f"[out] {exp_dir / 'run_info.json'}")
        return exp_dir

    for task in tasks:
        task.name = f"{private}/w{task.index}"
        task.exp_dir = out_utils.experiment_dir(scene, task.name, create=False)
        task.log = scene_paths.OUTPUT_ROOT / private / f"w{task.index}.log"
        # Or an earlier failed run's stale object folders get merged in.
        shutil.rmtree(scene_paths.OUTPUT_ROOT / task.name, ignore_errors=True)

    # --- the final directory, prepared once ---------------------------------
    # `--overwrite` belongs to this process: a worker doing it would clear a
    # directory its siblings are already writing into.
    for channel in cameras:
        single.prepare_camera_dir(exp_dir, channel, inner)

    # --- segment ------------------------------------------------------------
    start = time.time()
    run_tasks(tasks, forward_to_workers, args.python, args.quiet_workers)
    timings.record("workers_s", time.time() - start)
    failed = [task for task in tasks if task.returncode != 0]

    # --- merge --------------------------------------------------------------
    start = time.time()
    summary, camera_frames = {}, {}
    for channel in cameras:
        touching = [task for task in tasks if channel in task.cameras]
        frame_records, objects_json = merge_camera(exp_dir, channel, touching)
        if not frame_records:
            print(f"[{channel}] [warn] no worker produced anything")
            continue
        write_camera_report(exp_dir, channel, frame_records, objects_json, mode)
        camera_frames[channel] = frame_records
        summary[channel] = {
            "n_frames": len(frame_records),
            "n_objects": len(objects_json),
            "n_masks": sum(entry.get("n_frames", 0) for entry in objects_json),
            "objects": [entry["object"] for entry in objects_json],
        }
        print(f"[{channel}] -> {summary[channel]['n_objects']} object(s), "
              f"{summary[channel]['n_masks']} mask(s)")
    timings.record("merge_s", time.time() - start)

    # --- the run as one video, every camera in the rig's own layout ----------
    if camera_frames and not inner.no_overlays:
        start = time.time()
        inspect_video.write_video(exp_dir)
        timings.record("overlays_s", time.time() - start)

    # --- one run_info.json, as if there had been one process ----------------
    report = {key: value for key, value in probe_report.items()
              if key not in ("dry_run", "images")}
    report["sam_checkpoint"] = next(
        (task.run_info["sam_checkpoint"] for task in tasks
         if task.run_info.get("sam_checkpoint")), None)
    report["cameras_summary"] = summary
    report["n_objects"] = sum(camera["n_objects"] for camera in summary.values())
    report["n_masks"] = sum(camera["n_masks"] for camera in summary.values())
    report["parallel"] = {
        "gpus": gpus,
        "n_workers": len(tasks),
        "n_failed": len(failed),
        "workers": [{
            **plan_entry(task),
            "returncode": task.returncode,
            "elapsed_s": task.elapsed_s,
            "run_dir": str(task.exp_dir),
            "log": str(task.log),
            "timings_s": task.run_info.get("timings_s", {}),
        } for task in tasks],
    }
    report["timings_s"] = dict(timings)
    out_utils.write_json(exp_dir / "run_info.json", report)

    # --- clean up, keeping whatever a failure has to be diagnosed from ------
    _cleanup(private, tasks, keep=args.keep_worker_dirs or args.keep_frames)

    print(f"[done] {report['n_objects']} object(s), {report['n_masks']} mask(s) "
          f"across {len(summary)} camera(s) on {len(tasks)} GPU(s) -- {dict(timings)}")
    print(f"[out] {exp_dir}")
    if failed:
        # Non-zero even with the other cameras complete: running the next stage
        # on a partial scene is worse than stopping here.
        print(f"[error] {len(failed)}/{len(tasks)} worker(s) failed: " + ", ".join(
            f"{task.label} (exit {task.returncode}, log {task.log})" for task in failed))
        return None
    return exp_dir


def _cleanup(private, tasks, keep=False):
    """Drop the workers' private directories, except the ones still worth reading: a
    worker that failed keeps its directory whatever `--keep_worker_dirs` says.
    """
    root = scene_paths.OUTPUT_ROOT / private
    for task in tasks:
        if keep or task.returncode != 0:
            continue
        shutil.rmtree(scene_paths.OUTPUT_ROOT / task.name, ignore_errors=True)
        if task.log.is_file():
            task.log.unlink()

    shutil.rmtree(root / "probe", ignore_errors=True)
    if not keep and root.is_dir() and not any(root.iterdir()):
        _prune(private)


def _prune(private):
    """Drop this invocation's whole subtree, `_workers/` with it if it is done. The
    parent's emptiness is not tested first: another scene of the same run may take or
    leave it between the test and the call.
    """
    shutil.rmtree(scene_paths.OUTPUT_ROOT / private, ignore_errors=True)
    try:
        (scene_paths.OUTPUT_ROOT / private).parent.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
