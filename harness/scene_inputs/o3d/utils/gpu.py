"""Which GPUs a stage may take, and -- with `--wait` -- when.

Every stage that shards over GPUs asks the same two questions: which cards are free, and
what to do when none are. `choose_gpus` answers both, and the answer is shared so that
every stage agrees on what "free" means. `--min_free_mem` (default 20 GB) is the memory
test: a card without room for the weights is somebody else's. `--max_util` is the
utilization test, off unless a caller asks for it: on a 48 GB card a neighbour's job
leaves room for a second one, so memory alone calls a busy card free.

When nothing passes, the default is to fail -- a stage that cannot have a GPU stops
rather than crawls. `--wait` replaces that with a poll until a card comes free, which is
what you want when the run is queued behind your own earlier job. Waiting is for *one*
card by default, not for all of `--max_gpus`: starting on one the moment it frees beats
idling until three do.

As a command it prints the indices it would use, so a stage with no flag of its own gets
the same behaviour from its launcher:

    CUDA_VISIBLE_DEVICES=$(python -m o3d.utils.gpu --wait --max_gpus 1) python run_optim_pipeline.py

Diagnostics go to stderr, so only the indices are on stdout. Nothing here reserves
anything: two processes waiting on the same last card will both be told about it and
will both take it. The point is to fill the cards, not to schedule them.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

#: A SAM 3D shard needs the 12 GB of weights plus its activations.
DEFAULT_MIN_FREE_MB = 20000

#: Percent utilization above which a card is taken, whatever its free memory.
DEFAULT_MAX_UTIL = 50

#: Seconds between polls while waiting, and between the lines that report it.
DEFAULT_POLL_S = 30
DEFAULT_REPORT_S = 300


def _log(message):
    """Diagnostics go to stderr: stdout is the indices, for `$(...)`."""
    print(message, file=sys.stderr, flush=True)


def query_gpus():
    """[(index, free MiB, utilization %)] from nvidia-smi, or [] if it is absent."""
    try:
        output = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        _log(f"[warn] nvidia-smi unavailable ({error}); falling back to one GPU")
        return []

    gpus = []
    for line in output.strip().splitlines():
        index, total, used, util = (field.strip() for field in line.split(","))
        gpus.append((int(index), int(total) - int(used), int(util)))
    return gpus


def visible_devices():
    """The indices CUDA_VISIBLE_DEVICES allows, or None if it allows everything.
    Honoured as a restriction everywhere below: a run told to stay off a GPU must not
    wait for it either.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return None
    return {int(part) for part in visible.split(",") if part.strip().isdigit()}


def available(gpus, min_free_mb=DEFAULT_MIN_FREE_MB, max_util=None, allowed=None):
    """The indices of `gpus` that pass both tests, most free memory first."""
    free = [(index, free_mb) for index, free_mb, util in gpus
            if free_mb >= min_free_mb
            and (max_util is None or util <= max_util)
            and (allowed is None or index in allowed)]
    free.sort(key=lambda item: (-item[1], item[0]))
    return [index for index, _ in free]


def _describe(gpus, allowed=None):
    """What every card is doing, for the message that says none of them is free."""
    return ", ".join(f"{index}:{free_mb} MiB free {util}%"
                     for index, free_mb, util in gpus
                     if allowed is None or index in allowed)


def _requirement(min_free_mb, max_util):
    wanted = f"{min_free_mb} MiB free"
    return wanted if max_util is None else f"{wanted} and <={max_util}% utilization"


def _elapsed(seconds):
    seconds = int(seconds)
    return f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


def wait_for_gpus(min_free_mb=DEFAULT_MIN_FREE_MB, max_util=None, allowed=None,
                  need=1, poll_s=DEFAULT_POLL_S, timeout_s=None,
                  report_s=DEFAULT_REPORT_S):
    """Poll nvidia-smi until `need` GPUs are free; return them, best first. Raises
    SystemExit on `timeout_s` or Ctrl-C -- a wait is a normal thing to give up on.
    """
    started = time.monotonic()
    deadline = None if not timeout_s or timeout_s <= 0 else started + timeout_s
    wanted = _requirement(min_free_mb, max_util)
    reported = None

    while True:
        gpus = query_gpus()
        if not gpus:                       # no nvidia-smi: nothing to wait for
            return []
        chosen = available(gpus, min_free_mb, max_util, allowed)
        if len(chosen) >= need:
            if reported is not None:
                _log(f"[gpus] {chosen[:need]} free after "
                     f"{_elapsed(time.monotonic() - started)}")
            return chosen

        now = time.monotonic()
        if reported is None or now - reported >= report_s:
            waited = "" if reported is None else f", {_elapsed(now - started)} so far"
            _log(f"[gpus] waiting for {need} GPU(s) with {wanted} "
                 f"({_describe(gpus, allowed)}){waited}")
            reported = now
        if deadline is not None and now + poll_s > deadline:
            raise SystemExit(
                f"[gpus] gave up after {_elapsed(now - started)} waiting for "
                f"{need} GPU(s) with {wanted} ({_describe(gpus, allowed)})")
        try:
            time.sleep(poll_s)
        except KeyboardInterrupt:
            raise SystemExit(
                f"[gpus] wait interrupted after {_elapsed(time.monotonic() - started)}")


def choose_gpus(explicit=None, max_gpus=None, min_free_mb=DEFAULT_MIN_FREE_MB,
                max_util=None, wait=False, need=1, poll_s=DEFAULT_POLL_S,
                timeout_s=None):
    """The GPU indices to shard over, most free memory first. Physical indices, since
    that is what the workers are handed as CUDA_VISIBLE_DEVICES. `explicit` takes
    them free or not and never waits: naming a card is saying you know what is on it.
    """
    allowed = visible_devices()

    if explicit:
        chosen = [index for index in explicit if allowed is None or index in allowed]
        if not chosen:
            raise SystemExit(
                f"--gpus {explicit} is outside "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}")
    else:
        gpus = query_gpus()
        if not gpus:
            chosen = sorted(allowed) if allowed else [0]
        else:
            chosen = available(gpus, min_free_mb, max_util, allowed)
            if len(chosen) < need and wait:
                chosen = wait_for_gpus(min_free_mb, max_util, allowed, need=need,
                                       poll_s=poll_s, timeout_s=timeout_s)
            if not chosen:
                raise SystemExit(
                    f"no GPU has {_requirement(min_free_mb, max_util)} "
                    f"({_describe(gpus, allowed)}) -- wait for one with --wait, "
                    "lower --min_free_mem, or name one with --gpus")

    if max_gpus is not None:
        chosen = chosen[:max(1, max_gpus)]
    return chosen


def add_wait_args(group):
    """`--wait` and its two knobs, the same three flags in every stage."""
    group.add_argument("--wait", action="store_true", help="Poll for a free GPU instead of failing when none is")
    group.add_argument("--wait_poll", type=float, default=DEFAULT_POLL_S, help="Seconds between nvidia-smi polls while waiting")
    group.add_argument("--wait_timeout", type=float, default=0, help="Give up after this many seconds; 0 waits indefinitely")
    return group


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m o3d.utils.gpu",
        description="Print the GPUs a stage should use, one per line or "
                    "comma-separated, most free memory first.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--max_gpus", type=int, default=None, help="Print at most this many")
    parser.add_argument("--gpus", type=int, nargs="+", default=None, help="Use exactly these indices, free or not")
    parser.add_argument("--min_free_mem", type=int, default=DEFAULT_MIN_FREE_MB, help="MiB a GPU must have free to count as free")
    parser.add_argument("--max_util", type=int, default=None, help="Percent utilization above which a GPU is taken")
    parser.add_argument("--need", type=int, default=1, help="How many GPUs --wait waits for")
    parser.add_argument("--sep", default=",", help="Separator between indices")
    add_wait_args(parser)
    args = parser.parse_args(argv)

    chosen = choose_gpus(args.gpus, args.max_gpus, args.min_free_mem,
                         max_util=args.max_util, wait=args.wait,
                         need=max(1, args.need), poll_s=args.wait_poll,
                         timeout_s=args.wait_timeout)
    print(args.sep.join(str(index) for index in chosen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
