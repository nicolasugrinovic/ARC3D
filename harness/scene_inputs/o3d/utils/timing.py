"""Per-stage wall-clock times for a run report.

A dict of stage name to elapsed seconds, filled by `with timer("stage"):`:

    timer = Timer()
    with timer("segment"):
        ...
    report["timings"] = timer.as_dict()

Re-entering a name overwrites it, so a stage inside a loop reports its last pass.
"""
from __future__ import annotations

import time


class Timer:
    """Accumulate per-stage wall-clock times for the run report."""

    def __init__(self):
        self.stages = {}

    def __call__(self, name):
        return _TimerScope(self, name)

    def as_dict(self):
        return {name: round(seconds, 2) for name, seconds in self.stages.items()}


class _TimerScope:
    def __init__(self, timer, name):
        self.timer = timer
        self.name = name

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *exc_info):
        self.timer.stages[self.name] = time.time() - self.start
        return False
