"""What every stage needs, and no stage owns.

    paths.py      where one scene's results live: the scene directory and the
                  name of every stage under it
    outputs.py    where one run of the fit writes, and the files it leaves
    config.py     reading a run's configuration -- Hydra composes it, everything
                  below the entry points reads a plain dict
    geometry.py   putting a SAM 3D asset where the object actually is, in metres
    gpu.py        which GPUs a stage may take, and -- with `--wait` -- when;
                  also a command, `python -m o3d.utils.gpu`
    timing.py     per-stage wall-clock times for a run report

Nothing here imports from the stages, so any of them can import any of these.
"""
