"""Object-centric completion with **SAM 3D Objects**.

Segment one building out of a POV frame and let an object-centric generator invent
the parts the camera never saw. SAM 3D Objects hallucinates occluded and truncated
structure willingly, and additionally returns the object's pose, scale and a metric
pointmap in the camera frame -- which is what lets the asset go back into the scene.

The generator needs its own conda environment, so the package is split around that
boundary: everything here runs in the repo's environment except `sam3d_worker.py`,
which runs under the sam3d-objects interpreter and imports nothing from this repo.
`env.py` finds that interpreter; `generation.py` does the file-based hand-off.

The SAM 3 segmentation stage is imported from `src.data.objects` rather than
duplicated, and `paths.py` reuses that package's run-directory layout.
"""
