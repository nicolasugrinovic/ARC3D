"""outdoor3D's image stages (outdoor3D d317d1e, src/), ported for harness/scene_inputs/run.py:
the LiDAR accumulation, SAM 3 segmentation, the best view per camera, the cross-view groups, the best cross-view and
SAM 3D generation, with the modules they import. Changed from outdoor3D: the package name (src -> o3d), the output
root (the machine config's inputs_root, toolkit/machine.py), the data's own cameras instead of nuScenes' six, and no SS3DM
adapter, lidar instances or borrowed asset buckets. The package docstrings below are outdoor3D's and may name modules
that are not ported.
"""
import pathlib
import sys

sys.path.append(str(pathlib.Path(__file__).resolve().parents[3]))  # the checkout, for the machine config
