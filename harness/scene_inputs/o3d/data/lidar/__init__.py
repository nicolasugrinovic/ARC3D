"""The lidar side of a scene: the accumulated cloud, and instances on it.

`acc_lidar.py` is where a scene starts -- every keyframe's LIDAR_TOP sweep in one
cloud, in the first keyframe's sensor frame, which is the reference frame every later
stage measures in. `instances.py` works on that cloud, turning one semantic class into
instances and keeping the ones that are buildings.

`o3d/data/segmentation/` is the image half of the same scene, with SAM 3.
"""
