"""Turning a mask into a 3D asset with SAM 3D Objects.

`asset_from_mask` is one object, `asset_from_mask_scene` is a whole scene over
several GPUs, and `lidar_pointmap` conditions the generator on the object's own
lidar returns instead of on MoGe's predicted pointmap.

`sam3d/` is the generator those three drive. It lives here because nothing
outside this package calls it: the image side of a run comes from
`o3d/data/objects/`, and the placement side reads only what a run leaves on disk.
"""
