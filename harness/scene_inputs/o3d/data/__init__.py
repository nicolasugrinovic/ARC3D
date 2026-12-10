"""Everything that produces the inputs the fit consumes.

    lidar/          the accumulated cloud, and the instances and boxes on it
    segmentation/   SAM 3 over a whole sequence: every object, every camera
    view_selection/ one frame per object, and which masks are the same object
    objects/        the image side of one object: prompt, mask, cutout
    assets/         SAM 3D Objects: a mask in, a completed asset out
    ma/             MapAnything over a scene, and merged with the lidar

    nuscenes_io.py  scenes, keyframes and calibrated cameras, in the reference
                    frame `lidar/acc_lidar.py` accumulates into
    ss3dm_io.py     the SS3DM benchmark answering those same lookups, so the
                    stages above read it without knowing which dataset it is
    frames.py       an image path -> that calibrated frame and its lidar
    camera_frame.py stage 2 render cameras for the POV+MA window
    loaders.py      what the fit reads off disk: camera, mask, mesh, photo
"""
