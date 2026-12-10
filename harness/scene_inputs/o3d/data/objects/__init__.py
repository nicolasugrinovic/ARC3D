"""Segmenting one object out of a POV image, and cutting it out.

The image-side half of object-centric completion -- prompt SAM 3, clean the mask,
compose the cutout, name the run directory. Nothing here generates geometry:
`o3d/data/assets/sam3d/` is the generator that consumes these cutouts, and
`o3d/data/segmentation/` reuses the same mask and cutout code for its
sequence-level runs.

    segmentation.py   SAM 3 promptable segmentation, wrapped down to `Detection`
    selection.py      filter the detections, and report what predicts a bad one
    masks.py          clean a raw mask into a usable silhouette
    cutout.py         compose (image, mask) into the RGBA cutout, and crop it
    visualization.py  the inspection image for the chosen instance
    paths.py          run-directory layout, shared with `o3d/data/assets/sam3d/paths.py`
"""
