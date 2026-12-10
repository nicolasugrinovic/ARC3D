"""Clean up a SAM 3 mask into something the generator can condition on.

The generator sees isolated objects, so the mask is not just a crop -- it *is* the shape
prior it starts from. Four failure modes matter:

  * **Holes.** Sky through an archway, or a dark window the mask dropped, becomes a
    tunnel through the generated geometry. Filled by default.
  * **Specks.** A stray blob from a neighbouring facade widens the bounding box, so a
    20-pixel speck can shrink the building to half the frame. Pruned by default.
  * **Occluder cuts.** A street-level facade is routinely sliced by a tree or a lamp
    post, which SAM 3 correctly excludes -- leaving the building as disconnected strips.
    This is why the default is `prune`, not `largest`: keeping only the biggest blob
    threw away 17% of a facade merely interrupted by a tree. `--mask_close` then bridges
    the thin cuts back together.
  * **A one-pixel-tight boundary.** Cutting exactly on the mask edge leaves a fringe of
    background colour, so `--mask_erode` trades a sliver of the object for a clean edge.

All operations are on the boolean mask; the feathering that softens the *alpha* happens
in `cutout.py`, after the crop.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def fill_holes(mask):
    """Close interior holes (windows, archways, mask dropouts)."""
    return ndimage.binary_fill_holes(mask)


def largest_component(mask):
    """Keep only the biggest connected blob -- drops specks on other objects."""
    labels, n_labels = ndimage.label(mask)
    if n_labels <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n_labels + 1))
    return labels == (int(np.argmax(sizes)) + 1)


def drop_small_components(mask, min_frac=0.02):
    """Drop blobs smaller than `min_frac` of the mask's total area."""
    labels, n_labels = ndimage.label(mask)
    if n_labels <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n_labels + 1))
    keep = np.flatnonzero(sizes >= min_frac * sizes.sum()) + 1
    return np.isin(labels, keep)


def morph(mask, pixels):
    """Dilate (`pixels` > 0) or erode (`pixels` < 0) with a disc kernel."""
    if pixels == 0:
        return mask
    return _morph_op(mask, cv2.dilate if pixels > 0 else cv2.erode, abs(int(pixels)))


def close(mask, pixels):
    """Morphological closing -- bridges cuts thinner than `pixels` without growing the
    outer silhouette, which is how an occluding pole or branch is spanned.
    """
    if pixels <= 0:
        return mask
    return _morph_op(mask, cv2.morphologyEx, int(pixels), op=cv2.MORPH_CLOSE)


def _morph_op(mask, func, radius, op=None):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    array = mask.astype(np.uint8)
    result = func(array, op, kernel) if op is not None else func(array, kernel)
    return result.astype(bool)


COMPONENT_MODES = ("prune", "largest", "all")


def refine_mask(
    mask,
    fill=True,
    components="prune",
    min_component_frac=0.02,
    close_px=0,
    erode=0,
    dilate=0,
):
    """Apply the cleanup chain in the order that makes each step meaningful.

    Components are resolved first, on the raw blobs, so pruning judges each fragment on
    its own size before anything bridges them. Closing then reconnects what an occluder
    split, hole filling works on the reconnected shape, and the dilate/erode pair runs
    last so its pixel budget is spent on the final silhouette. `components` is "prune",
    "largest" or "all".
    """
    mask = np.asarray(mask, dtype=bool)
    if components == "largest":
        mask = largest_component(mask)
    elif components == "prune" and min_component_frac > 0:
        mask = drop_small_components(mask, min_component_frac)
    if close_px:
        mask = close(mask, close_px)
    if fill:
        mask = fill_holes(mask)
    if dilate:
        mask = morph(mask, abs(dilate))
    if erode:
        mask = morph(mask, -abs(erode))
    return mask


def mask_stats(raw, refined):
    """What the cleanup changed, for the run report."""
    raw_area, refined_area = int(raw.sum()), int(refined.sum())
    return {
        "raw_area_px": raw_area,
        "refined_area_px": refined_area,
        "area_delta_frac": round((refined_area - raw_area) / max(raw_area, 1), 4),
        "n_components_raw": int(ndimage.label(raw)[1]),
        "n_components_refined": int(ndimage.label(refined)[1]),
    }
