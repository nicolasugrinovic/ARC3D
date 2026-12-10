"""Narrow SAM 3's detections down, and describe what came back.

A prompt that matches nine buildings gives nine detections; `filter_detections` drops
the ones too small or too weak to be worth reconstructing. The rest of the module is
reporting rather than choosing: `touches_border` and `occlusion_report` are the two cues
that predict a weak reconstruction, recorded so a bad asset can be explained after the
fact. Every function works on the same score-sorted list `Sam3Segmenter` returns, so the
index in the report and the index in the overlay identify the same instance.
"""
from __future__ import annotations

import numpy as np


def filter_detections(detections, min_area_frac=0.0, min_score=0.0):
    """Drop instances too small or too weak to be worth a 3D reconstruction."""
    return [
        det for det in detections
        if det.area / float(det.mask.size) >= min_area_frac and det.score >= min_score
    ]


def touches_border(mask, margin=2):
    """Whether the mask runs into the image edge -- i.e. the object is cut off. Not a
    reason to refuse it, completing partial evidence being the point, but worth
    reporting.
    """
    return bool(
        mask[:margin].any() or mask[-margin:].any()
        or mask[:, :margin].any() or mask[:, -margin:].any()
    )


def occlusion_report(selected, detections):
    """How much of the chosen mask other instances overlap -- a rough occlusion cue."""
    others = [det for det in detections if det is not selected]
    if not others:
        return {"overlap_frac": 0.0, "n_overlapping": 0}
    union = np.zeros_like(selected.mask)
    n_overlapping = 0
    for det in others:
        overlap = det.mask & selected.mask
        if overlap.any():
            n_overlapping += 1
            union |= overlap
    return {
        "overlap_frac": round(float(union.sum()) / max(int(selected.mask.sum()), 1), 4),
        "n_overlapping": n_overlapping,
    }
