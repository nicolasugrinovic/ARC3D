"""SAM 3 over a whole camera sequence, with object identity preserved in time.

`objects/segmentation.py` wraps SAM 3's *image* mode: one frame in, every instance of a
phrase out, numbered by score. That numbering is the problem here -- run it on frames 7
and 8 and "car 2" is not the same car, so an output layout of one folder per object
would be grouping noise.

SAM 3's *video* mode is built for exactly this: one text prompt propagated through the
clip, returning a stable `obj_id` per masklet and re-running its detector as it goes, so
an object that only appears at frame 12 is picked up. Those ids are what the
`<camera>/<object>/` directories are keyed by.

Two modes, answering different questions. `track` (default) makes one object folder one
physical object, its files its trajectory. `per_frame` is the image mode frame by frame:
ids are per-frame ranks and do not refer to the same object across files -- cheaper, no
tracker, and right when the frames are only ever used one at a time.

The tracker is prompted once per phrase and the session is reused: `reset_state` clears
the masklets but keeps the decoded frames on the GPU, so ten prompts over one camera
cost one video load.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from o3d.data.objects.segmentation import load_image, resolve_sam3_checkpoint


@dataclass
class Instance:
    """One object seen in one frame."""

    object_id: int
    prompt: str
    mask: np.ndarray   # (H, W) bool, full frame resolution
    score: float


# --- staging ---
def stage_frames(image_paths, work_dir):
    """Symlink a camera's keyframes as `000.jpg, 001.jpg, ...` for the video loader,
    which sorts a directory by `int(stem)`. Symlinks rather than copies: this
    directory is scratch.
    """
    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    for index, path in enumerate(image_paths):
        link = work_dir / f"{index:03d}{Path(path).suffix.lower()}"
        os.symlink(Path(path).resolve(), link)
    return work_dir


# --- tracking mode ---
class SequenceTracker:
    """SAM 3 dense tracking, held open across the cameras of one run."""

    def __init__(self, checkpoint=None, version="sam3", score_threshold=0.5,
                 gpus=None, offload_video_to_cpu=False):
        from sam3.model_builder import build_sam3_video_predictor

        self.checkpoint_path = resolve_sam3_checkpoint(checkpoint, version)
        self.score_threshold = score_threshold
        self.offload_video_to_cpu = offload_video_to_cpu
        self.predictor = build_sam3_video_predictor(
            checkpoint_path=self.checkpoint_path, gpus_to_use=gpus,
        )

    def open_video(self, video_dir):
        """Decode a camera's frames once; returns the session id to prompt against."""
        response = self.predictor.handle_request(request=dict(
            type="start_session",
            resource_path=str(video_dir),
            offload_video_to_cpu=self.offload_video_to_cpu,
        ))
        return response["session_id"]

    def close_video(self, session_id):
        self.predictor.handle_request(request=dict(
            type="close_session", session_id=session_id,
        ))

    def track(self, session_id, prompt, prompt_frame=0):
        """Propagate one phrase through an open session, yielding `(frame_index,
        [Instance, ...])`. The session is reset first: upstream's own note is that
        reusing one for a second prompt without resetting silently returns wrong
        masks.
        """
        self.predictor.handle_request(request=dict(
            type="reset_session", session_id=session_id,
        ))
        self.predictor.handle_request(request=dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=int(prompt_frame),
            text=prompt,
            output_prob_thresh=self.score_threshold,
        ))
        stream = self.predictor.handle_stream_request(request=dict(
            type="propagate_in_video",
            session_id=session_id,
            output_prob_thresh=self.score_threshold,
        ))
        for response in stream:
            yield int(response["frame_index"]), _to_instances(response["outputs"], prompt)

    def unload(self):
        self.predictor = None


def _to_instances(outputs, prompt):
    """One frame of `propagate_in_video` output as `Instance`s, empties dropped."""
    object_ids = np.asarray(outputs["out_obj_ids"]).reshape(-1)
    masks = np.asarray(outputs["out_binary_masks"], dtype=bool)
    scores = np.asarray(outputs.get("out_probs", np.ones(len(object_ids)))).reshape(-1)

    instances = []
    for position, object_id in enumerate(object_ids.tolist()):
        mask = masks[position]
        if not mask.any():
            continue
        instances.append(Instance(
            object_id=int(object_id),
            prompt=prompt,
            mask=mask,
            score=float(scores[position]) if position < len(scores) else 1.0,
        ))
    return instances


# --- per-frame mode ---
class FrameSegmenter:
    """The image-mode wrapper, given the same interface as `SequenceTracker`. Object ids
    are per-frame detection ranks and are *not* stable across frames.
    """

    def __init__(self, checkpoint=None, version="sam3", score_threshold=0.5,
                 device="cuda", resolution=1008, max_image_size=None):
        from o3d.data.objects.segmentation import Sam3Segmenter

        self.segmenter = Sam3Segmenter(
            checkpoint=checkpoint, version=version, device=device,
            confidence_threshold=score_threshold, resolution=resolution,
        )
        self.checkpoint_path = self.segmenter.checkpoint_path
        self.max_image_size = max_image_size

    def segment_frame(self, image_path, prompts):
        """Set the image once, then prompt it with each phrase in turn, yielding
        `(prompt, [Instance, ...])`. `set_image` caches the backbone features, so the
        second phrase costs only the grounding head.
        """
        image = load_image(image_path, max_size=self.max_image_size)
        state = self.segmenter.set_image(image)
        for prompt in prompts:
            detections = self.segmenter.prompt(state, prompt)
            yield prompt, [
                Instance(object_id=det.index, prompt=prompt,
                         mask=det.mask, score=float(det.score))
                for det in detections
            ]

    def unload(self):
        self.segmenter.unload()
