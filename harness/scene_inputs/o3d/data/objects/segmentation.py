"""SAM 3 promptable segmentation, wrapped down to what this pipeline needs.

SAM 3 is used in its *image* mode with an open-vocabulary text phrase: unlike SAM 2 it
returns every instance of the concept in one pass, which is exactly the enumeration the
object-centric pipeline wants -- one detection per building, each a candidate asset.

The upstream API is stateful: `set_image` caches the backbone features, then each prompt
re-runs only the grounding head against them. That is worth keeping when several prompts
are tried on one image, so `Sam3Segmenter` exposes the state through `set_image()` rather
than hiding it -- but the common one-shot path is a single `segment()` call.

The checkpoint is resolved from the local HuggingFace cache by default, so no network
access is needed; `--sam_checkpoint` overrides, and only if nothing is found does it fall
back to a Hub download.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from toolkit import machine

SAM3_REPO_ID = "facebook/sam3"
SAM3_CKPT_NAME = {"sam3": "sam3.pt", "sam3.1": "sam3.1_multiplex.pt"}

# Where the weights may already sit, checked before reaching the Hub.
_LOCAL_SEARCH_ROOTS = (
    os.environ.get("SAM3_CHECKPOINT_DIR"),
    os.environ.get("HF_HOME"),
    str(machine.path("hf_home")),
    str(Path.home() / ".cache" / "huggingface"),
)


@dataclass
class Detection:
    """One segmented instance, in the source image's pixel coordinates."""

    index: int          # rank in the returned list (score-sorted)
    score: float        # detection confidence, already multiplied by presence
    box: np.ndarray     # (4,) float, [x0, y0, x1, y1] in pixels
    mask: np.ndarray    # (H, W) bool
    prompt: str

    @property
    def area(self):
        """Mask area in pixels -- the default instance-selection criterion."""
        return int(self.mask.sum())

    @property
    def box_center(self):
        x0, y0, x1, y1 = self.box
        return float((x0 + x1) / 2), float((y0 + y1) / 2)

    def to_dict(self):
        return {
            "index": self.index,
            "prompt": self.prompt,
            "score": round(float(self.score), 4),
            "box_xyxy": [round(float(v), 1) for v in self.box],
            "area_px": self.area,
            "area_frac": round(self.area / float(self.mask.size), 5),
        }


def resolve_sam3_checkpoint(explicit=None, version="sam3"):
    """Find the SAM 3 weights locally; return None to let sam3 hit the Hub. `explicit`
    is returned as-is once it exists.
    """
    if explicit:
        path = Path(explicit).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {path}")
        return str(path)

    ckpt_name = SAM3_CKPT_NAME[version]
    repo_dir = f"models--facebook--{version}"
    for root in _LOCAL_SEARCH_ROOTS:
        if not root:
            continue
        root = Path(root)
        if not root.exists():
            continue
        # Both the raw HF layout and a plain directory are accepted.
        candidates = sorted(root.glob(f"hub/{repo_dir}/snapshots/*/{ckpt_name}"))
        candidates += sorted(root.glob(f"{repo_dir}/snapshots/*/{ckpt_name}"))
        candidates += sorted(root.glob(ckpt_name))
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return None


class Sam3Segmenter:
    """Text-promptable instance segmentation on a single image."""

    def __init__(
        self,
        checkpoint=None,
        version="sam3",
        device="cuda",
        confidence_threshold=0.5,
        resolution=1008,
    ):
        # Lazily: ~20 s and timm/ftfy, which a --dry_run should not pay for.
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.checkpoint_path = resolve_sam3_checkpoint(checkpoint, version)
        self.device = device
        self.model = build_sam3_image_model(
            device=device,
            checkpoint_path=self.checkpoint_path,
            load_from_HF=self.checkpoint_path is None,
        )
        self.processor = Sam3Processor(
            self.model,
            resolution=resolution,
            device=device,
            confidence_threshold=confidence_threshold,
        )

    def _autocast(self):
        """SAM 3 runs in bfloat16 -- its ViT weights are cast, its inputs are not.
        Scoped to the calls that need it, so a generator later in the same process is
        unaffected.
        """
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda")

    def set_image(self, image):
        """Run the image backbone once; returns the state to prompt against."""
        with self._autocast():
            return self.processor.set_image(image.convert("RGB"))

    def prompt(self, state, text, boxes=None):
        """Prompt an image state and return score-sorted `Detection`s. `boxes` are
        optional (x0, y0, x1, y1, positive) exemplars in normalized coordinates, to
        disambiguate a phrase the text alone cannot.
        """
        with self._autocast():
            state = self.processor.set_text_prompt(prompt=text, state=state)
            for x0, y0, x1, y1, positive in boxes or []:
                cxcywh = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
                state = self.processor.add_geometric_prompt(
                    box=cxcywh, label=bool(positive), state=state
                )
        return self._to_detections(state, text)

    def segment(self, image, text, boxes=None):
        """One-shot convenience: set the image, prompt it, return detections."""
        return self.prompt(self.set_image(image), text, boxes=boxes)

    @staticmethod
    def _to_detections(state, text):
        masks = state["masks"]        # (N, 1, H, W) bool
        boxes = state["boxes"]        # (N, 4) xyxy, pixels
        scores = state["scores"]      # (N,)
        if isinstance(masks, torch.Tensor):
            # `.float()` first: numpy cannot convert bfloat16.
            masks = masks.squeeze(1).cpu().numpy()
            boxes = boxes.float().cpu().numpy()
            scores = scores.float().cpu().numpy()
        order = np.argsort(-np.asarray(scores))
        return [
            Detection(
                index=rank,
                score=float(scores[i]),
                box=np.asarray(boxes[i], dtype=np.float64),
                mask=np.asarray(masks[i], dtype=bool),
                prompt=text,
            )
            for rank, i in enumerate(order)
        ]

    def unload(self):
        """Free the ~3 GB of SAM 3 weights before the generator is loaded."""
        self.processor = None
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_image(path, max_size=None):
    """Open an image as RGB, optionally downscaling its long side."""
    image = Image.open(path).convert("RGB")
    if max_size and max(image.size) > max_size:
        scale = max_size / max(image.size)
        new_size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    return image
