"""A segmentation run as one video: the whole rig, one frame per keyframe.

A folder of frames per camera would be 13 MB a camera and six
directories to scrub in step -- while the question they answer is about one *moment* of
the drive, not one camera of it: did the tracker hold this object as the car went past,
and did the object the front camera named survive into the one beside it. So they are
not kept as images at all. They are drawn into one mp4, the three forward cameras over
the three rear ones, as nuScenes lays the rig out.

Everything is read back off disk -- the masks the run wrote, and the frames its
`objects.json` names -- so this needs no GPU and no nuScenes, and a run that is already
segmented can be filmed again on its own:

    python -m o3d.data.segmentation.inspect_video scene-0103 --name processed_data/03_assets/<bucket>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import imageio
import numpy as np
from PIL import Image

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if p.name == "o3d").parent))

from o3d.data.segmentation import outputs as out_utils
from o3d.utils import paths as scene_paths

#: The six cameras as nuScenes lays them out: forward row above, rear row below.
GRID = [["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"],
        ["CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]]
VIDEO_NAME = "inspect_objects.mp4"


def grid_of(exp_dir):
    """nuScenes' layout, or one row of the data's own cameras (harness port)."""
    found = sorted(p.name for p in Path(exp_dir).iterdir() if p.is_dir() and p.name.startswith("CAM_"))
    return GRID if all(any(c in row for row in GRID) for c in found) else [found]


def camera_run(exp_dir, channel):
    """({frame_idx: [(object, mask path, score)]}, {frame_idx: image}) of one camera."""
    camera = out_utils.camera_dir(exp_dir, channel, create=False)
    report = camera / "objects.json"
    if not report.is_file():
        return {}, {}
    frames = {int(frame["frame_idx"]): frame["image"]
              for frame in json.loads(report.read_text())["frames"]}
    appearances = {}
    for path in sorted(camera.iterdir()):
        info = path / "object_info.json"
        if not (path.is_dir() and info.is_file()):
            continue
        entry = json.loads(info.read_text())
        for appearance in entry["appearances"]:
            appearances.setdefault(int(appearance["frame_idx"]), []).append(
                (entry["object"], path / appearance["mask"], appearance["score"]))
    return appearances, frames


def cell(appearances, frames, frame_idx, size):
    """One camera at one keyframe, overlaid and scaled to the grid; None when that
    camera has no such frame -- a run over three cameras still films in the rig's
    layout, with the other three black.
    """
    if frame_idx not in frames:
        return None
    entries = [(name, out_utils.load_mask(path), score)
               for name, path, score in sorted(appearances.get(frame_idx, []))]
    overlay = out_utils.draw_objects(Image.open(frames[frame_idx]).convert("RGB"), entries)
    return np.asarray(overlay.resize(size, Image.BILINEAR))


def write_video(exp_dir, out_path=None, fps=2, cell_width=640):
    """The run's video, or None when nothing has been segmented yet."""
    exp_dir = Path(exp_dir)
    grid = grid_of(exp_dir)
    cameras = {channel: camera_run(exp_dir, channel)
               for row in grid for channel in row}
    cameras = {channel: run for channel, run in cameras.items() if run[1]}
    if not cameras:
        return None

    first = next(iter(cameras.values()))
    width, height = Image.open(next(iter(first[1].values()))).size
    # Even, because H.264 refuses odd dimensions.
    size = (cell_width, 2 * round(cell_width * height / width / 2))
    indices = sorted({idx for _, frames in cameras.values() for idx in frames})

    out_path = Path(out_path) if out_path else exp_dir / VIDEO_NAME
    with imageio.get_writer(out_path, fps=fps, macro_block_size=None) as writer:
        for frame_idx in indices:
            canvas = np.zeros((len(grid) * size[1], len(grid[0]) * size[0], 3), np.uint8)
            for row, channels in enumerate(grid):
                for column, channel in enumerate(channels):
                    if channel not in cameras:
                        continue
                    tile = cell(*cameras[channel], frame_idx, size)
                    if tile is None:
                        continue
                    y, x = row * size[1], column * size[0]
                    canvas[y:y + size[1], x:x + size[0]] = tile
                    cv2.putText(canvas, f"{channel} {out_utils.time_step(frame_idx)}",
                                (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (255, 255, 255), 1, cv2.LINE_AA)
            writer.append_data(canvas)
    print(f"[video] {len(indices)} frame(s), {len(cameras)} camera(s) "
          f"-> {scene_paths.repo_path(out_path)}")
    return out_path


def build_parser():
    parser = argparse.ArgumentParser(
        description="Film a segmentation run: the six cameras in one 2x3 video.")
    parser.add_argument("scene", help="Scene name, e.g. scene-0103")
    parser.add_argument("--name", default=scene_paths.DEFAULT_RUN, help="Run directory under output/")
    parser.add_argument("--fps", type=int, default=2, help="Frames per second")
    parser.add_argument("--cell_width", type=int, default=640, help="Width of one camera in the grid")
    parser.add_argument("--out", default=None, help="Video path; default inspect_objects.mp4 beside the cameras")
    return parser


def main(args=None):
    args = args or build_parser().parse_args()
    exp_dir = out_utils.experiment_dir(args.scene, args.name, create=False)
    if not exp_dir.is_dir():
        raise SystemExit(f"no segmentation run at {scene_paths.repo_path(exp_dir)}")
    return write_video(exp_dir, args.out, fps=args.fps, cell_width=args.cell_width)


if __name__ == "__main__":
    main()
