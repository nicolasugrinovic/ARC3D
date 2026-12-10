"""One contact sheet per object: every frame that object was seen in, in order.

An object folder holds a cutout and a mask per frame, and the question a grid answers --
did the tracker keep the same physical object across the sequence -- only the cutouts
speak to, so the masks are skipped.

The unit of work is a *class within one camera*, because that is the unit the question
is asked about: the tracker splits one prompt into `building_00 .. building_09`, and
telling a real split from a re-detection of the same wall means looking at all of them
together. Each instance gets its own sheet, written beside its folder:

    <the scene's segmentation stage>/<CAMERA>/
        <class>_<nn>/              the folders read
        <class>_<nn>_grid.jpg      what this writes

Cells are a fixed size and the cutouts are not, so each is fitted into its cell and
centred on a dark plate; the cutout's background is black already, so the padding reads
as part of the frame. Each cell carries its file's `<ttt>` prefix, a grid of twenty
near-identical cars being useful only if you can say when each was seen.

    python o3d/data/segmentation/object_grid.py <camera_dir> car --cell 512 --cols 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if p.name == "o3d").parent))

from o3d.data.segmentation import outputs as out_utils

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_PLATE = (18, 18, 18)


def class_object_dirs(camera_dir, class_name):
    """The instance folders of one class inside a camera folder, by object id. The class
    is matched through `outputs.object_name`'s slug, and sorted numerically since an
    id past 99 outgrows the zero padding.
    """
    camera_dir = Path(camera_dir)
    prefix = f"{out_utils.slugify(class_name)}_"

    found = []
    for path in camera_dir.iterdir():
        if not path.is_dir() or not path.name.startswith(prefix):
            continue
        suffix = path.name[len(prefix) :]
        # `pole_00` is a pole, `police_car_00` is not a `pole`.
        if suffix.isdigit():
            found.append((int(suffix), path))
    return [path for _, path in sorted(found)]


def object_images(object_dir):
    """The cutouts of one object folder, in capture order; the masks and anything else
    dropped in the folder are not.
    """
    object_dir = Path(object_dir)
    name = object_dir.name
    paths = [
        path
        for path in object_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in (".jpg", ".jpeg", ".png")
        and path.stem.endswith(f"_{name}")
    ]
    return sorted(paths)


def _frame_label(path, name):
    """The `<ttt>` prefix of a cutout filename, or the stem if it has none."""
    stem = path.stem
    suffix = f"_{name}"
    return stem[: -len(suffix)] if stem.endswith(suffix) else stem


def cell_shape(sources, size, ratio_limit=4.0):
    """(width, height) of a cell: `size` on the long side of the typical cutout. A
    square cell wastes most of its area, a folder holding one object whose frames all
    have roughly one shape. The median aspect, clamped so one sliver cannot flatten
    the sheet.

    A source is a path to open or an image already in hand, here and in `_cell`: a
    caller that has to prepare its cells (a mask cropped to its silhouette) still
    lays them out with these.
    """
    aspects = []
    for source in sources:
        if isinstance(source, Image.Image):
            aspects.append(source.width / max(1, source.height))
            continue
        with Image.open(source) as image:
            aspects.append(image.width / max(1, image.height))
    aspect = float(np.clip(np.median(aspects), 1.0 / ratio_limit, ratio_limit))
    if aspect >= 1.0:
        return size, max(1, int(round(size / aspect)))
    return max(1, int(round(size * aspect))), size


def _cell(source, shape, label, margin=4):
    """One cutout fitted into a `shape` plate, labelled with its frame."""
    cell_w, cell_h = shape
    image = (source if isinstance(source, Image.Image) else Image.open(source)).convert("RGB")
    scale = min(cell_w / image.width, cell_h / image.height)
    width = max(1, int(round(image.width * scale)))
    height = max(1, int(round(image.height * scale)))
    resized = np.asarray(image.resize((width, height), Image.LANCZOS))

    canvas = np.full((cell_h, cell_w, 3), _PLATE, dtype=np.uint8)
    y0 = (cell_h - height) // 2
    x0 = (cell_w - width) // 2
    canvas[y0 : y0 + height, x0 : x0 + width] = resized

    if label:
        (text_w, text_h), _ = cv2.getTextSize(label, _FONT, 0.5, 1)
        cv2.rectangle(canvas, (0, 0), (text_w + 8, text_h + 8), (0, 0, 0), -1)
        cv2.putText(canvas, label, (4, text_h + 3), _FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    if margin:
        canvas = np.pad(
            canvas,
            ((margin, margin), (margin, margin), (0, 0)),
            constant_values=0,
        )
    return canvas


def build_grid(object_dir, cell=256, cols=None, margin=4):
    """The contact sheet of one object folder, as a PIL image, or None when it holds no
    cutouts.
    """
    object_dir = Path(object_dir)
    paths = object_images(object_dir)
    if not paths:
        return None

    shape = cell_shape(paths, cell)
    if cols is None:
        # A square sheet, not a square arrangement: wide cells want fewer
        # columns.
        cols = max(1, int(round(np.sqrt(len(paths) * shape[1] / shape[0]))))
    cols = min(cols, len(paths))
    rows = int(np.ceil(len(paths) / cols))

    cells = [_cell(path, shape, _frame_label(path, object_dir.name), margin) for path in paths]
    blank = np.zeros_like(cells[0])
    cells += [blank] * (rows * cols - len(cells))

    grid = np.vstack([np.hstack(cells[r * cols : (r + 1) * cols]) for r in range(rows)])
    return Image.fromarray(grid)


def write_grid(object_dir, cell=256, cols=None, margin=4, quality=95):
    """Write `<object>_grid.jpg` beside the object folder. Returns its path."""
    object_dir = Path(object_dir)
    grid = build_grid(object_dir, cell=cell, cols=cols, margin=margin)
    if grid is None:
        return None
    path = object_dir.parent / f"{object_dir.name}_grid.jpg"
    out_utils._save(grid, path, quality=quality)
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("camera_dir", type=Path, help="Camera folder of a segmentation run")
    parser.add_argument("class_name", help="Class to grid; every instance of it gets a sheet")
    parser.add_argument("--cell", type=int, default=256, help="Cell long side, in px")
    parser.add_argument("--cols", type=int, default=None, help="Columns; default a roughly square sheet")
    parser.add_argument("--margin", type=int, default=4, help="Gap between cells, in px")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if not args.camera_dir.is_dir():
        print(f"not a directory: {args.camera_dir}")
        return 1

    object_dirs = class_object_dirs(args.camera_dir, args.class_name)
    if not object_dirs:
        print(f"no '{args.class_name}' instances in {args.camera_dir}")
        return 1

    written = 0
    for object_dir in object_dirs:
        path = write_grid(
            object_dir,
            cell=args.cell,
            cols=args.cols,
            margin=args.margin,
            quality=args.quality,
        )
        if path is None:
            print(f"skip {object_dir}: no cutouts")
            continue
        count = len(object_images(object_dir))
        print(f"{path}  ({count} frames)")
        written += 1

    if not written:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
