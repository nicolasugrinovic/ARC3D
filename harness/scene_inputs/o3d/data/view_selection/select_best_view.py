"""One frame per object: the view SAM 3D has the best chance of reconstructing.

`segment_sequence.py` writes every appearance of every object over a sequence -- twenty
views of one building, most useless as a SAM 3D input because the object runs off the
image edge, is sliced by a pole, or was smeared by the ego motion. This picks the one
view worth lifting to 3D and copies it out, so `asset_from_mask.py` can be pointed
straight at it. Everything is computed from what the segmentation run already wrote,
plus the original nuScenes frame it names (a Laplacian on the cutout would be dominated
by its own black plate).

The signals, most decisive first:

    truncation   a mask touching the image border means SAM 3D will invent the missing
                 half -- a reject, not a penalty. An object with no untruncated view
                 falls back to the least truncated one, marked `fallback`.
    integrity    what separates "occluded" from "small": solidity against the convex
                 hull, fill against the hole-filled mask, and the largest connected
                 component's share -- a car split by a pole scores ~0.5 and loses.
    resolution   sqrt(area), so it reads as a pixel dimension.
    sharpness    variance of the Laplacian over the masked pixels only.
    confidence   the detector score, as a tiebreak.

    score = area_n**0.5 * solidity * fill * largest_cc * sharp_n**0.25 * (0.5 + 0.5*det)

with area and sharpness normalized per object across its own frames.

A sibling of the `segmentation/` stage it reduces, its object folders mirroring that
run's, same filenames, so anything reading a segmentation object folder reads these too:

    <the scene's segmentation_selected stage>/
        selection.json                     every camera, every object, one line each
        <CAMERA>.jpg                       that camera's picks on one sheet
        <CAMERA>/
            selection.json                 the chosen frame + all candidate scores
            <object>/<ttt>_<object>[_mask].jpg, scores.json
            inspect/<object>_ranked.jpg    the candidates, best first

    python -m o3d.data.view_selection.select_best_view scene-0012 --classes building
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from tqdm import tqdm

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if p.name == "o3d").parent))

from o3d.utils import paths as scene_paths
from o3d.data.segmentation import object_grid, outputs as out_utils

REPO_ROOT = scene_paths.REPO_ROOT
OUT_ROOT = scene_paths.OUTPUT_ROOT


# --- per-frame metrics ---
def border_fraction(mask, margin=1):
    """Share of the mask's pixels sitting on the image border. The truncation test
    proper is the box touching an edge; this quantifies how much is cut, which is
    what ranks the candidates when every one of them is truncated.
    """
    h, w = mask.shape
    band = np.zeros_like(mask)
    band[: margin + 1, :] = band[h - margin - 1 :, :] = True
    band[:, : margin + 1] = band[:, w - margin - 1 :] = True
    return float((mask & band).sum()) / max(1, int(mask.sum()))


def integrity(mask):
    """(solidity, fill, largest_cc) -- how whole the silhouette is. All three are 1.0
    for a clean blob and drop for a different reason: a bite out of the outline, a
    hole through it, and the object arriving in pieces.
    """
    area = int(mask.sum())
    if area == 0:
        return 0.0, 0.0, 0.0

    points = np.column_stack(np.nonzero(mask)[::-1]).astype(np.int32)
    hull_area = cv2.contourArea(cv2.convexHull(points))
    solidity = min(1.0, area / hull_area) if hull_area > 0 else 0.0

    fill = area / max(1, int(ndimage.binary_fill_holes(mask).sum()))

    labels, count = ndimage.label(mask)
    if count <= 1:
        largest = 1.0
    else:
        sizes = np.bincount(labels.ravel())[1:]
        largest = float(sizes.max()) / area
    return float(solidity), float(fill), largest


def sharpness(image_path, mask, box, erode=3):
    """Variance of the Laplacian over the object's pixels of the original frame.
    Restricted to the mask, whose plate would otherwise have infinite contrast, and
    eroded, the silhouette edge inside the frame being a real one.
    """
    if not Path(image_path).exists():
        return 0.0
    x0, y0, x1, y1 = box
    with Image.open(image_path) as handle:
        crop = np.asarray(handle.convert("L"))[y0 : y1 + 1, x0 : x1 + 1]

    inside = mask[y0 : y1 + 1, x0 : x1 + 1]
    if erode:
        inside = ndimage.binary_erosion(inside, iterations=erode)
    if inside.sum() < 32 or crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(crop.astype(np.float32), cv2.CV_32F)[inside].var())


def measure(mask_path, image_path, appearance, min_area, border_margin):
    """Every signal of one (object, frame), plus whether it is usable at all."""
    mask = out_utils.load_mask(mask_path)
    h, w = mask.shape
    area = int(mask.sum())
    x0, y0, x1, y1 = out_utils.mask_box(mask)

    truncated = x0 <= border_margin or y0 <= border_margin or x1 >= w - 1 - border_margin or y1 >= h - 1 - border_margin
    solidity, fill, largest_cc = integrity(mask)

    record = {
        "time_step": appearance["time_step"],
        "frame_idx": appearance["frame_idx"],
        "area_px": area,
        "box_xyxy": [x0, y0, x1, y1],
        "truncated": bool(truncated),
        "border_frac": round(border_fraction(mask, border_margin), 4),
        "solidity": round(solidity, 4),
        "fill": round(fill, 4),
        "largest_cc": round(largest_cc, 4),
        "sharpness": round(sharpness(image_path, mask, (x0, y0, x1, y1)), 2),
        "score_det": float(appearance.get("score", 0.0)),
        "mask": appearance["mask"],
        "cutout": appearance["cutout"],
    }
    record["reject"] = "truncated" if truncated else ("small" if area < min_area else None)
    return record


# --- ranking ---
def rank(records):
    """Score every candidate in place and return them best first. Area and sharpness are
    normalized within the object, both being meaningless in absolute terms. When
    nothing survives the truncation reject the set is re-ranked with a border penalty
    instead.
    """
    if not records:
        return [], False

    max_area = max(r["area_px"] for r in records) or 1
    max_sharp = max(r["sharpness"] for r in records) or 1.0

    for record in records:
        area_n = record["area_px"] / max_area
        sharp_n = record["sharpness"] / max_sharp
        record["score"] = round(
            area_n**0.5
            * record["solidity"]
            * record["fill"]
            * record["largest_cc"]
            * sharp_n**0.25
            * (0.5 + 0.5 * record["score_det"]),
            4,
        )

    keep = [r for r in records if r["reject"] is None]
    fallback = not keep
    if fallback:
        # Nothing clean: the reject becomes a penalty, and the caller is told.
        for record in records:
            record["score_fallback"] = round(record["score"] * (1.0 - record["border_frac"]), 4)
        keep = records
        keep.sort(key=lambda r: r["score_fallback"], reverse=True)
    else:
        keep.sort(key=lambda r: r["score"], reverse=True)

    rest = sorted((r for r in records if r not in keep), key=lambda r: r["score"], reverse=True)
    return keep + rest, fallback


# --- per-object work ---
def frame_images(objects_json):
    """time_step -> the original nuScenes frame it was segmented from."""
    with open(objects_json) as handle:
        payload = json.load(handle)
    return {frame["time_step"]: frame["image"] for frame in payload["frames"]}


def select_object(object_dir, images, min_area, border_margin):
    """Rank one object's frames and return (ordered records, fallback flag)."""
    with open(Path(object_dir) / "object_info.json") as handle:
        info = json.load(handle)

    records = []
    for appearance in info["appearances"]:
        mask_path = Path(object_dir) / appearance["mask"]
        if not mask_path.exists():
            continue
        records.append(
            measure(
                mask_path,
                images.get(appearance["time_step"], ""),
                appearance,
                min_area,
                border_margin,
            )
        )
    return rank(records)


def write_grid(entries, path, cell=256, cols=None, margin=4):
    """A contact sheet of `(cutout path, label, frame colour or None)` entries. The
    cells are `object_grid`'s, so a sheet here reads like the per-object ones.
    """
    entries = [entry for entry in entries if Path(entry[0]).exists()]
    if not entries:
        return None

    shape = object_grid.cell_shape([entry[0] for entry in entries], cell)
    if cols is None:
        cols = max(1, int(round(np.sqrt(len(entries) * shape[1] / shape[0]))))
    cols = min(cols, len(entries))
    rows = int(np.ceil(len(entries) / cols))

    cells = []
    for cutout, label, color in entries:
        cell_image = object_grid._cell(cutout, shape, label, margin)
        if color:
            cv2.rectangle(
                cell_image, (1, 1), (cell_image.shape[1] - 2, cell_image.shape[0] - 2), color, 3
            )
        cells.append(cell_image)

    cells += [np.zeros_like(cells[0])] * (rows * cols - len(cells))
    grid = np.vstack([np.hstack(cells[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_utils._save(Image.fromarray(grid), path)
    return path


def ranked_entries(object_dir, records):
    """One object's candidates, best first: the pick framed green, rejects red."""
    entries = []
    for index, record in enumerate(records):
        label = f"{record['time_step']} {record['score']:.2f}"
        if record["reject"]:
            label += f" {record['reject'][:4]}"
        color = (0, 200, 0) if index == 0 else ((200, 0, 0) if record["reject"] else None)
        entries.append((Path(object_dir) / record["cutout"], label, color))
    return entries


def camera_entries(out_dir, picks):
    """One camera's picks: the whole selection at a glance, one cell per object. Read
    from the copies, so a cell shows the file SAM 3D would get; a fallback pick is
    framed red.
    """
    entries = []
    for pick in picks:
        cutout = Path(out_dir) / pick["object"] / f"{pick['time_step']}_{pick['object']}.jpg"
        color = (200, 0, 0) if pick["fallback"] else None
        entries.append((cutout, f"{pick['object']} {pick['time_step']}", color))
    return entries


# --- driver ---
def object_dirs(camera_dir, classes):
    """The object folders of one camera, optionally restricted to some classes."""
    found = sorted(p for p in Path(camera_dir).iterdir() if p.is_dir() and p.name != "inspect")
    if not classes:
        return found
    prefixes = tuple(f"{out_utils.slugify(name)}_" for name in classes)
    return [p for p in found if p.name.startswith(prefixes)]


def select_camera(camera_dir, out_dir, classes, min_area, border_margin, grid=True):
    """Every object of one camera: pick, copy, report. Returns the picks."""
    camera_dir, out_dir = Path(camera_dir), Path(out_dir)
    images = frame_images(camera_dir / "objects.json")

    picks = []
    for object_dir in tqdm((object_dirs)(camera_dir, classes), desc="Selecting objects"):
        if not (object_dir / "object_info.json").exists():
            continue
        records, fallback = select_object(object_dir, images, min_area, border_margin)
        if not records:
            continue

        best = records[0]
        target = out_dir / object_dir.name
        target.mkdir(parents=True, exist_ok=True)
        for key in ("cutout", "mask"):
            shutil.copy2(object_dir / best[key], target / best[key])
        out_utils.write_json(
            target / "scores.json",
            {"object": object_dir.name, "best": best["time_step"], "fallback": fallback,
             "frames": records},
        )
        if grid:
            write_grid(
                ranked_entries(object_dir, records),
                out_dir / "inspect" / f"{object_dir.name}_ranked.jpg",
            )

        picks.append(
            {
                "object": object_dir.name,
                "time_step": best["time_step"],
                "frame_idx": best["frame_idx"],
                "score": best["score"],
                "fallback": fallback,
                "n_frames": len(records),
                "area_px": best["area_px"],
                "solidity": best["solidity"],
                "fill": best["fill"],
                "largest_cc": best["largest_cc"],
                "sharpness": best["sharpness"],
                "mask": str((out_dir / object_dir.name / best["mask"]).relative_to(OUT_ROOT)),
            }
        )

    # In the scene directory rather than the camera's: six of these side by side
    # is the review.
    if grid and picks:
        write_grid(camera_entries(out_dir, picks), out_dir.parent / f"{out_dir.name}.jpg")
    return picks


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("scene", help="Scene name, e.g. scene-0012")
    parser.add_argument("--name", default=scene_paths.DEFAULT_RUN, help="Run directory under output/")
    parser.add_argument("--seg_root", type=Path, default=None, help="The segmentation run to reduce")
    parser.add_argument("--cameras", nargs="+", default=None, help="Camera channels to process")
    parser.add_argument("--classes", nargs="+", default=None, help="Only these classes, e.g. building car")
    parser.add_argument("--min_area", type=int, default=2000, help="Reject masks smaller than this, in px")
    parser.add_argument("--border_margin", type=int, default=1, help="Px from the edge that still counts as touching it")
    parser.add_argument("--no_grid", action="store_true", help="Skip the ranked contact sheets")
    parser.add_argument("--commands", action="store_true", help="Print an asset_from_mask.py command per pick")
    parser.add_argument("--skip_existing", action="store_true", help="Do nothing when the selection.json is already there")
    return parser


def main(args=None):
    args = args if args is not None else build_parser().parse_args()
    print(f"selecting best views of {args.scene} into {args.name} ...")

    run_dir = scene_paths.repo_path(args.seg_root) if args.seg_root \
        else scene_paths.stage_dir(args.scene, scene_paths.SEGMENTATION, args.name)
    if not run_dir.is_dir():
        print(f"no segmentation run at {run_dir}")
        return 1

    # Written last, so it is there only for a selection that finished. Tested
    # before the output directory is created, so an older scene is found where a
    # reader of it would look.
    found = scene_paths.stage_dir(
        args.scene, scene_paths.SEGMENTATION_SELECTED, args.name) / "selection.json"
    if args.skip_existing and found.is_file():
        print(f"already selected ({found}), skipping")
        return 0

    cameras = args.cameras or sorted(
        p.name for p in run_dir.iterdir() if p.is_dir() and (p / "objects.json").exists()
    )
    out_root = scene_paths.stage_dir(
        args.scene, scene_paths.SEGMENTATION_SELECTED, args.name, create=True)

    summary = {}
    for camera in tqdm(cameras):
        camera_dir = run_dir / camera
        if not (camera_dir / "objects.json").exists():
            print(f"skip {camera}: no objects.json")
            continue

        out_dir = out_root / camera
        picks = select_camera(
            camera_dir,
            out_dir,
            args.classes,
            args.min_area,
            args.border_margin,
            grid=not args.no_grid,
        )
        if not picks:
            print(f"{camera}: nothing to select")
            continue

        out_utils.write_json(out_dir / "selection.json", {"camera": camera, "objects": picks})
        summary[camera] = picks

        print(f"\n{camera}")
        for pick in picks:
            flag = " (fallback: every view truncated)" if pick["fallback"] else ""
            print(
                f"  {pick['object']:<16} {pick['time_step']}  score {pick['score']:.3f}"
                f"  of {pick['n_frames']} frames{flag}"
            )
            if args.commands:
                print(
                    f"    python -m o3d.data.assets.asset_from_mask {args.scene} "
                    f"{camera} {pick['object']}"
                )

    if not summary:
        print("no objects selected")
        return 1

    out_utils.write_json(
        out_root / "selection.json",
        {"scene": args.scene, "run": str(run_dir), "cameras": summary},
    )
    print(f"\n{out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
