"""One frame per scene-level object: the best view of a cross-view group.

`select_best_view.py` reduces a segmentation run to one frame per *(camera, object)*,
and `cross_view_assoc.py` says which of those picks are the same physical thing. What
neither leaves is one frame per *object*: a facade four cameras saw is still four masks,
and everything downstream reconstructs that wall four times.

This closes the loop. A group's views are ranked against each other with exactly the
criterion `select_best_view.py` uses within a camera -- the same `measure` and `rank`,
imported rather than restated -- and the winner is copied out under the group's
scene-level name. A group only one camera saw is still measured and reported, so the
sheet and `scores.json` read the same for every group.

The candidates are the *selected* masks, so the question is the narrower "which camera
saw this best", with area and sharpness normalized across the group and the detector
score read from the `scores.json` the earlier stage left in each source folder.

A sibling of the `cross_view/` stage it reduces. There is no camera level -- a group's
views come from several -- so every object lands in one `ALL_VIEWS/` folder standing
where `select_best_view.py` writes `<CAMERA>/`, with otherwise identical object folders
renamed to the group's name:

    <the scene's cross_view_selected stage>/
        selection.json                     every group, one line each
        ALL_VIEWS.jpg                      every pick on one sheet, fallbacks red
        ALL_VIEWS/
            selection.json                 the picks + which camera each is from
            <group>/<ttt>_<group>[_mask].jpg, scores.json
            inspect/<group>_ranked.jpg     the candidates, best first

`ALL_VIEWS` is a folder name, not a camera channel: the camera each pick came from is
recorded in `selection.json` and `scores.json`, which is where a stage needing the
frame's pose has to read it from.

    python -m o3d.data.view_selection.select_best_crossview scene-0012 --classes building
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if p.name == "o3d").parent))

from o3d.utils import paths as scene_paths
from o3d.data.segmentation import outputs as out_utils
from o3d.data.view_selection.select_best_view import measure, rank, write_grid

OUT_ROOT = scene_paths.OUTPUT_ROOT

#: Stands where `select_best_view.py` writes `<CAMERA>/`. A group is not a
#: camera's, so its folder cannot be named after one.
ALL_VIEWS = "ALL_VIEWS"


# --- inputs ---
def resolve(path):
    """A path from `associations.json`, which records them relative to `output/` and
    leaves anything outside the output tree absolute.
    """
    path = Path(path)
    return path if path.is_absolute() else OUT_ROOT / path


def load_groups(cross_view_dir, classes=None):
    """The groups of an association run, optionally restricted to some classes."""
    payload = json.loads((Path(cross_view_dir) / "associations.json").read_text())
    groups = [group for group in payload.get("groups", []) if group.get("views")]
    if classes:
        wanted = {out_utils.slugify(name) for name in classes}
        groups = [g for g in groups if out_utils.slugify(g.get("class", "")) in wanted]
    return payload, groups


def frame_images(seg_root, camera):
    """time_step -> the original nuScenes frame, for one camera of a segmentation run.
    Needed for sharpness only, the Laplacian having to be taken on the frame.
    """
    objects_json = Path(seg_root) / camera / "objects.json"
    if not objects_json.is_file():
        return {}
    payload = json.loads(objects_json.read_text())
    return {frame["time_step"]: frame["image"] for frame in payload["frames"]}


def detector_score(object_dir, time_step):
    """The detector score of one selected view, from the `scores.json` beside it.
    Missing means 0.0, which applies to every candidate of the group equally.
    """
    scores_json = Path(object_dir) / "scores.json"
    if not scores_json.is_file():
        return 0.0
    for frame in json.loads(scores_json.read_text()).get("frames", []):
        if frame["time_step"] == time_step:
            return float(frame.get("score_det", 0.0))
    return 0.0


# --- per-group work ---
def view_record(view, images, min_area, border_margin):
    """Every signal of one view of a group, measured on its full-frame mask. Recomputed
    rather than copied, so the thresholds passed here are the ones that decide. The
    camera and per-camera object name are the only way back to the source frame.
    """
    mask_path = resolve(view["mask"])
    if not mask_path.is_file():
        return None

    object_dir = mask_path.parent
    appearance = {
        "time_step": view["time_step"],
        "frame_idx": view["frame_idx"],
        "score": detector_score(object_dir, view["time_step"]),
        "mask": mask_path.name,
        "cutout": Path(view["cutout"]).name,
    }
    record = measure(
        mask_path,
        images.get(view["camera"], {}).get(view["time_step"], ""),
        appearance,
        min_area,
        border_margin,
    )
    record["camera"] = view["camera"]
    record["source_object"] = view["object"]
    record["source_dir"] = str(object_dir)
    record["n_points"] = view.get("n_points")
    return record


def select_group(group, images, min_area, border_margin, reject_truncated=True):
    """Rank one group's views and return (ordered records, fallback flag). A single-view
    group goes through the same call, so a reader cannot tell the two cases apart
    except by `n_views`.

    With `reject_truncated` off, running off the frame edge stops being a veto and is
    only what the score already makes of it. A facade too large for any camera to hold
    whole is the case that wants this: every good view of it is truncated, so the veto
    hands the group whatever distant sliver stayed inside a frame instead.
    """
    records = [
        record
        for record in (
            view_record(view, images, min_area, border_margin) for view in group["views"]
        )
        if record is not None
    ]
    if not reject_truncated:
        for record in records:
            if record["reject"] == "truncated":
                record["reject"] = "small" if record["area_px"] < min_area else None
    return rank(records)


def ranked_entries(records):
    """One group's candidates, best first: the pick framed green, rejects red. The cell
    label carries the camera, which is what tells the candidates apart here.
    """
    entries = []
    for index, record in enumerate(records):
        label = f"{short_camera(record['camera'])} {record['time_step']} {record['score']:.2f}"
        if record["reject"]:
            label += f" {record['reject'][:4]}"
        color = (0, 200, 0) if index == 0 else ((200, 0, 0) if record["reject"] else None)
        entries.append((Path(record["source_dir"]) / record["cutout"], label, color))
    return entries


def scene_entries(out_dir, picks):
    """Every pick of the scene, one cell per object, read from the copies -- so a cell
    shows the file SAM 3D would be given. A fallback pick is framed red.
    """
    entries = []
    for pick in picks:
        cutout = Path(out_dir) / pick["object"] / f"{pick['time_step']}_{pick['object']}.jpg"
        color = (200, 0, 0) if pick["fallback"] else None
        label = f"{pick['object']} {short_camera(pick['camera'])} {pick['time_step']}"
        entries.append((cutout, label, color))
    return entries


def short_camera(channel):
    """`CAM_FRONT_RIGHT` -> `FRONT_RIGHT`; the prefix is on every cell anyway."""
    return str(channel)[4:] if str(channel).startswith("CAM_") else str(channel)


def select_scene(groups, out_dir, seg_root, min_area, border_margin, grid=True,
                 reject_truncated=True):
    """Every group: pick, copy, report. Returns the picks, best-scored first."""
    out_dir = Path(out_dir)
    images = {
        camera: frame_images(seg_root, camera)
        for camera in {view["camera"] for group in groups for view in group["views"]}
    }
    if not any(images.values()):
        print(f"no segmentation frames under {seg_root}: sharpness will not "
              f"discriminate (every view scores 0)")

    picks = []
    for group in groups:
        records, fallback = select_group(group, images, min_area, border_margin,
                                         reject_truncated)
        if not records:
            print(f"skip {group['group']}: none of its {len(group['views'])} masks exist")
            continue

        best = records[0]
        name = group["group"]
        target = out_dir / name
        target.mkdir(parents=True, exist_ok=True)

        # Renamed to the group: `<ttt>_<folder>[_mask].jpg` is the convention
        # every reader of a selection folder resolves the mask by.
        copied = {}
        for key, suffix in (("cutout", ".jpg"), ("mask", "_mask.jpg")):
            copied[key] = f"{best['time_step']}_{name}{suffix}"
            shutil.copy2(Path(best["source_dir"]) / best[key], target / copied[key])

        out_utils.write_json(
            target / "scores.json",
            {
                "object": name,
                "class": group.get("class"),
                "best": best["time_step"],
                "camera": best["camera"],
                "source_object": best["source_object"],
                "fallback": fallback,
                "n_views": len(records),
                "views": records,
            },
        )
        if grid:
            write_grid(ranked_entries(records), out_dir / "inspect" / f"{name}_ranked.jpg")

        picks.append(
            {
                "object": name,
                "group_id": group.get("group_id"),
                "class": group.get("class"),
                "camera": best["camera"],
                "source_object": best["source_object"],
                "time_step": best["time_step"],
                "frame_idx": best["frame_idx"],
                "score": best["score"],
                "fallback": fallback,
                "single_view": len(records) == 1,
                "n_views": len(records),
                "area_px": best["area_px"],
                "solidity": best["solidity"],
                "fill": best["fill"],
                "largest_cc": best["largest_cc"],
                "sharpness": best["sharpness"],
                "cutout": str((target / copied["cutout"]).relative_to(OUT_ROOT)),
                "mask": str((target / copied["mask"]).relative_to(OUT_ROOT)),
            }
        )

    # The scene on one sheet, in the stage directory rather than inside
    # ALL_VIEWS/: it is the review of this stage.
    if grid and picks:
        write_grid(scene_entries(out_dir, picks), out_dir.parent / f"{out_dir.name}.jpg")
    return picks


# --- driver ---
def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("scene", help="Scene name, e.g. scene-0012")
    parser.add_argument("--name", default=scene_paths.DEFAULT_RUN, help="Run directory under output/")
    parser.add_argument("--cross_view_root", type=Path, default=None, help="The association run to reduce")
    parser.add_argument("--seg_root", type=Path, default=None, help="The segmentation run holding the original frames")
    parser.add_argument("--classes", nargs="+", default=None, help="Only these classes, e.g. building car")
    parser.add_argument("--min_area", type=int, default=2000, help="Reject masks smaller than this, in px")
    parser.add_argument("--border_margin", type=int, default=1, help="Px from the edge that still counts as touching it")
    parser.add_argument("--reject_truncated", action=argparse.BooleanOptionalAction, default=True,
                        help="A mask touching the image border is out of the running, not merely penalised")
    parser.add_argument("--no_grid", action="store_true", help="Skip the contact sheets")
    parser.add_argument("--skip_existing", action="store_true", help="Do nothing when the selection.json is already there")
    return parser


def main(args=None):
    args = args if args is not None else build_parser().parse_args()

    # Written last, so it is there only for a selection that finished. Tested
    # before the output directory is created, so an older scene is found where a
    # reader of it would look.
    found = scene_paths.stage_dir(
        args.scene, scene_paths.CROSS_VIEW_SELECTED, args.name) / "selection.json"
    if args.skip_existing and found.is_file():
        print(f"already selected ({found}), skipping")
        return 0

    cross_view_dir = scene_paths.repo_path(args.cross_view_root) if args.cross_view_root \
        else scene_paths.stage_dir(args.scene, scene_paths.CROSS_VIEW, args.name)
    if not (Path(cross_view_dir) / "associations.json").is_file():
        print(f"no association run at {cross_view_dir}")
        return 1
    seg_root = scene_paths.repo_path(args.seg_root) if args.seg_root \
        else scene_paths.stage_dir(args.scene, scene_paths.SEGMENTATION, args.name)

    associations, groups = load_groups(cross_view_dir, args.classes)
    if not groups:
        print(f"{cross_view_dir}: no groups"
              f"{' of ' + ' '.join(args.classes) if args.classes else ''}")
        return 1

    out_root = scene_paths.stage_dir(
        args.scene, scene_paths.CROSS_VIEW_SELECTED, args.name, create=True)
    out_dir = out_root / ALL_VIEWS
    picks = select_scene(groups, out_dir, seg_root, args.min_area, args.border_margin,
                         grid=not args.no_grid, reject_truncated=args.reject_truncated)
    if not picks:
        print("no objects selected")
        return 1

    out_utils.write_json(out_dir / "selection.json",
                         {"camera": ALL_VIEWS, "objects": picks})
    out_utils.write_json(
        out_root / "selection.json",
        {
            "scene": args.scene,
            # Where a reader finds the nuScenes install this was computed on.
            "run": str(seg_root),
            "cross_view": str(cross_view_dir),
            "n_groups": len(picks),
            "n_multi_view": sum(1 for pick in picks if pick["n_views"] > 1),
            "n_fallback": sum(1 for pick in picks if pick["fallback"]),
            "cameras": associations.get("cameras", []),
            "objects": picks,
        },
    )

    print(f"\n{len(picks)} objects "
          f"({sum(1 for p in picks if p['n_views'] > 1)} with several views)")
    for pick in sorted(picks, key=lambda p: p["object"]):
        flags = " (fallback: every view truncated)" if pick["fallback"] else ""
        flags += " (single view: kept)" if pick["single_view"] else ""
        print(
            f"  {pick['object']:<16} {short_camera(pick['camera']):<11} {pick['time_step']}"
            f"  score {pick['score']:.3f}  of {pick['n_views']} views{flags}"
        )
    print(f"\n{out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
