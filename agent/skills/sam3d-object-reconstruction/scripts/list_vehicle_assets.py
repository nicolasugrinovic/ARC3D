"""Inventory of the vehicle and bicycle SAM 3D assets for one scene, and of the
segmented vehicles that have none yet.

Two ID spaces meet here. `03_assets/.../assets/<obj>_<CAM>/` is keyed by the
cross-view object (`car_42`), while `02_segmentation_selected/<CAM>/<obj>/` is keyed
per camera (`car_01`). `02_cross_view_selected/selection.json` maps the first onto the
second (`camera` + `source_object`), and `02_cross_view/associations.json` lists every
per-camera view of each cross-view group -- the same car is segmented once per camera
it appears in, but built once. A segmented object counts as covered when its group has
an asset.

Every vehicle class is one class here: `car`, `truck`, `bus`, `trailer`, `motorcycle`,
... are synonyms. The segmenter often labelled one vehicle twice (`car_17` and
`truck_00` in CAM_BACK_LEFT), and only one of the labels made it into a cross-view group. So an
ungrouped vehicle whose masks overlap another vehicle's masks in the same camera and
keyframe (IoU >= --synonym_iou, over the raw per-frame segmentation) is the same
object, and inherits that object's group -- and its asset, whatever class the asset
folder is named after.

    python list_vehicle_assets.py                      # scene-0103, table
    python list_vehicle_assets.py --json out.json      # also write the rows
    python list_vehicle_assets.py --missing_only       # segmented, no asset yet
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

PROCESSED = Path("{{inputs_root}}")
# Synonyms: all of these are "vehicle", and an asset of one serves for any other.
VEHICLE_CLASSES = ("car", "truck", "bus", "trailer", "construction_vehicle",
                   "construction", "van", "motorcycle", "bicycle")


def object_class(name):
    return name.rsplit("_", 1)[0]


def load_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def cross_view_groups(scene, bucket):
    """{group/asset name: group}, and {(camera, per-camera object): group name}."""
    assoc = load_json(PROCESSED / "02_cross_view" / bucket / scene / "associations.json")
    groups = {g["group"]: g for g in (assoc or {}).get("groups", [])}
    view_to_group = {(v["camera"], v["object"]): name
                     for name, g in groups.items() for v in g.get("views", [])}
    return groups, view_to_group


def is_vehicle(name):
    return object_class(name) in VEHICLE_CLASSES


def load_mask(path):
    return np.asarray(Image.open(path).convert("L")) > 127


def synonym_groups(seg_run, objects, view_to_group, min_iou):
    """{(camera, object): (group, via)} for the ungrouped vehicles that are another
    vehicle under a different label. Overlaps are taken over every keyframe both were
    tracked in, and followed transitively (a trailer that is a truck that is a car).
    """
    seg_run = Path(seg_run)
    parent = {key: key for key in objects}
    via = {}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    by_camera = {}
    for camera, name in objects:
        by_camera.setdefault(camera, []).append(name)
    for camera, names in by_camera.items():
        frames = {n: {p.name[:3]: p for p in (seg_run / camera / n).glob(f"*_{n}_mask.jpg")}
                  for n in names}
        ungrouped = [n for n in names if (camera, n) not in view_to_group]
        for a in ungrouped:
            for b in names:
                if a == b:
                    continue
                best = 0.0
                for step in frames[a].keys() & frames[b].keys():
                    ma, mb = load_mask(frames[a][step]), load_mask(frames[b][step])
                    union = (ma | mb).sum()
                    best = max(best, (ma & mb).sum() / union if union else 0.0)
                if best >= min_iou:
                    parent[find((camera, a))] = find((camera, b))
                    via.setdefault((camera, a), f"{camera}/{b} iou={best:.2f}")

    resolved = {}
    members = {}
    for key in objects:
        members.setdefault(find(key), []).append(key)
    for component in members.values():
        group = next((view_to_group[k] for k in component if k in view_to_group), None)
        if group is None:
            # One object under several labels, none of them built: generate it once.
            for key in component if len(component) > 1 else ():
                others = ", ".join(f"{c}/{n}" for c, n in component if (c, n) != key)
                resolved[key] = (None, f"same object as {others}")
            continue
        for key in component:
            if key not in view_to_group:
                resolved[key] = (group, f"label synonym of {via.get(key, '?')}")
    return resolved


def existing_assets(scene, bucket, groups):
    assets_dir = PROCESSED / "03_assets" / bucket / scene / "assets"
    cross = load_json(PROCESSED / "02_cross_view_selected" / bucket / scene / "selection.json")
    source = {o["object"]: o for o in (cross or {}).get("objects", [])}
    rows = []
    for run_dir in sorted(assets_dir.glob("*_CAM_*")):
        info = load_json(run_dir / "run_info.json") or {}
        asset = info.get("asset") or run_dir.name.split("_CAM_")[0]
        if not is_vehicle(asset):
            continue
        gen = info.get("generation") or {}
        sel = source.get(asset, {})
        rows.append({
            "kind": "asset",
            "asset": asset,
            "class": "vehicle",
            "label": object_class(asset),
            "camera": info.get("camera"),
            "frame_idx": info.get("frame_idx"),
            "source_object": sel.get("source_object"),
            "n_views": sel.get("n_views"),
            "views": [f"{v['camera']}/{v['object']}"
                      for v in groups.get(asset, {}).get("views", [])],
            "lidar_centroid_ref_m": groups.get(asset, {}).get("centroid"),
            "generation_ok": bool(gen.get("ok")),
            "layout_iou": (load_json(run_dir / "layout.json") or {}).get("iou"),
            "run_dir": str(run_dir),
            "glb": str(run_dir / "asset.glb") if (run_dir / "asset.glb").is_file() else None,
            "image": info.get("image"),
            "mask": info.get("mask_source"),
        })
    return rows


def segmented_objects(scene, bucket, built, view_to_group, min_iou):
    root = PROCESSED / "02_segmentation_selected" / bucket / scene
    sel = load_json(root / "selection.json") or {}
    selected = [(camera, o) for camera, objects in sorted((sel.get("cameras") or {}).items())
                for o in objects if is_vehicle(o["object"])]
    synonyms = synonym_groups(sel.get("run") or "", [(c, o["object"]) for c, o in selected],
                              view_to_group, min_iou) if sel.get("run") else {}
    # The frame each keyframe index names, per camera, from the raw segmentation run.
    frame_images = {}
    for camera in {c for c, _ in selected}:
        frames = (load_json(Path(sel.get("run") or "") / camera / "objects.json") or {})
        frame_images[camera] = {f["frame_idx"]: f["image"] for f in frames.get("frames", [])}
    rows = []
    for camera, o in selected:
            key = (camera, o["object"])
            group, via = ((view_to_group[key], "cross_view") if key in view_to_group
                          else synonyms.get(key, (None, None)))
            rows.append({
                "kind": "segmented",
                "object": o["object"],
                "class": "vehicle",
                "label": object_class(o["object"]),
                "camera": camera,
                "frame_idx": o.get("frame_idx"),
                "n_frames": o.get("n_frames"),
                "area_px": o.get("area_px"),
                "score": o.get("score"),
                "group": group,
                "group_via": via,
                "has_asset": group in built,
                "mask": str(PROCESSED.parent / o["mask"]) if o.get("mask") else None,
                "image": frame_images.get(camera, {}).get(o.get("frame_idx")),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default="scene-0103")
    parser.add_argument("--bucket", default="data_01")
    parser.add_argument("--missing_only", action="store_true",
                        help="Only segmented vehicles with no existing asset")
    parser.add_argument("--json", type=str, default=None, help="Write all rows here")
    parser.add_argument("--synonym_iou", type=float, default=0.5,
                        help="Mask IoU above which two differently labelled vehicles "
                             "are taken to be one")
    args = parser.parse_args()

    groups, view_to_group = cross_view_groups(args.scene, args.bucket)
    assets = existing_assets(args.scene, args.bucket, groups)
    built = {a["asset"] for a in assets if a["glb"]}
    segmented = segmented_objects(args.scene, args.bucket, built, view_to_group,
                                  args.synonym_iou)

    if not args.missing_only:
        print(f"# existing SAM 3D assets ({len(assets)})")
        print("asset\tcamera\tframe\tsource_object\tn_views\tok\tlayout_iou\tglb")
        for a in assets:
            print(f"{a['asset']}\t{a['camera']}\t{a['frame_idx']}\t{a['source_object']}\t"
                  f"{a['n_views']}\t{a['generation_ok']}\t{a['layout_iou']}\t{a['glb']}")
        print()
        aliased = [s for s in segmented if s["group_via"] not in (None, "cross_view")]
        print(f"# vehicles labelled differently from their asset ({len(aliased)})")
        print("object\tcamera\tframe\tasset\tvia")
        for s in aliased:
            print(f"{s['object']}\t{s['camera']}\t{s['frame_idx']}\t{s['group']}\t{s['group_via']}")
        print()
    missing = [s for s in segmented if not s["has_asset"]]
    print(f"# segmented vehicles without an asset ({len(missing)} of {len(segmented)})")
    print("object\tcamera\tframe\tn_frames\tarea_px\tnote\tmask\timage")
    for s in missing:
        print(f"{s['object']}\t{s['camera']}\t{s['frame_idx']}\t{s['n_frames']}\t"
              f"{s['area_px']}\t{s['group_via'] or '-'}\t{s['mask']}\t{s['image']}")

    if args.json:
        Path(args.json).write_text(json.dumps({"assets": assets, "segmented": segmented},
                                              indent=2))
        print(f"\n[out] {args.json}")


if __name__ == "__main__":
    main()
