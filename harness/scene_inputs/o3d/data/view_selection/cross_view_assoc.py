"""The same physical object, found again in every camera that saw it.

`select_best_view.py` leaves one mask per (camera, object) but no *identity*: SAM 3
tracks within a camera, so `building_04` in CAM_BACK and in CAM_FRONT_RIGHT are
unrelated, and six cameras that photographed one facade hand it six names. This
assigns the scene-level identity through the one thing all six share, the accumulated
lidar cloud: project the cloud into each camera keyframe a mask was selected from,
collect the ids of the points landing inside each mask, score two masks by how much
those id sets overlap, and group the ones that agree.

The score is the overlap coefficient, |P_A & P_B| / min(|P_A|, |P_B|), over point-id
sets rather than a distance between centroids. Sharing identical physical returns is
far stronger evidence than proximity, and normalizing by the smaller set is what lets
a distant 200-point view match an 8000-point close-up that an IoU would score at 0.02.

Three things make the evidence trustworthy, all on by default. The mask is dilated
(`--dilate`, px), since a sparse cloud and imperfect calibration put edge returns just
outside the silhouette. A coarse z-buffer (`--depth_cell` px cells, `--occl_tol` m plus
`--occl_rel` of the range) culls the occluded points, without which a building 100 m
back projects through the one in front of it -- the worst source of false matches here.
And returns beyond `--max_range` are dropped, being a handful of points spread over a
pixel that match everything.

Reliable for static objects. The accumulated cloud is 40 keyframes in one frame, so a
moving car is a 60 m smear; `--frame_window N` restricts each mask to points
accumulated within N keyframes of its own, which recovers moving objects at the cost of
most of the point budget.

Grouping is single-linkage over the pairs clearing `--min_score` and `--min_shared`,
walked best-first, with two constraints: only masks of the same class merge, and a
group holds at most one mask per camera (`--within_camera` lifts that, for a camera
that over-segmented an object). Masks with fewer than `--min_mask_points` returns stay
singletons, flagged `no_lidar`. A mask no other camera matched is still an object; it
is always in `associations.json` as `"matched": false`, and `--keep_unmatched` gives it
its own one-cell sheet so `inspect/` holds exactly one image per object.

Output, a stage of the scene directory (`cross_view/`):

    associations.json   the groups, their members, and every pair's score
    associations.npz    per mask: camera/object/frame/num_points, group id and name,
                        matched; the [M,M] shared-count and score matrices; and the
                        point ids as point_ids + point_offsets (CSR-style, indices
                        into the accumulated cloud)
    inspect/            <group>.jpg, the group's cutouts on one sheet;
                        matrix_<class>.png; bev_groups.png; and with --overlays,
                        <CAMERA>_<ttt>.jpg of the culled points over the frame

Group names are `<class>_<NN>` in a scene-level numbering unrelated to any camera's.

    python -m o3d.data.view_selection.cross_view_assoc scene-0012
    python -m o3d.data.view_selection.cross_view_assoc scene-0012 --classes car --frame_window 3
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if p.name == "o3d").parent))

from o3d.utils import paths as scene_paths                                    # noqa: E402
from o3d.data.segmentation import object_grid, outputs as out_utils  # noqa: E402

# outdoor3D's `lidar/instances.py` constants, copied: the harness port reads the dataset it is handed
# (--dataroot, --version) and never the lidar instances.
NUSCENES_ROOT = scene_paths.machine.path("datasets_root") / "nuscenes"
SPLITS = {"mini": ("mini", "v1.0-mini"), "trainval": ("trainval", "v1.0-trainval"), "test": ("test", "v1.0-test")}

#: The flat directory acc_lidar.py used to write; still read, never written.
ACC_DATA_DIR = scene_paths.LEGACY_ACC_ROOT

#: The stage directory this writes, under the scene's own output directory.
STAGE = scene_paths.CROSS_VIEW

# Camera order for the sheets and the report; anything else is appended.
CAMERA_ORDER = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]


# --- inputs ---
def object_class(object_name):
    """`building_04` -> `building`; the per-camera instance number is dropped."""
    head, _, tail = str(object_name).rpartition("_")
    return head if head and tail.isdigit() else str(object_name)


def output_relative(path):
    """A path under `output/` as a relative one, and anything else as it stands."""
    path = Path(path)
    if path.is_absolute():
        # Through the repo, so a path naming the link target still resolves.
        path = scene_paths.repo_path(path)
    try:
        return str(path.relative_to(scene_paths.OUTPUT_ROOT))
    except ValueError:
        return str(path)


def camera_key(channel):
    return (CAMERA_ORDER.index(channel) if channel in CAMERA_ORDER else len(CAMERA_ORDER),
            channel)


def load_selection(selected_dir, cameras=None, classes=None):
    """The picks of `select_best_view.py`, as one flat list of mask records. Read from
    the per-camera `selection.json` files, since a camera re-run on its own updates
    only its own.
    """
    selected_dir = Path(selected_dir)
    found = sorted((p.name for p in selected_dir.iterdir()
                    if p.is_dir() and (p / "selection.json").is_file()), key=camera_key)
    if cameras:
        missing = [c for c in cameras if c not in found]
        if missing:
            raise SystemExit(f"{selected_dir}: no selection for {', '.join(missing)}")
        found = [c for c in found if c in cameras]

    wanted = {out_utils.slugify(c) for c in classes} if classes else None
    masks = []
    for camera in found:
        payload = json.loads((selected_dir / camera / "selection.json").read_text())
        for pick in payload["objects"]:
            name = pick["object"]
            klass = object_class(name)
            if wanted is not None and klass not in wanted:
                continue
            stem = f"{pick['time_step']}_{name}"
            mask_path = selected_dir / camera / name / f"{stem}_mask.jpg"
            if not mask_path.is_file():
                print(f"  skip {camera}/{name}: no mask at {mask_path}")
                continue
            masks.append({
                "camera": camera,
                "object": name,
                "class": klass,
                "time_step": pick["time_step"],
                "frame_idx": int(pick["frame_idx"]),
                "area_px": int(pick.get("area_px", 0)),
                "fallback": bool(pick.get("fallback", False)),
                "mask": mask_path,
                "cutout": selected_dir / camera / name / f"{stem}.jpg",
            })
    return masks


def load_points(scene, scene_directory, acc_root=None):
    """The accumulated cloud [N, 5] (xyz, intensity, keyframe index) in the reference
    frame. Read from the scene's own `lidar/` stage unless `acc_root` names a flat
    layout.
    """
    if acc_root:
        path = Path(acc_root) / scene / "accumulated.npz"
    else:
        path = scene_paths.accumulated_npz_in(scene_directory)
    if not path.is_file():
        raise SystemExit(
            f"No accumulated lidar at {path}.\n"
            f"Build it first:  python -m o3d.data.lidar.acc_lidar {scene}"
        )
    return np.load(path)["points"]


def load_instance_mask(scene_dir, num_points):
    """Per-point "belongs to some segmented instance" flag, or None. `--points
    instances` restricts the evidence to it, which is right for the classes the lidar
    segmentation labelled and wrong for everything else.
    """
    keep = None
    for stem, key in (("instances", "instance_ids"), ("buildings", "building_ids")):
        path = Path(scene_dir) / f"{stem}.npz"
        if not path.is_file():
            continue
        data = np.load(path)
        if key not in data:
            continue
        ids = data[key]
        if ids.shape[0] != num_points:
            raise SystemExit(
                f"{path} is for {ids.shape[0]} points but the accumulated cloud has "
                f"{num_points}; re-run the segment stage for this scene"
            )
        keep = (ids >= 0) if keep is None else (keep | (ids >= 0))
    return keep


# --- projection ---
def visible_points(u, v, depth, width, height, cell, tol_abs, tol_rel):
    """Z-buffer visibility: True for the points not hidden behind a nearer one. A
    `cell`-pixel grid keeps the nearest return per cell; the tolerance is what makes
    a coarse buffer usable, a grazing facade genuinely spanning metres within one
    cell.
    """
    if cell <= 0:
        return np.ones(depth.shape[0], dtype=bool)

    cols = int(np.ceil(width / cell))
    rows = int(np.ceil(height / cell))
    flat = (v // cell) * cols + (u // cell)

    near = np.full(rows * cols, np.inf, dtype=np.float64)
    order = np.argsort(-depth, kind="stable")       # far to near; the last write wins
    near[flat[order]] = depth[order]

    front = near[flat]
    return depth <= front + tol_abs + tol_rel * front


def project_view(points_xyz, camera, args, usable=None):
    """Project the cloud into one camera keyframe. Returns (index, u, v) for the points
    in front of the camera, inside the image, in range and not occluded -- `index`
    being their row in the accumulated cloud, which is the identity this all rests
    on. `usable` drops rows without renumbering the survivors.
    """
    ref_to_cam = np.linalg.inv(np.asarray(camera.cam_to_ref, dtype=np.float64))
    cam = points_xyz @ ref_to_cam[:3, :3].T + ref_to_cam[:3, 3]
    depth = cam[:, 2]

    keep = depth > args.min_depth
    if args.max_range > 0:
        keep &= depth <= args.max_range
    if usable is not None:
        keep &= usable
    index = np.nonzero(keep)[0]
    if not index.size:
        return index, np.zeros(0, np.int32), np.zeros(0, np.int32)

    uvw = cam[index] @ np.asarray(camera.K, dtype=np.float64).T
    uv = uvw[:, :2] / uvw[:, 2:3]
    width, height = camera.image_size
    u = np.rint(uv[:, 0]).astype(np.int64)
    v = np.rint(uv[:, 1]).astype(np.int64)

    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    index, u, v = index[inside], u[inside], v[inside]
    if not index.size:
        return index, u.astype(np.int32), v.astype(np.int32)

    vis = visible_points(u, v, depth[index], width, height,
                         args.depth_cell, args.occl_tol, args.occl_rel)
    return index[vis], u[vis].astype(np.int32), v[vis].astype(np.int32)


def dilated_mask(path, dilate):
    """The selected mask, thresholded back to bool and grown by `dilate` px. The masks
    are JPEG, so the threshold is not optional.
    """
    mask = out_utils.load_mask(path)
    if dilate > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1,) * 2)
        mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    return mask


def mask_point_ids(record, index, u, v, camera, point_frames, args):
    """The cloud rows that fall inside one dilated mask."""
    mask = dilated_mask(record["mask"], args.dilate)
    rows, cols = mask.shape
    width, height = camera.image_size

    if not index.size:
        return np.zeros(0, dtype=np.int32), mask

    mu, mv = u, v
    if (cols, rows) != (width, height):
        mu = np.rint(u * cols / width).astype(np.int64)
        mv = np.rint(v * rows / height).astype(np.int64)
        ok = (mu >= 0) & (mu < cols) & (mv >= 0) & (mv < rows)
        index, mu, mv = index[ok], mu[ok], mv[ok]

    if args.frame_window >= 0:
        near = np.abs(point_frames[index] - record["frame_idx"]) <= args.frame_window
        index, mu, mv = index[near], mu[near], mv[near]

    if not index.size:
        return np.zeros(0, dtype=np.int32), mask
    return index[mask[mv, mu]].astype(np.int32), mask


def collect_points(masks, points, camera_frames, args, usable=None):
    """Point ids for every mask, one projection per (camera, keyframe) -- a projection
    per mask would redo the same 1.4 M-point transform for every object that picked
    the same frame.
    """
    xyz = points[:, :3].astype(np.float64)
    frames = points[:, 4].astype(np.int32)

    views = defaultdict(list)
    for position, record in enumerate(masks):
        views[(record["camera"], record["frame_idx"])].append(position)

    ids = [None] * len(masks)
    projections = {}
    for key in sorted(views, key=lambda k: (camera_key(k[0]), k[1])):
        camera = camera_frames[key]
        index, u, v = project_view(xyz, camera, args, usable)
        projections[key] = (index, u, v)
        for position in views[key]:
            ids[position], _ = mask_point_ids(
                masks[position], index, u, v, camera, frames, args)
    return ids, projections


# --- scoring and grouping ---
def score_matrix(ids, num_points, metric):
    """(shared [M,M], score [M,M]) over the mask point-id sets. The membership matrix is
    masks x cloud points, so `M @ M.T` is exactly the table of shared counts.
    """
    from scipy import sparse

    rows = np.concatenate([np.full(len(p), i, dtype=np.int32)
                           for i, p in enumerate(ids)]) if ids else np.zeros(0, np.int32)
    cols = np.concatenate(ids) if ids else np.zeros(0, np.int32)
    membership = sparse.csr_matrix(
        (np.ones(rows.shape[0], dtype=np.float32), (rows, cols)),
        shape=(len(ids), num_points),
    )
    shared = np.asarray((membership @ membership.T).todense()).astype(np.int64)

    sizes = np.array([len(p) for p in ids], dtype=np.int64)
    if metric == "jaccard":
        denominator = sizes[:, None] + sizes[None, :] - shared
    else:
        denominator = np.minimum(sizes[:, None], sizes[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(denominator > 0, shared / np.maximum(denominator, 1), 0.0)
    np.fill_diagonal(score, 0.0)
    np.fill_diagonal(shared, sizes)
    return shared, score.astype(np.float64)


def group_masks(masks, shared, score, args):
    """Single-linkage grouping, best pair first, one mask per camera per group. Refusing
    a colliding merge keeps the strongest evidence; splitting collisions afterwards
    has no principled way to choose which member to evict.
    """
    count = len(masks)
    parent = list(range(count))
    cameras = [{record["camera"]} for record in masks]

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    enough = np.array([len(record["points"]) >= args.min_mask_points for record in masks])
    pairs = []
    for i in range(count):
        for j in range(i + 1, count):
            if masks[i]["class"] != masks[j]["class"] and not args.ignore_class:
                continue
            if masks[i]["camera"] == masks[j]["camera"] and not args.within_camera:
                continue
            if not (enough[i] and enough[j]):
                continue
            if shared[i, j] < args.min_shared or score[i, j] < args.min_score:
                continue
            pairs.append((float(score[i, j]), int(shared[i, j]), i, j))

    pairs.sort(key=lambda p: (-p[0], -p[1], p[2], p[3]))
    merged = []
    for value, common, i, j in pairs:
        a, b = find(i), find(j)
        if a == b:
            continue
        if not args.within_camera and cameras[a] & cameras[b]:
            continue
        parent[b] = a
        cameras[a] |= cameras[b]
        merged.append({"a": i, "b": j, "score": round(value, 4), "shared": common})

    members = defaultdict(list)
    for position in range(count):
        members[find(position)].append(position)

    # Scene-level numbering: biggest groups first within a class, then in camera
    # order, so a re-run names the same objects the same way.
    def order(group):
        first = min(group, key=lambda p: (camera_key(masks[p]["camera"]), masks[p]["object"]))
        return (masks[first]["class"], -len(group),
                camera_key(masks[first]["camera"]), masks[first]["object"])

    groups = sorted(members.values(), key=order)
    counters = defaultdict(int)
    for group_id, group in enumerate(groups):
        klass = masks[group[0]]["class"]
        name = f"{klass}_{counters[klass]:02d}"
        counters[klass] += 1
        for position in sorted(group, key=lambda p: camera_key(masks[p]["camera"])):
            masks[position]["group_id"] = group_id
            masks[position]["group"] = name
    return groups, merged


# --- inspection ---
def group_sheet(masks, group, path, cell=256):
    """One group's members side by side -- the check that they are one object."""
    entries = []
    for position in group:
        record = masks[position]
        if not Path(record["cutout"]).is_file():
            continue
        label = (f"{record['camera'].replace('CAM_', '')} {record['time_step']} "
                 f"{record['object']} {len(record['points'])}p")
        entries.append((Path(record["cutout"]), label))
    if not entries:
        return None

    shape = object_grid.cell_shape([entry[0] for entry in entries], cell)
    cols = min(len(entries), max(1, int(round(np.sqrt(len(entries) * shape[1] / shape[0])))))
    rows = int(np.ceil(len(entries) / cols))
    cells = [object_grid._cell(cutout, shape, label, 4) for cutout, label in entries]
    cells += [np.zeros_like(cells[0])] * (rows * cols - len(cells))
    grid = np.vstack([np.hstack(cells[r * cols:(r + 1) * cols]) for r in range(rows)])
    out_utils._save(Image.fromarray(grid), path)
    return path


def matrix_figure(masks, score, positions, path, title):
    """The pairwise score matrix of one class, labelled by camera and object."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{masks[p]['camera'].replace('CAM_', '')} {masks[p]['object']}"
              for p in positions]
    sub = score[np.ix_(positions, positions)]
    size = max(4.0, 0.42 * len(positions) + 2.0)

    figure, axes = plt.subplots(figsize=(size, size))
    image = axes.imshow(sub, cmap="magma", vmin=0.0, vmax=1.0)
    axes.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
    axes.set_yticks(range(len(labels)), labels, fontsize=6)
    for i in range(len(positions)):
        for j in range(len(positions)):
            if sub[i, j] >= 0.05:
                axes.text(j, i, f"{sub[i, j]:.2f}", ha="center", va="center", fontsize=5,
                          color="white" if sub[i, j] < 0.6 else "black")
    axes.set_title(title, fontsize=9)
    figure.colorbar(image, ax=axes, fraction=0.046, shrink=0.8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def bev_figure(points, masks, groups, path, scene, max_background=120000):
    """The grouped points from above: one colour per group, the cloud behind."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(10, 10))
    stride = max(1, points.shape[0] // max_background)
    background = points[::stride, :2]
    axes.scatter(background[:, 0], background[:, 1], s=0.2, c="0.85", linewidths=0)

    for group in groups:
        union = np.unique(np.concatenate([masks[p]["points"] for p in group])) \
            if any(len(masks[p]["points"]) for p in group) else np.zeros(0, np.int32)
        if not union.size:
            continue
        xy = points[union, :2]
        color = np.array(out_utils.object_color(masks[group[0]]["group"])) / 255.0
        axes.scatter(xy[:, 0], xy[:, 1], s=1.5, color=color, linewidths=0)
        axes.text(xy[:, 0].mean(), xy[:, 1].mean(),
                  f"{masks[group[0]]['group']} ({len(group)})",
                  fontsize=7, color="black",
                  bbox=dict(facecolor=color, alpha=0.7, pad=1.0, edgecolor="none"))

    axes.set_aspect("equal")
    axes.set_xlabel("x [m]")
    axes.set_ylabel("y [m]")
    axes.set_title(f"{scene}: cross-view groups ({len(groups)})", fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def overlay_view(camera, projection, masks, positions, path, radius=2):
    """The points that survived the cull, over the frame, coloured by their mask. The
    one image that tells a bad association from a bad projection.
    """
    index, u, v = projection
    canvas = np.asarray(Image.open(camera.image_path).convert("RGB")).copy()
    height, width = canvas.shape[:2]
    scale_u, scale_v = width / camera.image_size[0], height / camera.image_size[1]

    unassigned = np.ones(index.shape[0], dtype=bool)
    lookup = {int(point): position for position in positions
              for point in masks[position]["points"]}
    for offset, point in enumerate(index):
        position = lookup.get(int(point))
        if position is None:
            continue
        unassigned[offset] = False
        color = out_utils.object_color(masks[position].get("group", masks[position]["object"]))
        cv2.circle(canvas, (int(u[offset] * scale_u), int(v[offset] * scale_v)),
                   radius, color, -1)

    stride = max(1, int(unassigned.sum() // 20000))
    for offset in np.nonzero(unassigned)[0][::stride]:
        canvas[min(height - 1, int(v[offset] * scale_v)),
               min(width - 1, int(u[offset] * scale_u))] = (70, 70, 70)

    for position in positions:
        record = masks[position]
        contours, _ = cv2.findContours(out_utils.load_mask(record["mask"]).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = out_utils.object_color(record.get("group", record["object"]))
        cv2.drawContours(canvas, contours, -1, color, 2)
        x0, y0, _, _ = out_utils.mask_box(out_utils.load_mask(record["mask"]))
        out_utils._label(canvas, f"{record.get('group', '?')} <- {record['object']} "
                                 f"{len(record['points'])}p", (x0, y0), color)

    out_utils._save(Image.fromarray(canvas), path)
    return path


# --- driver ---
def build_cameras(scene, masks, args):
    """A CameraFrame per (camera, keyframe) a mask was selected from."""
    from o3d.data import nuscenes_io

    dataroot = args.dataroot or str(NUSCENES_ROOT / SPLITS[args.split][0])
    version = args.version or SPLITS[args.split][1]
    nusc = nuscenes_io.open_nuscenes(dataroot, version)
    _, samples, global_to_ref = nuscenes_io.load_sequence(nusc, scene)

    frames = {}
    for record in masks:
        key = (record["camera"], record["frame_idx"])
        if key in frames:
            continue
        if not 0 <= record["frame_idx"] < len(samples):
            raise SystemExit(
                f"{record['camera']}/{record['object']} was selected at keyframe "
                f"{record['frame_idx']}, outside {scene}'s {len(samples)} keyframes"
            )
        frames[key] = nuscenes_io.build_camera_frame(
            nusc, samples[record["frame_idx"]], record["frame_idx"], record["camera"],
            global_to_ref)
    return frames


def write_outputs(scene, out_dir, masks, groups, merged, shared, score, points, args):
    out_dir = Path(out_dir)
    inspect = out_dir / "inspect"
    inspect.mkdir(parents=True, exist_ok=True)

    sizes = np.array([len(record["points"]) for record in masks], dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    # How many masks each group got; 1 is an object a single camera saw.
    group_size = {masks[group[0]]["group_id"]: len(group) for group in groups}
    np.savez_compressed(
        out_dir / "associations.npz",
        mask_camera=np.array([r["camera"] for r in masks]),
        mask_object=np.array([r["object"] for r in masks]),
        mask_class=np.array([r["class"] for r in masks]),
        mask_frame=np.array([r["frame_idx"] for r in masks], dtype=np.int32),
        mask_num_points=sizes,
        group_id=np.array([r["group_id"] for r in masks], dtype=np.int32),
        group_name=np.array([r["group"] for r in masks]),
        mask_matched=np.array([group_size[r["group_id"]] > 1 for r in masks], dtype=bool),
        shared=shared.astype(np.int32),
        score=score.astype(np.float32),
        point_ids=(np.concatenate([r["points"] for r in masks]).astype(np.int32)
                   if masks else np.zeros(0, np.int32)),
        point_offsets=offsets,
    )

    # The sheets come before the json: a group record names the image the group
    # ended up with, so that image has to have been written (or found missing)
    # already. `--keep_unmatched` is what puts the singletons in inspect/ -- one
    # image per object, whether or not a second camera confirmed it.
    sheets = {}
    if not args.no_inspect:
        for group in groups:
            if len(group) < 2 and args.sheets == "multi" and not args.keep_unmatched:
                continue
            written = group_sheet(
                masks, sorted(group, key=lambda p: camera_key(masks[p]["camera"])),
                inspect / f"{masks[group[0]]['group']}.jpg", cell=args.cell)
            if written is not None:
                sheets[masks[group[0]]["group_id"]] = written

    group_records = []
    for group in groups:
        ordered = sorted(group, key=lambda p: camera_key(masks[p]["camera"]))
        union = (np.unique(np.concatenate([masks[p]["points"] for p in ordered]))
                 if sizes[ordered].sum() else np.zeros(0, np.int32))
        centroid = points[union, :3].mean(axis=0).tolist() if union.size else None
        pairs = [{"a": masks[i]["camera"] + "/" + masks[i]["object"],
                  "b": masks[j]["camera"] + "/" + masks[j]["object"],
                  "score": round(float(score[i, j]), 4), "shared": int(shared[i, j])}
                 for k, i in enumerate(ordered) for j in ordered[k + 1:]]
        group_records.append({
            "group": masks[ordered[0]]["group"],
            "group_id": int(masks[ordered[0]]["group_id"]),
            "class": masks[ordered[0]]["class"],
            "n_views": len(ordered),
            "n_points": int(union.size),
            "centroid": [round(c, 3) for c in centroid] if centroid else None,
            "no_lidar": bool(union.size < args.min_mask_points),
            "matched": len(ordered) > 1,
            "sheet": (output_relative(sheets[int(masks[ordered[0]]["group_id"])])
                      if int(masks[ordered[0]]["group_id"]) in sheets else None),
            "views": [{"camera": masks[p]["camera"], "object": masks[p]["object"],
                       "time_step": masks[p]["time_step"],
                       "frame_idx": masks[p]["frame_idx"],
                       "n_points": int(sizes[p]),
                       "mask": output_relative(masks[p]["mask"]),
                       "cutout": output_relative(masks[p]["cutout"]),
                       "fallback": masks[p]["fallback"]} for p in ordered],
            "pairs": sorted(pairs, key=lambda entry: -entry["score"]),
        })

    out_utils.write_json(out_dir / "associations.json", {
        "scene": scene,
        "frame": "first keyframe LIDAR_TOP sensor frame",
        "metric": args.metric,
        "params": {"dilate": args.dilate, "min_score": args.min_score,
                   "min_shared": args.min_shared, "min_mask_points": args.min_mask_points,
                   "depth_cell": args.depth_cell, "occl_tol": args.occl_tol,
                   "occl_rel": args.occl_rel, "max_range": args.max_range,
                   "min_depth": args.min_depth, "frame_window": args.frame_window,
                   "points": args.points, "within_camera": args.within_camera,
                   "ignore_class": args.ignore_class, "split": args.split,
                   "keep_unmatched": args.keep_unmatched, "sheets": args.sheets},
        "n_masks": len(masks),
        "n_groups": len(groups),
        "n_matched": sum(1 for g in groups if len(g) > 1),
        "n_unmatched": sum(1 for g in groups if len(g) < 2),
        "n_merges": len(merged),
        "cameras": sorted({r["camera"] for r in masks}, key=camera_key),
        "groups": group_records,
        "merges": [{"a": masks[m["a"]]["camera"] + "/" + masks[m["a"]]["object"],
                    "b": masks[m["b"]]["camera"] + "/" + masks[m["b"]]["object"],
                    "score": m["score"], "shared": m["shared"]} for m in merged],
    })

    if args.no_inspect:
        return group_records

    for klass in sorted({record["class"] for record in masks}):
        positions = [p for p, record in enumerate(masks) if record["class"] == klass]
        if len(positions) > 1:
            matrix_figure(masks, score, positions, inspect / f"matrix_{klass}.png",
                          f"{scene}: {klass} {args.metric} score")
    bev_figure(points, masks, groups, inspect / "bev_groups.png", scene)
    return group_records


def process_scene(scene, args):
    scene_dir = scene_paths.scene_dir(scene, args.name) if not args.out_root \
        else scene_paths.repo_path(args.out_root) / scene

    # `associations.json` is this stage's result; with --skip_existing a scene
    # that has one is left alone, before any lidar is read.
    done = scene_paths.stage_dir_in(scene_dir, STAGE) / "associations.json"
    if getattr(args, "skip_existing", False) and done.is_file():
        print(f"{scene}: already associated ({done}), skipping")
        return

    selected_dir = scene_paths.repo_path(args.selected_root) if args.selected_root \
        else scene_paths.stage_dir_in(scene_dir, scene_paths.SEGMENTATION_SELECTED)
    if not Path(selected_dir).is_dir():
        raise SystemExit(
            f"No selected views at {selected_dir}.\n"
            f"Run first:  python -m o3d.data.view_selection.select_best_view {scene}"
        )

    masks = load_selection(selected_dir, args.cameras, args.classes)
    if not masks:
        raise SystemExit(f"{selected_dir}: no masks matched the requested cameras/classes")

    points = load_points(scene, scene_dir, args.acc_root)
    usable = None
    if args.points == "instances":
        instances_dir = scene_paths.stage_dir_in(
            scene_dir, scene_paths.INSTANCE_SEGMENTATION)
        usable = load_instance_mask(instances_dir, points.shape[0])
        if usable is None:
            raise SystemExit(
                f"--points instances needs instances.npz or buildings.npz under "
                f"{instances_dir}; run the lidar segment stage"
            )

    print(f"{scene}: {len(masks)} selected masks over "
          f"{len({r['camera'] for r in masks})} cameras, {points.shape[0]} lidar points"
          + (f" ({int(usable.sum())} on a segmented instance)" if usable is not None else ""))

    cameras = build_cameras(scene, masks, args)
    ids, projections = collect_points(masks, points, cameras, args, usable)
    for record, point_ids in zip(masks, ids):
        record["points"] = point_ids

    shared, score = score_matrix([r["points"] for r in masks], points.shape[0], args.metric)
    groups, merged = group_masks(masks, shared, score, args)

    out_dir = scene_paths.stage_dir_in(scene_dir, STAGE, create=True)
    group_records = write_outputs(scene, out_dir, masks, groups, merged,
                                  shared, score, points, args)

    if args.overlays and not args.no_inspect:
        by_view = defaultdict(list)
        for position, record in enumerate(masks):
            by_view[(record["camera"], record["frame_idx"])].append(position)
        for key, positions in sorted(by_view.items(), key=lambda kv: (camera_key(kv[0][0]), kv[0][1])):
            overlay_view(cameras[key], projections[key], masks, positions,
                         out_dir / "inspect" / f"{key[0]}_{key[1]:03d}.jpg")

    starved = sum(1 for record in masks if len(record["points"]) < args.min_mask_points)
    multi = [g for g in group_records if g["matched"]]
    single = [g for g in group_records if not g["matched"]]
    kept = "kept as objects" if (args.keep_unmatched or args.sheets == "all") else "no sheet"
    print(f"  {len(groups)} objects from {len(masks)} masks "
          f"({len(multi)} seen by more than one camera, {len(single)} unmatched "
          f"[{kept}], {starved} masks with too few points)")
    for record in group_records:
        views = " ".join(f"{v['camera'].replace('CAM_', '')}/{v['object']}"
                         for v in record["views"])
        flag = "  (no lidar)" if record["no_lidar"] else ""
        flag += "  (unmatched)" if not record["matched"] else ""
        print(f"  {record['group']:<14} {record['n_views']}x  "
              f"{record['n_points']:>6} pts  {views}{flag}")
    print(f"  -> {out_dir}")
    return group_records


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("scenes", nargs="+", help="Scene names, e.g. scene-0012")
    parser.add_argument("--name", default=scene_paths.DEFAULT_RUN, help="Run directory under output/")
    parser.add_argument("--out_root", default=None, help="Scene root, overriding --name")
    parser.add_argument("--selected_root", type=Path, default=None, help="The selection to associate")
    parser.add_argument("--acc_root", default=None, help="Flat root to read the cloud from")
    parser.add_argument("--split", default="trainval", choices=sorted(SPLITS), help="nuScenes split")
    parser.add_argument("--dataroot", default=None, help="Override the split's dataroot")
    parser.add_argument("--version", default=None, help="Override the devkit version tag")
    parser.add_argument("--cameras", nargs="+", default=None, help="Camera channels to associate")
    parser.add_argument("--classes", nargs="+", default=None, help="Only these classes, e.g. building car")

    parser.add_argument("--dilate", type=int, default=5, help="Grow each mask by this many px")
    parser.add_argument("--points", default="all", choices=("all", "instances"), help="Every return, or only the labelled ones")
    parser.add_argument("--frame_window", type=int, default=-1, help="Keyframes either side a mask may draw points from")
    parser.add_argument("--max_range", type=float, default=120.0, help="Drop returns further than this, in metres")
    parser.add_argument("--min_depth", type=float, default=1.0, help="Near plane, in metres")
    parser.add_argument("--depth_cell", type=int, default=8, help="Z-buffer cell size in px; 0 disables the occlusion test")
    parser.add_argument("--occl_tol", type=float, default=2.0, help="Depth tolerance behind the nearest return, in metres")
    parser.add_argument("--occl_rel", type=float, default=0.02, help="The same tolerance, as a fraction of the range")

    parser.add_argument("--metric", default="overlap", choices=("overlap", "jaccard"), help="Overlap coefficient, or the stricter IoU")
    parser.add_argument("--min_score", type=float, default=0.2, help="Floor on the score")
    parser.add_argument("--min_shared", type=int, default=3, help="Floor on the shared point count")
    parser.add_argument("--min_mask_points", type=int, default=5, help="Below this a mask is left unassociated")
    parser.add_argument("--within_camera", action="store_true", help="Also match two masks of one camera")
    parser.add_argument("--ignore_class", action="store_true", help="Also match across classes")

    parser.add_argument("--keep_unmatched", action="store_true", help="Sheet the singletons too, one image per object")
    parser.add_argument("--sheets", default="multi", choices=("multi", "all"), help="Sheet the matched groups, or every group")
    parser.add_argument("--cell", type=int, default=256, help="Contact sheet cell size, px")
    parser.add_argument("--overlays", action="store_true", help="Also write the projected points over every frame")
    parser.add_argument("--no_inspect", action="store_true", help="Skip every inspection image")
    parser.add_argument("--skip_existing", action="store_true", help="Leave a scene with an associations.json alone")
    return parser


def main(args=None):
    args = args if args is not None else build_parser().parse_args()
    for scene in args.scenes:
        print(f"\n=== {scene} ===")
        process_scene(scene, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
