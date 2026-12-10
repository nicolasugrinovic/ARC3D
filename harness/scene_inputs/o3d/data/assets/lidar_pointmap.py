"""One object's lidar returns, as the pointmap SAM 3D is conditioned on.

SAM 3D Objects does not reconstruct from the image alone: it runs MoGe over the frame,
and the resulting pointmap is what its sparse-structure branch is conditioned on and
what its layout head reports pose and scale against. A monocular pointmap is a guess,
and on a driving scene it is the weakest input in the stack, since the thing MoGe has
to invent is the one thing nuScenes measured.

This builds that pointmap out of the accumulated lidar cloud instead. The object is
already segmented in the image (the selected mask) and in the cloud
(`instance_segmentation/`), so the two only have to be brought into one frame:

  1. project the accumulated cloud into the keyframe the mask was chosen from, with the
     same occlusion cull `cross_view_assoc.py` uses,
  2. keep the returns inside the mask -- or, with `--lidar_source instance`, every
     return of the lidar instance those returns voted for, which recovers the parts of
     the object an occluder cut out of the mask,
  3. splat them into an (H, W, 3) map at the frame's resolution, painter-style so a
     nearer return always wins a shared pixel.

Pixels no return landed in stay NaN, which is what the model's pointmap embedder
expects: it substitutes a learned `invalid_xyz_token`, so a sparse map is a legitimate
input rather than a corrupted dense one. The splat radius (`--lidar_radius`) is for the
step after: the map is cropped to 1.2x the mask box and resized to 518 px with
*nearest* interpolation, and a one-pixel return would simply not be sampled.

`pipeline.run(pointmap=...)` skips its own rotation for a pointmap it is handed, so what
it wants is already PyTorch3D camera space: +x left, +y up, +z forward, i.e. `(-x, -y,
z)` of the OpenCV frame the nuScenes intrinsics project in. `pointmap_lidar.npz` carries
the name of that convention, and the worker refuses one it does not know rather than
silently reconstructing a mirrored object.

The map stays metric (nuScenes metres): the pipeline normalizes it by the object's own
median depth and extent, so a metric input is what makes the layout metric too.

The intrinsics ride along rather than being inferred. `compute_pointmap` infers them
from the pointmap it is handed, and that assumes MoGe's dense full-frame map; given one
facade it returns a focal that is simply wrong, which left the pose at IoU 0.09 against
the mask on the object measured, where MoGe's own pointmap reached 0.93. There is
nothing to infer here -- the frame is a calibrated nuScenes camera.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from o3d.utils import paths as scene_paths
from o3d.data.view_selection import cross_view_assoc as assoc

#: `--lidar_in` given as a bare flag: read the scene's own instance_segmentation/.
AUTO = "auto"

#: The file written next to the SAM 3D inputs, and handed to the worker.
POINTMAP_FILENAME = "pointmap_lidar.npz"

#: The frame the saved pointmap is in; see the module docstring.
CONVENTION = "pytorch3d_camera"


# --- flags ---
def add_lidar_args(parser):
    group = parser.add_argument_group("lidar pointmap")
    group.add_argument("--lidar_in", nargs="?", const=AUTO, default=None, metavar="DIR", help="Condition on the object's lidar returns instead of MoGe's pointmap")
    group.add_argument("--lidar_acc_root", type=str, default=None, help="Flat root to read the projected cloud from")
    group.add_argument("--lidar_source", type=str, default="instance", choices=("mask", "instance"), help="The elected lidar instance's returns, or the in-mask ones")
    group.add_argument("--lidar_points", type=str, default="all", choices=("all", "instances"), help="Every return, or only the labelled ones")
    group.add_argument("--lidar_dilate", type=int, default=5, help="Grow the mask by this many px before collecting returns")
    group.add_argument("--lidar_radius", type=int, default=3, help="Splat each return over a disk of this radius, in px")
    group.add_argument("--lidar_instance_growth", type=float, default=3.0, help="How much bigger than its mask an elected instance may be")
    group.add_argument("--lidar_min_points", type=int, default=20, help="Below this many returns, the object is skipped")
    group.add_argument("--lidar_frame_window", type=int, default=-1, help="Keyframes either side to draw returns from; -1 is the whole cloud")
    group.add_argument("--lidar_max_range", type=float, default=120.0, help="Drop returns further than this, in metres")
    group.add_argument("--lidar_min_depth", type=float, default=1.0, help="Near plane, in metres")
    group.add_argument("--lidar_depth_cell", type=int, default=8, help="Z-buffer cell size in px; 0 disables the occlusion test")
    group.add_argument("--lidar_occl_tol", type=float, default=2.0, help="Depth tolerance behind the nearest return, in metres")
    group.add_argument("--lidar_occl_rel", type=float, default=0.02, help="The same tolerance, as a fraction of the range")
    return group


def enabled(args):
    """Whether `--lidar_in` was given at all; nothing here runs otherwise."""
    return getattr(args, "lidar_in", None) is not None


def _projection_args(args):
    """The `--lidar_*` flags under the names `cross_view_assoc.project_view` reads."""
    return SimpleNamespace(
        min_depth=args.lidar_min_depth,
        max_range=args.lidar_max_range,
        depth_cell=args.lidar_depth_cell,
        occl_tol=args.lidar_occl_tol,
        occl_rel=args.lidar_occl_rel,
    )


# --- inputs ---
def lidar_dir(scene, name, lidar_in):
    """The directory holding the per-point labelling, from `--lidar_in`. Bare (`AUTO`)
    it is the `instance_segmentation/` stage of the same scene directory; a value is
    taken as it stands.
    """
    if lidar_in in (None, AUTO):
        return scene_paths.stage_dir(scene, scene_paths.INSTANCE_SEGMENTATION, name)
    return scene_paths.repo_path(lidar_in)


def load_cloud(scene, name=scene_paths.DEFAULT_RUN, acc_root=None):
    """The accumulated cloud [N, 5] -- xyz, intensity, keyframe index -- in the
    reference frame `CameraFrame.cam_to_ref` is relative to.
    """
    return assoc.load_points(scene, scene_paths.scene_dir(scene, name), acc_root)


def load_instance_ids(directory, num_points):
    """(per-point instance id [N], the file it came from) or (None, None).
    `instances.npz` is preferred: its ids cover the clustered instances *and* the
    annotated objects in one id space.
    """
    directory = Path(directory)
    for stem, key in (("instances", "instance_ids"), ("buildings", "building_ids")):
        path = directory / f"{stem}.npz"
        if not path.is_file():
            continue
        data = np.load(path)
        if key not in data.files:
            continue
        ids = data[key]
        if ids.shape[0] != num_points:
            raise SystemExit(
                f"{path} is for {ids.shape[0]} points but the accumulated cloud has "
                f"{num_points}; re-run the lidar segmentation for this scene"
            )
        return ids.astype(np.int64), path
    return None, None


def open_scene(scene, args):
    """(points, instance_ids, sources) -- everything read once per scene, kept apart
    from the per-object projection.
    """
    points = load_cloud(scene, args.name, args.lidar_acc_root)
    directory = lidar_dir(scene, args.name, args.lidar_in)
    instance_ids, ids_path = load_instance_ids(directory, points.shape[0])

    needs_ids = args.lidar_source == "instance" or args.lidar_points == "instances"
    if instance_ids is None and needs_ids:
        raise SystemExit(
            f"no instances.npz/buildings.npz in {directory}, which "
            f"--lidar_source {args.lidar_source} / --lidar_points {args.lidar_points} "
            f"needs. Run the lidar segmentation first:\n"
            f"    python -m o3d.data.lidar.instances segment {scene}"
        )
    sources = {
        "instances_dir": str(directory),
        "instance_ids": str(ids_path) if ids_path else None,
        "accumulated": str(scene_paths.repo_path(
            Path(args.lidar_acc_root) / scene / "accumulated.npz"
            if args.lidar_acc_root
            else scene_paths.accumulated_npz(scene, args.name))),
        "num_points": int(points.shape[0]),
    }
    return points, instance_ids, sources


# --- projection ---
def project(points, camera, args, instance_ids=None, image_size=None):
    """The cloud in the pixels of one keyframe, occluded returns already dropped.
    Returns (index, u, v) at `image_size`, `index` being the row in the accumulated
    cloud.
    """
    usable = None
    if args.lidar_points == "instances" and instance_ids is not None:
        usable = instance_ids >= 0

    index, u, v = assoc.project_view(
        points[:, :3].astype(np.float64), camera, _projection_args(args), usable)

    width, height = camera.image_size
    if image_size and tuple(image_size) != (width, height):
        target_w, target_h = image_size
        u = np.rint(u.astype(np.float64) * target_w / width).astype(np.int64)
        v = np.rint(v.astype(np.float64) * target_h / height).astype(np.int64)
        inside = (u >= 0) & (u < target_w) & (v >= 0) & (v < target_h)
        index, u, v = index[inside], u[inside], v[inside]
    return index, u.astype(np.int64), v.astype(np.int64)


def dilate_mask(mask, dilate):
    """The mask grown by `dilate` px, to absorb calibration and projection error."""
    if dilate <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def object_points(projection, mask, args, instance_ids=None, frame_idx=None,
                  point_frames=None):
    """Which projected returns are this object's, and what narrowed them down.

    Two selections, `--lidar_source`. `mask` takes the returns inside the dilated mask,
    trusting nothing but the image segmentation, which is right for the classes the
    lidar segmentation never labelled. `instance` lets those returns vote for a lidar
    instance and takes *its* returns, including the ones an occluder kept out of the
    mask; it falls back to `mask` when nothing inside the mask carries a label, and
    when the instance elected is far bigger than the mask that elected it
    (`--lidar_instance_growth`) -- a distant pole's returns elect the fence they sit
    on.
    """
    index, u, v = projection
    info = {"projected": int(index.size), "source": args.lidar_source,
            "instance_id": None, "fallback": None}
    if not index.size:
        return (index, u, v), info

    if args.lidar_frame_window >= 0 and point_frames is not None and frame_idx is not None:
        near = np.abs(point_frames[index] - int(frame_idx)) <= args.lidar_frame_window
        index, u, v = index[near], u[near], v[near]
        info["in_frame_window"] = int(index.size)
        if not index.size:
            return (index, u, v), info

    grown = dilate_mask(mask, args.lidar_dilate)
    rows, cols = grown.shape
    inside = grown[np.clip(v, 0, rows - 1), np.clip(u, 0, cols - 1)]
    in_mask = np.nonzero(inside)[0]
    info["in_mask"] = int(in_mask.size)

    if args.lidar_source == "mask" or instance_ids is None:
        return (index[in_mask], u[in_mask], v[in_mask]), info

    # The majority label, so a few returns leaking onto the wall behind cannot
    # carry the vote.
    labels = instance_ids[index[in_mask]]
    labels = labels[labels >= 0]
    if not labels.size:
        info["fallback"] = "no labelled return inside the mask"
        return (index[in_mask], u[in_mask], v[in_mask]), info

    instance_id = int(np.bincount(labels).argmax())
    info["instance_id"] = instance_id
    info["labelled_votes"] = int(labels.size)
    info["instance_votes"] = int((labels == instance_id).sum())
    info["vote_share"] = round(info["instance_votes"] / labels.size, 3)

    keep = np.nonzero(instance_ids[index] == instance_id)[0]
    info["in_instance"] = int(keep.size)
    info["growth"] = round(keep.size / max(in_mask.size, 1), 2)
    if keep.size > args.lidar_instance_growth * max(in_mask.size, 1):
        info["fallback"] = (f"lidar instance {instance_id} is {info['growth']}x the "
                            f"returns in the mask, over --lidar_instance_growth "
                            f"{args.lidar_instance_growth}")
        return (index[in_mask], u[in_mask], v[in_mask]), info
    return (index[keep], u[keep], v[keep]), info


# --- the pointmap ---
def _disk(radius):
    """The pixel offsets of a disk of `radius`, centre first."""
    if radius <= 0:
        return np.zeros((1, 2), dtype=np.int64)
    span = np.arange(-radius, radius + 1)
    du, dv = np.meshgrid(span, span, indexing="xy")
    inside = (du ** 2 + dv ** 2) <= radius ** 2
    return np.stack([du[inside], dv[inside]], axis=1).astype(np.int64)


def normalized_intrinsics(camera, image_size):
    """The camera's K in MoGe's normalized form, which is what the code downstream of
    `compute_pointmap` was written against: `fx` over the width, `fy` over the
    height, and the principal point forced to the centre.
    """
    K = np.asarray(camera.K, dtype=np.float64)
    width, height = image_size
    return np.array([[K[0, 0] / width, 0.0, 0.5],
                     [0.0, K[1, 1] / height, 0.5],
                     [0.0, 0.0, 1.0]], dtype=np.float32)


def build(points, selection, camera, image_size, radius=3):
    """(pointmap [H, W, 3] float32, camera-frame xyz [M, 3]) for one object. NaN where
    no return landed, metric metres where one did, in PyTorch3D camera space.
    Splatted painter-style over the whole disk stack at once, sorted far to near.
    """
    index, u, v = selection
    width, height = image_size
    pointmap = np.full((height, width, 3), np.nan, dtype=np.float32)
    if not index.size:
        return pointmap, np.zeros((0, 3), dtype=np.float32)

    ref_to_cam = np.linalg.inv(np.asarray(camera.cam_to_ref, dtype=np.float64))
    cam = points[index, :3].astype(np.float64) @ ref_to_cam[:3, :3].T + ref_to_cam[:3, 3]
    # OpenCV camera frame (what the nuScenes intrinsics project in) -> PyTorch3D's.
    xyz = (cam * np.array([-1.0, -1.0, 1.0])).astype(np.float32)

    offsets = _disk(radius)
    count = index.size
    uu = (u[None, :] + offsets[:, 0:1]).ravel()
    vv = (v[None, :] + offsets[:, 1:2]).ravel()
    which = np.tile(np.arange(count, dtype=np.int64), offsets.shape[0])

    ok = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
    uu, vv, which = uu[ok], vv[ok], which[ok]
    order = np.argsort(-cam[which, 2], kind="stable")
    pointmap[vv[order], uu[order]] = xyz[which[order]]
    return pointmap, cam.astype(np.float32)


def save(path, pointmap, meta, intrinsics=None):
    """Write the pointmap the worker reads, with the convention it is in."""
    arrays = {"pointmap": pointmap, "convention": CONVENTION, "meta": json.dumps(meta)}
    if intrinsics is not None:
        arrays["intrinsics"] = np.asarray(intrinsics, dtype=np.float32)
    np.savez_compressed(Path(path), **arrays)
    return Path(path)


def stats(pointmap, cam_xyz, info):
    """What the report records about this object's lidar conditioning."""
    valid = np.isfinite(pointmap[..., 2])
    depths = cam_xyz[:, 2] if cam_xyz.size else np.zeros(0, dtype=np.float32)
    return {
        **info,
        "num_points": int(cam_xyz.shape[0]),
        "coverage_px": int(valid.sum()),
        "coverage_frac": round(float(valid.mean()), 5),
        "depth_m": {
            "min": round(float(depths.min()), 2) if depths.size else None,
            "median": round(float(np.median(depths)), 2) if depths.size else None,
            "max": round(float(depths.max()), 2) if depths.size else None,
        },
        "convention": CONVENTION,
    }


# --- inspection ---
def _depth_colors(depth):
    """Blue (near) -> green -> red (far), on the 5th..95th percentile range. Two ramps
    and a clip, rather than pulling matplotlib in for the inspection images.
    """
    if not depth.size:
        return np.zeros((0, 3), dtype=np.uint8)
    lo, hi = np.percentile(depth, [5, 95])
    if hi <= lo:
        lo, hi = float(depth.min()), float(depth.min()) + 1.0
    t = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)[:, None]
    near = np.array([[60, 120, 255]], dtype=np.float64)
    mid = np.array([[60, 220, 120]], dtype=np.float64)
    far = np.array([[255, 70, 60]], dtype=np.float64)
    first = near + (mid - near) * np.clip(t * 2.0, 0, 1)
    second = mid + (far - mid) * np.clip(t * 2.0 - 1.0, 0, 1)
    return np.where(t < 0.5, first, second).astype(np.uint8)


def write_inspect(inspect_dir, image, pointmap, mask, crop_box=None):
    """The returns over the frame, and again inside SAM 3D's conditioning crop. The
    second is the one that matters: a pointmap that looks well covered over a 1600 px
    frame can be a handful of pixels in the 518 px the model sees.
    """
    from PIL import Image as PILImage

    inspect_dir = Path(inspect_dir)
    inspect_dir.mkdir(parents=True, exist_ok=True)

    frame = np.asarray(image.convert("RGB")).astype(np.float64)
    canvas = frame * 0.45
    # The mask outline, so a return outside the silhouette is visible as such.
    edge = mask.astype(np.uint8)
    edge = cv2.morphologyEx(edge, cv2.MORPH_GRADIENT,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    canvas[edge] = np.array([255.0, 255.0, 255.0])

    valid = np.isfinite(pointmap[..., 2])
    if valid.any():
        # Back to depth: +z is forward in both conventions, so it is the z channel.
        canvas[valid] = _depth_colors(pointmap[..., 2][valid])
    overlay = PILImage.fromarray(canvas.astype(np.uint8))
    overlay.save(inspect_dir / "lidar_pointmap.png")

    written = ["lidar_pointmap.png"]
    if crop_box is not None:
        x0, y0, x1, y1 = (int(v) for v in crop_box)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(overlay.width, x1), min(overlay.height, y1)
        if x1 > x0 and y1 > y0:
            overlay.crop((x0, y0, x1, y1)).save(inspect_dir / "lidar_pointmap_crop.png")
            written.append("lidar_pointmap_crop.png")
    return written
