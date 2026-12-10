"""Accumulate LIDAR_TOP point clouds across all keyframes of a nuScenes scene.

Each frame's raw points are transformed sensor -> ego -> global using that frame's
calibrated_sensor and ego_pose, then into the ego frame of the scene's first sample, so
the accumulated cloud sits in a compact vehicle-local frame rather than in large global
coordinates.

A sequence is named either by scene (scene-0103) or by log; either way the cloud is
written into the scene's own output directory as a stage of it,
the scene's `lidar/` stage, so a scene has one accumulation whichever of
its two names produced it. Several sequences can be processed in one go, the nuScenes
tables loading once, and a scene list can be read from a text file.

It is the pipeline's first stage: everything after it measures in the reference frame
this cloud is accumulated into.

    python -m o3d.data.lidar.acc_lidar scene-0103 scene-0012
    python -m o3d.data.lidar.acc_lidar --scene_list scenes.txt
"""
import argparse
import json
import os
import sys
from pathlib import Path

import imageio
import numpy as np
from nuscenes.utils.data_classes import LidarPointCloud
from PIL import Image
from pyquaternion import Quaternion

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if p.name == "o3d").parent))

from o3d.utils import paths as scene_paths  # noqa: E402  (needs the sys.path above)

LIDAR_CHANNEL = "LIDAR_TOP"
CAM_CHANNELS = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
    "CAM_BACK_LEFT",
]


def pose_matrix(translation, rotation):
    """4x4 homogeneous transform from a translation (3,) and rotation quaternion (wxyz).
    """
    mat = np.eye(4)
    mat[:3, :3] = Quaternion(rotation).rotation_matrix
    mat[:3, 3] = translation
    return mat


def load_lidar_points(nusc, sd):
    """[N, 4] xyz and intensity of one sweep, in its own sensor frame. A dataset that
    does not store nuScenes' `.pcd.bin` answers for itself (a dataset reader of its own).
    """
    reader = getattr(nusc, "load_lidar", None)
    if reader is not None:
        return reader(sd)
    return LidarPointCloud.from_file(os.path.join(nusc.dataroot, sd["filename"])).points.T


def get_frame_transform(nusc, sample_data_token):
    """sensor -> global 4x4 transform for a LIDAR_TOP sample_data record."""
    sd = nusc.get("sample_data", sample_data_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    ego = nusc.get("ego_pose", sd["ego_pose_token"])

    sensor_to_ego = pose_matrix(cs["translation"], cs["rotation"])
    ego_to_global = pose_matrix(ego["translation"], ego["rotation"])
    return ego_to_global @ sensor_to_ego, sd


def resolve_scene(nusc, sequence):
    """Resolve a scene by its own name (scene-0103) or by its log name."""
    for scene in nusc.scene:
        if scene["name"] == sequence:
            return scene

    matches = [s for s in nusc.scene if nusc.get("log", s["log_token"])["logfile"] == sequence]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(s["name"] for s in matches)
        raise SystemExit(
            f"Log '{sequence}' has {len(matches)} scenes: {names}. Pass a scene name to disambiguate."
        )

    available_scenes = ", ".join(s["name"] for s in nusc.scene)
    available_logs = ", ".join(sorted({nusc.get("log", s["log_token"])["logfile"] for s in nusc.scene}))
    raise SystemExit(
        f"Unknown scene/log '{sequence}'.\nAvailable scenes: {available_scenes}\nAvailable logs: {available_logs}"
    )


def load_scene_samples(nusc, scene):
    samples = []
    sample_token = scene["first_sample_token"]
    while sample_token:
        sample = nusc.get("sample", sample_token)
        samples.append(sample)
        sample_token = sample["next"]
    return samples


def accumulate_scene(nusc, samples):
    lidar_tokens = [s["data"][LIDAR_CHANNEL] for s in samples]
    if not lidar_tokens:
        raise RuntimeError(f"Scene has no {LIDAR_CHANNEL} samples")

    sensor_to_global_ref, ref_sd = get_frame_transform(nusc, lidar_tokens[0])
    global_to_ref = np.linalg.inv(sensor_to_global_ref)

    all_points = []
    timestamps = []
    ref_poses = []
    for frame_idx, token in enumerate(lidar_tokens):
        sensor_to_global, sd = get_frame_transform(nusc, token)
        sensor_to_ref = global_to_ref @ sensor_to_global

        points = load_lidar_points(nusc, sd)  # (N, 4): x, y, z, intensity

        xyz = points[:, :3]
        xyz_ref = (sensor_to_ref[:3, :3] @ xyz.T).T + sensor_to_ref[:3, 3]

        frame_points = np.empty((xyz_ref.shape[0], 5), dtype=np.float32)
        frame_points[:, :3] = xyz_ref
        frame_points[:, 3] = points[:, 3]
        frame_points[:, 4] = frame_idx

        all_points.append(frame_points)
        timestamps.append(sd["timestamp"])
        ref_poses.append(sensor_to_ref)

    accumulated = np.concatenate(all_points, axis=0)
    timestamps = np.array(timestamps, dtype=np.int64)
    ref_poses = np.stack(ref_poses, axis=0).astype(np.float32)
    return accumulated, timestamps, ref_poses, ref_sd


def save_ply(path, points):
    """Write an ASCII PLY colored by frame index (points: [N,5] xyz, intensity,
    frame_idx).
    """
    frame_idx = points[:, 4]
    num_frames = max(1, int(frame_idx.max()) + 1)
    t = frame_idx / max(1, num_frames - 1)
    colors = (np.stack([t, np.zeros_like(t), 1 - t], axis=1) * 255).astype(np.uint8)

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z, _intensity, _fidx), (r, g, b) in zip(points, colors):
            f.write(f"{x} {y} {z} {r} {g} {b}\n")


def save_camera_video(nusc, samples, cam_channel, fps, path):
    frames = []
    for sample in samples:
        cam_data = nusc.get("sample_data", sample["data"][cam_channel])
        img = Image.open(os.path.join(nusc.dataroot, cam_data["filename"])).convert("RGB")
        frames.append(np.array(img))
    imageio.mimsave(path, frames, fps=fps)


def read_scene_list(path):
    """One sequence per line; `#` comments and blank lines ignored."""
    sequences = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                sequences.append(line)
    return sequences


def process_sequence(nusc, sequence, args):
    """Accumulate one sequence and write its output directory. Returns the meta dict, or
    None when `--skip_existing` found the cloud already there -- the scene has to be
    resolved first, the directory being keyed on its name.
    """
    scene = resolve_scene(nusc, sequence)
    samples = load_scene_samples(nusc, scene)
    scene_name = scene["name"]

    if args.skip_existing:
        existing = scene_paths.accumulated_npz(scene_name, args.name, sequence)
        if existing.is_file():
            print(f"Already accumulated ({existing}), skipping")
            return None

    accumulated, timestamps, ref_poses, ref_sd = accumulate_scene(nusc, samples)

    out_dir = scene_paths.accumulated_dir(scene_name, args.name, create=True)

    np.savez_compressed(
        os.path.join(out_dir, "accumulated.npz"),
        points=accumulated,
        timestamps=timestamps,
        ref_poses=ref_poses,
    )
    save_ply(os.path.join(out_dir, "accumulated.ply"), accumulated)

    # video_path = os.path.join(out_dir, "camera.mp4")
    # save_camera_video(nusc, samples, args.cam_channel, args.fps, video_path)

    meta = {
        "sequence": sequence,
        "scene_name": scene_name,
        "run": args.name,
        "log_name": nusc.get("log", scene["log_token"])["logfile"],
        "scene_token": scene["token"],
        "dataroot": args.dataroot,
        "version": args.version,
        "num_frames": int(ref_poses.shape[0]),
        "num_points": int(accumulated.shape[0]),
        "reference_sample_data_token": ref_sd["token"],
        "reference_lidar_filename": ref_sd["filename"],
        # global -> the reference frame, so anything given in the dataset's own world
        # (an SS3DM ground-truth mesh) lands where this cloud is without re-deriving it
        "global_to_ref": np.linalg.inv(
            get_frame_transform(nusc, samples[0]["data"][LIDAR_CHANNEL])[0]).tolist(),
        "cam_channel": args.cam_channel,
        "video_fps": args.fps,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Accumulated {meta['num_points']} points over {meta['num_frames']} frames")
    # print(f"Saved {args.cam_channel} video ({args.fps} fps) to {video_path}")
    print(f"Saved to {out_dir}")
    return meta


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", nargs="*", help="Scene names or log names")
    parser.add_argument("--scene_list", default=None, help="Text file of scene/log names, one per line")
    parser.add_argument("--name", default=scene_paths.DEFAULT_RUN, help="Run directory under output/ the scene belongs to")
    parser.add_argument("--dataroot", default=str(scene_paths.machine.path("datasets_root") / "nuscenes" / "mini"))
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--cam_channel", default="CAM_FRONT", choices=CAM_CHANNELS, help="Camera channel rendered into the video")
    parser.add_argument("--fps", type=float, default=2.0, help="Video frame rate; keyframes are ~2 Hz")
    parser.add_argument("--skip_existing", action="store_true", help="Skip sequences whose accumulated.npz is already there")
    parser.add_argument("--keep_going", action="store_true", help="Keep going when one sequence fails")
    return parser


def main(args=None):
    args = args if args is not None else build_parser().parse_args()

    sequences = list(args.sequences)
    if args.scene_list:
        sequences += read_scene_list(args.scene_list)
    # de-duplicate, keeping the order they were given in
    sequences = list(dict.fromkeys(sequences))
    if not sequences:
        raise SystemExit("No sequences given: pass scene names and/or --scene_list FILE")

    # Imported here, not at the top: `nuscenes_io` imports this module for its
    # transforms, and it is the one place that knows which dataset a version names.
    from o3d.data.nuscenes_io import open_nuscenes

    nusc = open_nuscenes(args.dataroot, args.version, verbose=True)

    failed = []
    for idx, sequence in enumerate(sequences, start=1):
        print(f"\n=== [{idx}/{len(sequences)}] {sequence} ===")
        try:
            process_sequence(nusc, sequence, args)
        except (SystemExit, RuntimeError, OSError, ValueError) as err:
            if not args.keep_going:
                raise
            print(f"FAILED {sequence}: {err}")
            failed.append(sequence)

    if len(sequences) > 1:
        print(f"\nProcessed {len(sequences) - len(failed)}/{len(sequences)} sequences")
    if failed:
        print("Failed: " + ", ".join(failed))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
