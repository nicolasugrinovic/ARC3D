"""Resolve nuScenes scenes, keyframes and calibrated cameras for the POV+MA pipeline.

The sensor -> ego -> global transforms are imported from `acc_lidar.py` rather than
reimplemented, because the MapAnything cloud this pipeline consumes was aligned into
that script's reference frame; re-deriving the same math here would be one more place
for the cameras and the cloud to drift apart.

Harness port (ARC3D): any nuScenes-format folder, a
converted KITTI-360 clip included; the cameras are the data's own (`camera_channels`),
not nuScenes' six. SS3DM's adapter is not ported.

Two reference frames matter downstream and both are provided. `lidar` is the LIDAR_TOP
sensor frame of the scene's first keyframe -- what `acc_lidar.py` accumulates into, and
so the frame `ma_points_ref.npz` is already in. `ego` is the ego-vehicle frame of that
same keyframe. They differ by the LIDAR_TOP mounting transform, so they are never
interchangeable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

LIDAR_CHANNEL = "LIDAR_TOP"
CAM_CHANNELS = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
    "CAM_BACK_LEFT",
]
REFERENCE_FRAMES = ("lidar", "ego")


# Re-exported under this name because half the lidar code reads the transforms
# off `nuscenes_io.acc_lidar`.
from o3d.data.lidar import acc_lidar


@dataclass
class CameraFrame:
    """One calibrated nuScenes camera keyframe, with its poses in every frame we use."""

    channel: str
    frame_idx: int
    sample_token: str
    sample_data_token: str
    image_path: Path
    timestamp: int
    K: np.ndarray                # [3, 3] pixel-space OpenCV intrinsics
    image_size: tuple[int, int]  # (width, height) as recorded in sample_data
    cam_to_ego: np.ndarray       # [4, 4] camera -> ego, at this frame's own timestamp
    cam_to_global: np.ndarray    # [4, 4] camera -> global
    cam_to_ref: np.ndarray       # [4, 4] camera -> the scene reference frame
    _image: Image.Image | None = field(default=None, repr=False)

    @property
    def image(self) -> Image.Image:
        if self._image is None:
            self._image = Image.open(self.image_path).convert("RGB")
        return self._image

    @property
    def position(self) -> np.ndarray:
        """Camera centre in the reference frame."""
        return self.cam_to_ref[:3, 3].copy()

    def ref_to_cam(self) -> np.ndarray:
        return np.linalg.inv(self.cam_to_ref)

    def label(self) -> str:
        return f"{self.channel}@{self.frame_idx:03d}"


def open_nuscenes(dataroot: str, version: str = "v1.0-mini", verbose: bool = False):
    """The dataset every stage reads through."""
    from nuscenes.nuscenes import NuScenes

    return NuScenes(version=version, dataroot=dataroot, verbose=verbose)


def camera_channels(nusc) -> list:
    """The data's cameras: nuScenes' six in `CAM_CHANNELS` order where present, then any
    other camera of the sensor table in its own order (KITTI-360's CAM_FRONT_STEREO)."""
    present = [s["channel"] for s in nusc.sensor if s["modality"] == "camera"]
    return [c for c in CAM_CHANNELS if c in present] + [c for c in present if c not in CAM_CHANNELS]


def resolve_scene(nusc, sequence: str):
    """Resolve a scene by its own name (scene-0103) or by its log name."""
    return acc_lidar.resolve_scene(nusc, sequence)


def scene_samples(nusc, scene) -> list:
    """The scene's keyframe sample records, in capture order."""
    return acc_lidar.load_scene_samples(nusc, scene)


def reference_transform(nusc, samples, frame: str = "lidar") -> np.ndarray:
    """global -> the scene reference frame, built from the first keyframe:
    `frame="lidar"` for its LIDAR_TOP sensor frame, `"ego"` for its ego-vehicle
    frame.
    """
    if frame not in REFERENCE_FRAMES:
        raise ValueError(f"Unknown reference frame {frame!r}; expected one of {REFERENCE_FRAMES}")

    lidar_token = samples[0]["data"][LIDAR_CHANNEL]
    sensor_to_global, sd = acc_lidar.get_frame_transform(nusc, lidar_token)
    if frame == "lidar":
        return np.linalg.inv(sensor_to_global)

    ego = nusc.get("ego_pose", sd["ego_pose_token"])
    ego_to_global = acc_lidar.pose_matrix(ego["translation"], ego["rotation"])
    return np.linalg.inv(ego_to_global)


def build_camera_frame(nusc, sample, frame_idx: int, channel: str, global_to_ref) -> CameraFrame:
    """Resolve one (keyframe, channel) pair into a fully calibrated CameraFrame."""
    if channel not in sample["data"] or not channel.startswith("CAM_"):
        raise ValueError(f"Unknown camera channel {channel!r}; this sample has {sorted(sample['data'])}")

    token = sample["data"][channel]
    cam_to_global, sd = acc_lidar.get_frame_transform(nusc, token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    K = np.asarray(cs["camera_intrinsic"], dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"{channel} has no 3x3 camera_intrinsic (got shape {K.shape})")

    return CameraFrame(
        channel=channel,
        frame_idx=int(frame_idx),
        sample_token=sample["token"],
        sample_data_token=token,
        image_path=Path(nusc.dataroot) / sd["filename"],
        timestamp=int(sd["timestamp"]),
        K=K,
        image_size=(int(sd["width"]), int(sd["height"])),
        cam_to_ego=acc_lidar.pose_matrix(cs["translation"], cs["rotation"]),
        cam_to_global=cam_to_global,
        cam_to_ref=global_to_ref @ cam_to_global,
    )


def load_sequence(nusc, sequence: str, reference: str = "lidar"):
    """(scene, samples, global_to_ref) for a scene or log name."""
    scene = resolve_scene(nusc, sequence)
    samples = scene_samples(nusc, scene)
    if not samples:
        raise SystemExit(f"Scene {scene['name']} has no keyframes")
    return scene, samples, reference_transform(nusc, samples, reference)


def collect_frames(nusc, sequence: str, channels, frame_indices, reference: str = "lidar"):
    """A CameraFrame per (keyframe, channel), keyframe-major then channel-minor. Returns
    (frames, scene, samples, global_to_ref).
    """
    scene, samples, global_to_ref = load_sequence(nusc, sequence, reference)

    for idx in frame_indices:
        if not 0 <= idx < len(samples):
            raise SystemExit(
                f"Keyframe {idx} out of range for {scene['name']} "
                f"({len(samples)} keyframes: 0..{len(samples) - 1})"
            )

    frames = [
        build_camera_frame(nusc, samples[idx], idx, channel, global_to_ref)
        for idx in frame_indices
        for channel in channels
    ]
    return frames, scene, samples, global_to_ref


def normalized_intrinsic(K, image_size) -> np.ndarray:
    """Pixel-space OpenCV K -> the normalized K the TRELLIS renderer expects."""
    width, height = image_size
    normalized = np.asarray(K, dtype=np.float64).copy()
    normalized[0, :] /= float(width)
    normalized[1, :] /= float(height)
    return normalized.astype(np.float32)
