- **The corrected world.** The dataset's poses have z = 0, so on a slope each frame placed the same ground at another
  height (up to 1 m on a ramp). Ingest corrects each keyframe's height and tilt from the LiDAR; the cameras, the fused
  LiDAR, the corrected annotations (`derived/geometry/annotations_v001.json`: each box's `translation_local`,
  `rotation_wxyz`, `size_wlh`, `timestamp_us`) and every toolkit command are in that world, where the photos, the
  LiDAR and the boxes agree. Take positions from these only, never from the dataset's tables or ego poses; a script
  that reads a raw LiDAR sweep corrects it with `toolkit.rigid_world.Corrections.load(<project>).points(xyz, t_us)`
  (`xyz` in local metres as the log's pose places them, `t_us` the sweep's timestamp).
