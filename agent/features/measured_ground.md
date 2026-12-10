- **The measured ground.** The road follows the terrain (its crown, ramps), so the ground is the height grid ingest
  measured from the LiDAR (`ground_surface` in `world_v001.json`), not its plane. Take every absolute height you write
  (a building's or composite's `base_z`, a point on the ground) from `astra ground --run <project> --xy X Y [X Y ...]`
  (or `toolkit.ground.Ground.load(<project>)` in a script), never from `ground_plane_z_from_local_xy`. Heights relative
  to the ground stay relative; the build, triangulation on the ground, `astra look` and the other tools already use it.
