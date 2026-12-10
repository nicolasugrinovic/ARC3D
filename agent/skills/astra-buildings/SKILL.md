---
name: astra-buildings
description: Step 2 of an Astra scene reconstruction for buildings - facade planes, triangulated corners, the building inventory and specs, textures, the skyline, colours per side and specs check. Read it before writing the building specs.
---

# Specs: buildings

Write the building inventory and specs into `derived/buildings/`. Every value carries its evidence and confidence
(guide section 6). Formats: `{{toolkit}}/docs/spec_formats.md`
(vehicles, street and ground, buildings).

   **Buildings** (`derived/buildings/building_inventory_vNNN.json` and one spec per building, formats in the reference):
   1. `astra facade-planes --run <project> --out derived/buildings/facade_planes_vNNN.json`: the street walls in the
      LiDAR (offset, extent, heights) with review images. Decide which building each wall belongs to and where
      buildings end; include the distant skyline and landmarks you see.
   2. Pick roof corners and building corners in the images; `astra triangulate` turns them into 3D points (on a facade
      plane, on the ground, or from two or more views) for positions and heights.
   3. Write the inventory and the specs (style, floors, bays, colours, signs as geometry, evidence per value) with your
      script; parts of one building share `part_of`.
   4. `astra textures --run <project> --inventory <inventory> --out derived/materials/surface_tiles_vNNN.json`.
   5. Trace the outline of each landmark you can see clearly (traced outline format; `object_name` as it says).
   6. `astra specs check --run <project> --buildings <inventory> --tiles <manifest> --jobs <traced outlines>` (add
      `--street` and `--rear-road` when you have them: buildings must not stand on the road).
   The audit does not judge buildings: compare them with the source images in a preview.
<!-- slot:buildings -->
