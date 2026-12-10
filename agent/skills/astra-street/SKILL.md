---
name: astra-street
description: Step 2 of an Astra scene reconstruction for street objects, ground, road and paint - street candidates, curbs, sidewalks, medians, cones, lane lines, the ground mesh, the rear road and specs check. Read it before writing the street spec.
---

# Specs: street objects, ground, road and paint

Write the street spec into `derived/static/`. Every value carries its evidence and confidence (guide section 6).
Formats: `{{toolkit}}/docs/spec_formats.md` (vehicles, street and
ground, buildings).

   **Street, ground and road** (`derived/static/street_specs_vNNN.json` and `rear_road_vNNN.json`, formats in the spec
   reference):
   1. `astra street-candidates --run <project> --out derived/static/street_candidates_vNNN.json`: vertical LiDAR
      structures (poles, posts, trunks) with review overlays. Classify them from the images; find the objects LiDAR
      misses (triangulate them across views and frames).
   2. Fit the curbs, sidewalks and their openings, road slabs, paint, crosswalks and the bridge span from the LiDAR and
      the images; write the street spec, with its `ground` block, with your script. Model the street as far as vehicles
      drive or park in view, not just along the ego path: `specs check` reports annotated vehicles and street objects
      that would stand on no modelled surface.
   3. `astra ground-mesh --run <project> --spec <street spec> --out derived/static/ground_mesh_vNNN.json`, then name that
      file as `mainland_ground` in a new street spec version.
   4. Write the rear-road spec (the road behind the first camera position, fitted in the back camera).
   5. Trace the outlines of the street objects you can see clearly (traced outline format).
   6. `astra specs check --run <project> --street <spec> --rear-road <spec> --jobs <traced outlines>`.
<!-- slot:street -->
