---
name: astra-vehicles
description: Step 2 of an Astra scene reconstruction for vehicles and bicycles - the vehicle spec from the annotations, SAM3D assets (reuse or generate), metric meshes, outline jobs and specs check. Read it before writing the vehicle spec.
---

# Specs: vehicles and bicycles

Write the vehicle spec into `derived/agents/`. Every value carries its evidence and confidence (guide section 6).
Formats: `{{toolkit}}/docs/spec_formats.md` (vehicles, street and
ground, buildings).

   **Vehicles and bicycles** (SAM3D first: its meshes look much better than procedural bodies):
   1. From the annotations, write a first `derived/agents/vehicle_specs_vNNN.json` with your script: every annotated
      vehicle (dimensions, poses, static or dynamic), plus vehicles without an annotation that you find (e.g. parked bicycles).
   2. `astra sam3d-frames --run <project> --spec <spec> --out derived/agents/sam3d_frames_vNNN.json`: per vehicle, the
      existing SAM3D assets that match it and its views ranked by visibility.
   3. For each vehicle, in this order: reuse its matched asset (look at the asset's turntable and cutout); else generate
      one from its best usable view with `astra sam3d-generate` (all of them in one jobs file; look at each preview.png);
      only if neither works, a procedural body, with `fallback.reason` `low_visibility` or `bad_sam3d_mesh` and its
      evidence (formats). The SAM3D skill has the details.
   4. `astra vehicle-mesh --run <project> --spec <spec> --out <next spec version>` turns each chosen asset into a metric
      mesh. For every vehicle it reports under `front_ambiguous`, look at its overlay, set `front_sign`, run it again.
<!-- slot:vehicles-photos -->
   5. `astra outline-jobs --run <project> --spec <final spec> --version vNNN` makes the audit's outline jobs from each
      vehicle's observed view (`camera`, `source_mask_path`, `source_sample_data_token`, `source_timestamp`).
   6. `astra specs check --run <project> --vehicles <final spec>`: fix every error; read every warning.
   After a build and audit (steps 3-5), `astra support-fit` puts the vehicles (parked and moving) onto the built street surfaces.
<!-- slot:vehicles -->
