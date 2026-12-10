---
name: astra-fix
description: Steps 4 to 6 of an Astra scene reconstruction - the audit and its problem list, fixes (overrides, new spec versions, support-fit), rebuilds and previews, looped until the scene is right. Read it before the first audit.
---

# Audit, fix and preview

4. **Audit.** `astra audit --run <project> --blend outputs/<scene id>_vNNN.blend --glb outputs/exports/<scene id>_vNNN.glb --version <tag>`.
   Read `outputs/validation/audit_<tag>_summary.txt`. Pass/fail: materials (tiles on the right materials), camera error
   on the saved file (target well below 1 px), ground contact (vehicle-timestamp pairs more than 0.10 m off the support
   surface; target 0), vehicle footprint overlaps, and the GLB review. Reported: outline IoU per vehicle and traced
   object (`outline_metrics_<tag>.json`, with overlays). Per-vehicle gaps and the static inventory are in
   `scene_audit_<tag>.json`. The audit does not judge buildings: compare them with the source images in a preview.
<!-- slot:audit -->
5. **Fix.** For each problem the audit or your review finds: a small correction to an existing value (a height, a
   position, a rotation) goes as one entry, with its evidence, into `derived/overrides.json` (format in `docs/spec_formats.md`; name it in a new recipe version); a
   structural change (a missed object, a different roof type) is a new spec version. Vehicles off the ground (the contact
   check): `astra support-fit --run <project> --audit <tag> --spec <the vehicle spec that build used> --out <new version>`.
   Then write a new recipe version naming the new files, rebuild with a new version and re-audit. Never write a script
   that patches the scene.
<!-- slot:fixing -->
6. **Preview.** `astra render --run <project> --blend <blend> --version preview_vNNN --preview` (25 % size, a few frames,
   no audit needed). Compare with the source images before any full render.

Do not deliver a first draft and leave refinement for later: loop through steps 4–6 until the scene is right, then
render once (skill `astra-delivery`).
