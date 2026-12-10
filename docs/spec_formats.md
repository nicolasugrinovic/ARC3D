# Spec formats

What the toolkit's generators and checks read from your project's `derived/`. Check your files with
`astra specs check --run <project> --vehicles <spec>` (a spec that fails the check will not build correctly).

## Conventions (all specs)

- **Frame:** local metres = nuScenes global XYZ minus `origin_global` of `derived/geometry/world_v001.json`; Z up.
  `yaw` in radians, counter-clockwise from +X (the nuScenes box heading). Ground height at (x, y):
  `z = a*x + b*y + c` with `ground_plane_z_from_local_xy = [a, b, c]` from the same file; when the file names a
  `ground_surface` (feature measured_ground), the ground is that measured height grid instead and the plane
  only its best fit: `astra ground --run RUN_DIR --xy X Y` (or `toolkit.ground.Ground`) gives its height.
  Everything below that says "the ground plane" then means this ground.
- **Time:** `timestamp_us` = nuScenes microseconds (the `timestamp` of `sample_annotation` / `sample_data`).
- **Annotations:** objects are placed only from what the photos show. `derived/geometry/annotations_v001.json` holds
  the annotation boxes a photo shows; specs check refuses an annotated object no photo shows, and a pose taken at a
  keyframe where no photo shows its box (outside the photos, a dynamic vehicle follows its motion policies).
- **Confidence** (one per placed object, and per value where it differs): `LiDAR`, `triangulated`, `ground-contact`,
  `image-review` or `assumed`. Every measured value says where it comes from (`*_evidence`, `evidence`, `review_reason`).
- **Files:** one complete JSON per version, `..._vNNN.json`, never overwritten and never a patch on an older version.
  Paths inside a spec are relative to the project, except read-only external inputs (SAM3D assets, segmentation masks),
  which are absolute.

## Vehicles and bicycles: `derived/agents/vehicle_specs_vNNN.json`

All vehicle classes (car, truck, bus, trailer, van, construction vehicle, motorcycle, bicycle) use this one format.
Cyclists and pedestrians are not reconstructed: list cyclists under `excluded`.

Top level:

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | `"vehicle-specs-v001"` |
| `vehicles` | list | one entry per placed vehicle (below) |
| `excluded` | list | `{instance_token, reason}` for annotated objects you deliberately leave out (e.g. `cycle.with_rider`) |
| `world_origin_global` | [x, y, z] | must equal `origin_global` of `world_v001.json` |
| `support_model` | string | how vehicles touch the ground, e.g. `"derived/geometry/world_v001.json ground_plane_z_from_local_xy"` |
| `limitations` | list of strings | what is assumed or uncertain (copied into the delivery) |

Per vehicle, required:

| Field | Type | Meaning |
|---|---|---|
| `object_name` | string | unique Blender object name, e.g. `Vehicle_<first 12 hex of the instance token>` |
| `instance_token` | string | nuScenes `instance` token (32 hex), or `unannotated_<label>` for a vehicle you found without an annotation |
| `category` | string | nuScenes category, e.g. `vehicle.car`, `vehicle.bicycle` |
| `dimensions_lwh_m` | [l, w, h] | metres; nuScenes `size` is [w, l, h], so reorder it |
| `dimensions_evidence` | object | `{type, source}`, e.g. `{"type": "LiDAR", "source": "median annotation size"}` |
| `static` | bool | true: placed once; false: animated along `poses`. After its last pose a moving vehicle drives on at its last speed (along the street in its lane, else straight on), and is removed once no camera sees it within 40 m or its road ends; slower than 0.5 m/s it stays at its last pose; before its first pose it stays at its first. Poses you add past the annotation come first |
| `poses` | list | time-ordered `{timestamp_us, location: [x, y, z], yaw}`; a static vehicle uses its middle pose. The generator puts z on the ground (the plane, or the measured `ground_surface`); keep the annotation's centre height as `annotation_center_z` if you have it. From `derived/geometry/annotations_v001.json` (`translation_local`, the yaw of `rotation_wxyz`: the corrected world), never the dataset's tables |
| `asset_source` | string | `existing:<SAM3D run dir>`, `generated:<your SAM3D out dir>` or `procedural_fallback` |
| `confidence` | label | see Conventions |
| `review_reason` | string | why this asset and placement were accepted (what you looked at) |

Per vehicle, the body, one of:

| Case | Fields |
|---|---|
| SAM3D asset | `asset_glb`: the asset's `asset.glb`. Then run `astra vehicle-mesh --run <project> --spec <this spec> --out <next version>`: it writes the metric mesh and adds `metric_mesh_path` and `fit` to the new version. Optional: `front_sign` (+1 / -1), `max_faces` (default 40000). The mesh also carries the full asset's colour baked into a texture (`fit.texture`), and a vehicle within 12 m of a camera gets 80000 faces unless `max_faces` is set |
| Procedural fallback (last resort) | `procedural_style`: `sedan`, `suv`, `bicycle` or `motorcycle`; `body_color`: [r, g, b, a] in 0-1; `fallback` (below) |

**SAM3D first.** SAM3D meshes look much better than procedural bodies. In this order: reuse a matched existing asset
(`astra sam3d-frames` lists them per vehicle); else generate one from the vehicle's best usable view
(`astra sam3d-generate`); only if neither works, a procedural body, with `fallback`:

| `fallback.reason` | When | Evidence fields (checked by `astra specs check`) |
|---|---|---|
| `low_visibility` | no view of the vehicle is usable: every view too small, truncated or occluded | `sam3d_frames`: the sam3d-frames file in which this vehicle has no usable view and no matched asset |
| `bad_sam3d_mesh` | the matched assets and your generation were all looked at and are unusable (a fragment, the wrong shape) | `rejected`: [{`asset`: asset or generation folder, `problem`: what is wrong}] |

`front_sign`: which way the asset faces along its length. Without it, `vehicle-mesh` picks the direction whose
silhouette matches the source mask better; when both directions score within 0.02 IoU (e.g. a pure side view) it
reports the vehicle under `front_ambiguous`. Look at its overlay (`metric_meshes_vNNN/<object_name>_fit_vNNN.jpg`) and set
`front_sign`, then run `vehicle-mesh` again into a new version. With the harness feature `asset_front` the SAM3D asset's own frame
decides instead: its nose end goes forward; only a vehicle without a clear nose (a trailer, or a mesh whose length does
not lie along the asset's Z) is reported under `front_ambiguous`, and `front_sign` is accepted only for those.

Per vehicle, the observed view (needed for the front choice and for the outline check; leave all four out if no
usable mask exists):

| Field | Meaning |
|---|---|
| `camera` | e.g. `CAM_FRONT_LEFT` |
| `source_mask_path` | binary mask (white = this vehicle) at the source image's full resolution |
| `source_sample_data_token` | the camera `sample_data` token of that image (`derived/cameras/camera_specs_v001.json` lists them) |
| `source_timestamp` | that image's `timestamp_us` |

Per vehicle, optional corrections (each with its evidence):

| Field | Meaning |
|---|---|
| `support_offset_m` + `support_evidence` | static only: lift (+) or lower (−) the vehicle from the ground plane, metres; evidence as text or `{type, source}` |
| `static_orientation_euler` | static only: [rx, ry, rz] radians, replaces the pose's yaw (e.g. on a slope) |
| `dynamic_support_poses` + `dynamic_support_evidence` | dynamic only: `{timestamp_us, location, rotation_euler}` keyframes that replace the plane-following motion |
| (feature wheel_contact) | `astra support-fit` sets these from the audit's wheel measurement: wheels 1.5 cm into the surface |
| `pre_observation_motion_policy`, `post_observation_motion_policy` | dynamic only: what the vehicle does before its first and after its last annotation (stated as an assumption) |

## Outline jobs (what the audit's outline IoU compares)

- **Vehicles:** `astra outline-jobs --run <project> --spec <vehicle spec> --version vNNN` writes
  `derived/cameras/outline_jobs_vNNN.json` from the observed-view fields above and copies the masks into the project.
- **Traced outlines** (street objects, landmarks): a JSON list, or `{"items": [...]}`, of
  `{object_name, camera, index, observed_polygon: [[u, v], ...] in source pixels (1600x900), evidence}`, where `index` is the
  camera frame index in `camera_specs_v001.json`. `object_name` is the scene object the audit masks: a street object's
  `id`, a building's `<id>_architecture` (its main body; signs and details are separate objects), a landmark's `id`.
  One entry per object: pass only your current outline files to `astra specs check --jobs`, with the specs they outline
  (an object in two files, or a name those specs do not build, is an error).

## Recipe: `derived/recipe_vNNN.json`

The build has a fixed list of generator modules (cameras, street, buildings, rear road, vehicles, surface tiles, render
settings); your recipe only names the spec files they read. One JSON object:

| Field | Value |
|---|---|
| `vehicles` | your current vehicle spec (after support-fit, if you ran it) |
| `street` | your current street spec (with its `ground` block) |
| `rear_road` | your rear-road spec, or `null` |
| `buildings` | your current building inventory |
| `tiles` | the `astra textures` manifest for that inventory |
| `outline_jobs` | the files the audit compares outlines with: your vehicle outline jobs (`astra outline-jobs`) and your traced outlines (street objects, landmarks) |
| `overrides` | `derived/overrides.json`, or `null` (step 5) |
| `composites` | optional: your current composite objects file (below) |
| `sun` | optional: `astra sun`'s file; the render's sun and sky light come from it |
| `sky` | optional: `astra sky`'s file; the sky the cameras see is painted from it |
| `sky_hdri` | optional (with `sky`; feature sky_hdri): `astra sky-hdri`'s file; the cameras see its panorama of the photos' sky instead of the painted one, the light stays `sky`'s |
| `ground_texture` | optional (feature photo_ground): `astra ground-texture`'s manifest, made on a build's exported ground (`outputs/validation/ground_surface_<version>.npz`); the build puts the photos' colour on the ground's top faces and refuses it when the ground changed since (a new curb, strip or ground mesh needs a new one) |
| `objects` | your scene object list (below); `specs check` checks it against the files the recipe names |
| `far_context` | optional: `astra skyline`'s far context file (below); the build makes its blocks |
| `bridge` | with a street `bridge`: `astra bridge`'s file (below); the build makes its lines marked `build` |
| `exposure_offset` | optional: stops added to the neutral light's exposure, `astra colors --regions`'s `exposure_offset_stops` (the render's lit road against the photos'); -3 to 3 |
| `walls` | `astra walls`'s file (below); checked, not built: no building may stand in its openings, and with the photo check every opening and every building on a LiDAR front needs a verdict |
| `notes` | optional text: why these versions |

Every path is relative to the project, and must exist. Check it before building:
`astra specs check --run <project> --recipe derived/recipe_vNNN.json` checks every file it names, together (so
buildings are checked against the street, and traced outline names against all specs). `astra build` expands it into the
module list and records that as `outputs/validation/recipe_expanded_<version>.json`. A new recipe is a new version.

## Scene object list

`derived/objects_vNNN.json`, named by the recipe's `objects` (the build does not use it; `specs check` does):
every kind of object the photos show, so none is left out unnoticed.

```json
{"objects": [
  {"id": "bridge_railing_right", "kind": "railing", "where": "right edge of the bridge, s -40 to 30",
   "seen_in": ["CAM_BACK_RIGHT/008", "CAM_FRONT_RIGHT/010"], "built_as": ["Bridge_railing_right"]},
  {"id": "parking_meters", "kind": "parking meter", "where": "left sidewalk, s 60 to 90", "seen_in": ["CAM_FRONT_LEFT/030"],
   "omitted": "too thin for the LiDAR and no clear view of its shape"}]}
```

| Field | Meaning |
|---|---|
| `id` | unique in the list |
| `kind` | what it is (railing, fence, sign, bench, median blocks, landmark, ...) |
| `where` | where along and across the street, in words or s and t |
| `seen_in` | the photos that show it, `CAM_<name>/<keyframe>` |
| `built_as` | what builds it: street object, composite or building ids, vehicle object names, or `street:<road field>` (e.g. `street:lane_lines`, `street:reviewed_crosswalks`) |
| `omitted` | instead of `built_as`: why it is left out (also listed under the README's limitations) |

`specs check` refuses an entry with neither `built_as` nor `omitted`, or whose `built_as` names nothing the recipe builds.

## Far context: `derived/buildings/far_context_vNNN.json`

Written by `astra skyline --run <project> --blend <a first build> --out derived/buildings/far_context_vNNN.json`, never by
hand. What the photos show beyond the built scene (not sky, not built, not a near object), in the quarter keyframes of
every camera, becomes `blocks`: each a prism whose front is the photo's outline at its range, on a vertical plane facing
the camera that saw it, down to the ground. Per block: `id`, `view`, `outline_world` ([x, y, z] points of the front),
`normal_xy` (towards that camera), `depth_m` (assumed), `distance_m` and `distance_source` (`lidar`, `triangulated`,
`silhouette`, `..._neighbour` (a measured part of the same region), `assumed_behind`, `assumed`), `points`, `color` and
`side_color` (linear), `evidence`. A range is the nearest dense surface of the LiDAR points there, not their median
(points behind a facade or seen through glass fall in the same pixels). `near`: parts closer than 60 m the build misses
(view, pixel box, range; `instance`: a whole building the photo's masks outline, its range from its street-level
returns): build them as buildings or objects; nothing behind them is made a block. Blocks have a `kind`: `building` (one per
SAM3 building instance), `block` (the rest), `deck` (a far bridge's deck, hanging at its range, not down to the ground),
`on_deck` (what stands on a deck, a truss), `pier`; `instance` names the mask. A front takes `color`, chosen from its
photo pixels; no photo goes on any surface. `cutout` (mask PNG, project-relative; only for fronts with sky inside) and
`uv` (one per outline vertex): the front is transparent where the photo it was found in sees sky through it.
`dropped`: blocks of assumed range that landed on sky in the check views. `check`: per keyframe not used to find the blocks, the share of its far pixels they cover and
the share of their pixels on sky. The sheet (.jpg) shows both. Name the file in the recipe as `far_context`; the build
puts the blocks in the collection Far_context (each counts as a building). A scene object list may name a block id or
`far_context` in `built_as`.

## Bridge: `derived/static/bridge_vNNN.json`

Written by `astra bridge --run <project> --out derived/static/bridge_vNNN.json`. `lines`: the railings and barriers the
LiDAR shows along the street, each `{id, kind (bridge_railing, bridge_barrier, railing_or_fence), build, polyline_xy
(world, following the line), base_z (the surface under each vertex: one smooth profile, the road's grade beside the line plus a kerb offset; `base`
says how), heights / build_heights (top_m, bottom_m; a
barrier's beam_m band), parts (a barrier the LiDAR shows as a wall with a rail on it and a girder behind it: offsets
across the line, left positive, and heights; style's bracket_spacing_m and stiffener_spacing_m from the photos), rms_m, s_extent, neighbours (id, spacing_m), beyond shares, style (baluster_spacing_m,
post_spacing_m from the photos, null where not measured))}`. Lines of a bridge (nothing beyond the railing: water or a
drop) are marked `build`; set `build` yourself on another line the photos show is a railing to build it too. With a
`bridge` in the recipe, the street spec's `bridge` needs `parapets: false` (no fixed parapets; `specs check` refuses
them). Built in the collection Bridge_railings (objects Bridge_<id>); a scene object list may name them or `bridge`.

## Camera gains: `derived/light/camera_gains_vNNN.json`

Written by `astra camera-gains --run <project> --out derived/light/camera_gains_vNNN.json`: `gains[camera][frame]`
= [r, g, b], each photo's exposure and white balance against CAM_FRONT's (a photo's linear colour divided by them is
in CAM_FRONT's), fitted to the road every camera sees; `cameras` per camera its exposure in stops and white balance.
Pass it as `--gains` to `astra skyline` (far blocks' colours as albedos), `astra colors --regions` and `astra bridge`.
With the neutral light the render shows lit open ground at its albedo, so a colour measured this way
renders as itself.

## Reviews: `derived/reviews/<file stem>.json`

Written by `astra review --run <project> --file <json> --verdict accept|correct --reason "..." [--corrected-by <json>]`,
never by hand. Far context, the bridge and the sun files carry `flags` (`[{id, flag, level: check | info, value, limit,
message}]`: the tool's own checks of its values against the scene) and `review_sheet` (a compact .jpg: the photo with
the result drawn on it, flagged items red). A correction is a new file made by the tool's options (`astra skyline
--from <json> --drop/--near <ids>`, `astra bridge --from <json> --remeasure/--no-build <ids>`, `astra sun --from <json>
--assume-default`); it names `corrected_from` and needs its own review. A review: `file`, `sha256`, `verdict`, `reason`,
`flags`, `corrected_by`, `time_utc`; one per file. The build and specs check refuse a recipe whose far_context, bridge or
sun file has no `accept` review of exactly its content.

## Walls: `derived/buildings/walls_vNNN.json`

Written by `astra walls --run <project> --planes <facade planes> --out <file>` from `astra facade-planes`' wall
segments, never by hand. `openings`: open ground the LiDAR sees between the street walls, `{id (O1, ...), side (left |
right), s_range (m along the drive from the first camera), width_m, wall_line_m (the street wall's distance from the
drive), open_depth_m, angle_deg (against the street's perpendicular, null when not measured), center_xy, into_xy,
polygon_xy (the ground it covers), fronts_beside}`. `fronts`: a proposed building front per LiDAR wall, `{id (F1, ...),
segment, side, s_range, start_xy, end_xy, tangent_xy, inward_xy, width_m, distance_m, depth_m (null: no side wall
seen), depth_from, height_seen_m (the highest wall return: a lower bound), point_count, wall_support, behind,
in_front_of, openings_beside}`; `through_walls`: open stretches with a wall across them (glass, arcades), not openings.
A building on a front takes `front_start_xy`, `front_tangent_xy` and `width_m` from it (several buildings split it).

Photo checks: `astra photo-check --run <project> --walls <walls> --item O1 | --building <id>` writes a sheet
(`outputs/look/photo_check_<item>_vNNN.jpg` and `.json`: the frames it showed); with `--verdict`, `--frames` and
`--reason` it records `derived/reviews/photo_checks/<item>_vNNN.json` (`item, kind, verdict, reason, frames, walls,
walls_sha256`, for a building also `inventory` and `footprint_key`), never by hand; the newest counts. Verdicts: an
opening `street`, `driveway`, `plaza` or `not_open`; a building `confirmed` (of its current footprint and height) or
`changed`.

## Overrides: `derived/overrides.json` (step 5)

Small corrections to values already in your specs, each with its evidence; named by the recipe's `overrides`.
`{"overrides": [entry, ...]}`, entry:

| Field | Value |
|---|---|
| `id` | unique, e.g. `o001` |
| `file` | a spec the recipe uses (`vehicles`, `street`, `rear_road`) or a building spec its inventory names |
| `select` | optional: the one record in a list of that file, e.g. `{"object_name": "Vehicle_…"}` or `{"id": "lamp_012"}` |
| `field` | dotted path in that record (or the file); integers index lists: `height_m`, `location.0`, `support_offset_m`, `dynamic_support_poses.4.location.2` |
| `was`, `value` | the value in the file now, and the corrected one |
| `evidence` | `{source, confidence}` (the measurement or audit result that shows it; confidence as for specs) |
| `reason` | what the audit or your review found |

Only a number, a list of numbers of the same length, or true/false can be corrected; never a colour (its texture is made
from it), a string, a new field or a removal: those are structural changes and a new spec version. `was` must match the
file (a stale correction is an error). `astra specs check --recipe` checks them; `astra build` writes corrected copies
under `outputs/validation/overridden_<version>/` (your files are never edited), builds from them, and lists what it
applied in `outputs/validation/overrides_applied_<version>.json`. Heights the generators take from the built surfaces
are not corrected by an override: street objects rest on the surface under them (their `location[2]` is replaced), and a
static vehicle's height is its `support_offset_m` (use `astra support-fit`). When you write a new version of a spec, fold its
corrections into it and drop them from the overrides.

## Buildings: `derived/buildings/building_inventory_vNNN.json` and one spec per building

Helpers: `astra facade-planes` (vertical building faces in the LiDAR: offsets, extents and heights of street walls),
`astra triangulate` (points you pick in the images -> 3D: on a facade plane, on the ground, or from several views; e.g.
roof corners for heights), `astra textures` (a brick tile per building from its `brick_color`; name its manifest in the
recipe).

Inventory: `{objects: [{id, path}, ...]}`, `path` = that building's current spec (e.g.
`derived/buildings/<id>/spec_vNNN.json`; keep older versions next to it as its iteration history).

Building spec (`kind: "building"`), required:

| Field | Meaning |
|---|---|
| `id`, `kind` | unique id; `"building"` |
| `front_start_xy` | [x, y] of one front corner at street level |
| `front_tangent_xy`, `inward_xy` | unit vectors along the front and into the building (perpendicular) |
| `width_m`, `depth_m`, `height_m` | along the front, inward, and to the main roof (m) |
| `base_z` | height of the base (m, local frame; the ground there: `astra ground` where the world has a measured `ground_surface`). Keep it at the front corner; where the ground falls away along the walls the build continues them down to it |
| `floors`, `bay_count` | storeys; window bays along the front |
| `style` | `historic`, `ornate`, `plain`, `museum`, `arch_entry`, `gabled`, `glass_dark`, `glass_silver`, `glass_silver_tower`, `glass_silver_tower_base`, `parking_banded`, `terminal_white`, `tower_banded`, `tower_grid` |
| `arched_windows` | true or false |
| `brick_color` | [r, g, b] linear 0-1 (facade colour; also the texture colour) |
| `side_colors` (optional) | a wall colour per side where the sides differ (a buff front, a red-brick end): `{front, back, start, end: [r, g, b]}`, any of them; `start` is the end wall at `front_start_xy`, `end` the one `width_m` along `front_tangent_xy`; the others use `brick_color`. `astra colors` measures each side |
| `footprint_xy` (optional; feature footprint_polygons) | the footprint as a polygon `[[x, y], ...]` (world, 4 or more corners): the front first (`front_start_xy`, then `width_m` along `front_tangent_xy`), then the far end's wall, the rear and the wall back to `front_start_xy`. Only where `astra footprint` says polygon (a LiDAR side wall clearly leaves square); copy its `footprint_xy` and evidence (as `evidence.footprint`). The build extrudes it with a facade on every edge; without it the building is the box `width_m` x `depth_m` |
| `signs` | list of `{text, x_fraction, z, size, color}` (raised letters on the front; empty list if none) |
| `roof_observations` | the roof points you used: `{camera, index, pixel, world_local, height_m, evidence}` (empty list if none) |
| `evidence` | per value: `position`, `width`, `depth`, `height` (and `facade`, `rear` if used), each `{source, confidence, ...}` |

Required by style: `gabled` `roof_pitch_height_m`; `glass_silver` `side_sign {text, size, y_fraction, z, evidence}`;
`glass_silver_tower` `crown_height_m`; `terminal_white` `roof_towers [{x, y, radius, height, top_slope_m}]` and
`terminal_band_height_m`; `tower_banded` `banded_details {band_color, crown_height_m, horizontal_band_height_m,
perimeter_pier_width_m, evidence}`; `arch_entry` `entry_arch {x_fraction, outer_radius, inner_radius, spring_z,
door_height_m, door_radius_m, depth, glass_recess_m, ring_bands, source, confidence}`: numbers in metres (`x_fraction`
0-1 along the front), `ring_bands` a list of rings `{inner, outer, front_y, material}` (radii and offset in metres;
`material` `"stone"` or another name), e.g. `[{"inner": 4.15, "outer": 4.55, "front_y": -0.3, "material": "stone"}]`.

Optional (any style): `window_upper_color`, `window_lower_color` + `window_appearance_evidence`; `annex
{origin, size, bay_count, sign, sign_size, tower_origin, tower_size, evidence, confidence}`; `upper_modern_block {x_m, y_m,
width_m, depth_m, height_m, floors, bays, color, window_color, evidence}`; `vertical_blade_sign {x_m, projection_m,
bottom_m, height_m, thickness_m, text, text_size_m, panel_color, letter_color}`; `recessed_portals [{face, start_m, end_m,
bottom_m, height_m, depth_m, lintel_m, number, white_lining, confidence}]`; `residential_groundfloor`;
`clip_front_facade_around_arch`; `preserved_roof_fixtures [{x_m, y_m, z_m}]`. A building the styles cannot express is
a composition of parts (several specs, each with `part_of: <composition id>`; parts of one composition may overlap).
Write every spec complete (no references to an older version). Every building and landmark colour (any `*color`
field, including nested ones) is [r, g, b] linear 0-1, without alpha.

Landmark (`kind: "lathed_landmark"`, a turned body such as a giant bottle): `id`, `center_xy`, `base_z`, `height_m`,
`body_radius_m`, `profile_normalized` ([[height fraction, radius fraction], ...] from base to top), `body_color`,
`sign_text`, `sign_color`, `sign_normal_xy`, `awning_count`, `evidence`. Its generator paints the body red
above 0.87 of the height, and puts a flat oval sign at 0.49 of the height spanning about ±45° around the body: the body
must be narrower than about 0.92 × `body_radius_m` there, or it shows through the sign. A composite (below) has neither rule.
Refused (feature `no_scene_generators`): build such an object as a composite.

### Composite objects: `derived/composites/composites_vNNN.json`

For objects no fixed kind or building style covers: landmarks (a giant bottle), booths, kiosks, parking meters, benches,
sign assemblies. Named by the recipe's `composites`; checked with `astra specs check --run <project> --composites <file>`
(also through `--recipe`). One file holds every composite: `{"objects": [object, ...]}`. Object:

| Field | Value |
|---|---|
| `id` | unique; the scene object's name (traced outlines name it as it is) |
| `category` | `buildings` (landmarks, building parts: counted as buildings) or `static` (street objects) |
| `kind` | `"composite"` |
| `origin_xy`, `base_z` | the object's origin (local metres) and the height of its base (on the ground: `astra ground` where the world has a measured `ground_surface`) |
| `heading_deg` | rotation about the vertical axis (degrees; part x runs along it) |
| `parts` | 1-200 parts (below), in the object's frame |
| `evidence` | `{shape, position, ...: {source, confidence}}` as for buildings |

Every part has `id`, `shape`, `color` [r, g, b] (0-1, linear) and optionally `at_m` [x, y, z] (default origin),
`rotation_deg` [rx, ry, rz] (about `at_m`; not on decals), `roughness`, and `repeat`: `{"around": n, "start_deg": a}`
(copies turned about the object's vertical axis, e.g. 8 awnings round a bottle) or `{"along": n, "step_m": [dx, dy, dz]}`.

| `shape` | Fields |
|---|---|
| `lathe` | `profile_m` [[z, r], ...] from the bottom up, turned about a vertical axis through `at_m` (measure it with `astra lidar radial`); optional `bands` [{`z`: [z0, z1], `color`}] |
| `extrude` | `footprint_m` [[x, y], ...] relative to `at_m`, raised by `height_m` |
| `box` | `size_m` [x, y, z], centred on `at_m` in x and y, bottom at its z |
| `cylinder` / `cone` | `radius_m` (cone: [bottom, top]) and `height_m`, base centre at `at_m` |
| `sphere` | `radius_m`, centre at `at_m`, optional `scale` [sx, sy, sz] |
| `decal` | a sign on another part `on`: `azimuth_deg` and `z_m` (its centre, in the object's frame), `size_m` [width, height], `outline` `oval` or `rect`, optional `text`, `text_color`, `text_height_m`. On a lathe, cylinder or cone it wraps onto the host's surface (so it never sinks into it); on a box it lies on the face `azimuth_deg` points at |
| `foliage` | leaves filling a `hull` around a solid core (the hedge and shrub kinds' leaves): `ellipsoid` (`radius_m`, optional `scale`, centred on `at_m`), `box` (`size_m`, as a box part), `extrude` (`footprint_m`, `height_m`) or `profile` (`profile_m` [[z, r], ...] about a vertical axis through `at_m`); optional `top` `clipped` (flat, small dense leaves) or `loose` (default), `leaf_m` [length, width], `shades` {`light`, `dark`}. For leafy things that are no hedge or shrub: planters, ivy on a wall, topiary |
| `grass` | tufts of blades over `footprint_m` [[x, y], ...] (relative to `at_m`, at its z), `height_m` the blades' (0.02-1.5), optional `density` (tufts per m2, default 40) |

Organic parts (feature `organic_composites`): any part (no decal) can also take
- `texture` {`variation` 0-1 (default 0.2), `bump` 0-1 (default 0.3), `scale_m` 0.02-20 (default 0.5)}: its colour varied
  in patches about `scale_m` across and its surface bumped (weathered paint, stone, bark, soil);
- `noise` {`amplitude_m` (up to 1 m), `scale_m` 0.02-20 (default 0.5)}: its surface subdivided and moved in or out by up
  to `amplitude_m`, in bumps about `scale_m` across (rocks, rough or worn surfaces);
- `scatter` {`count` 1-2000, `on` (another part's id: copies on its upward faces) or `area_m` [[x, y], ...] with `z_m`,
  `scale` [min, max] (default [0.8, 1.2]), `rotate_deg` (default 180), `seed`}: the part copied at random points there, each
  turned about the vertical and sized at random within the ranges; its own `at_m` is ignored and it takes no `repeat`
  (stones on a bed, flowers in a planter, posts along a border).

Example, a bottle landmark with a lettered oval sign:
```json
{"id": "Hood_bottle", "category": "buildings", "kind": "composite", "origin_xy": [28.9, 3.3], "base_z": 0.1, "heading_deg": 0,
 "parts": [{"id": "body", "shape": "lathe", "profile_m": [[0, 2.9], [5.2, 2.9], [7.1, 2.5], [10.4, 1.7], [10.6, 2.1], [12.3, 1.9]],
            "color": [0.78, 0.79, 0.73], "bands": [{"z": [10.6, 12.3], "color": [0.41, 0.1, 0.07]}]},
           {"id": "awning", "shape": "box", "size_m": [1.1, 1.5, 0.04], "at_m": [3.3, 0, 2.36], "rotation_deg": [0, 24, 0],
            "color": [0.41, 0.1, 0.07], "repeat": {"around": 8}},
           {"id": "logo", "shape": "decal", "on": "body", "azimuth_deg": -129.8, "z_m": 6.0, "size_m": [4.4, 1.8],
            "outline": "oval", "color": [0.41, 0.1, 0.07], "text": "Hood", "text_color": [0.78, 0.79, 0.73]}],
 "evidence": {"shape": {"source": "astra lidar radial bottle_radial_v001", "confidence": "lidar"}}}
```

With the feature `smooth_composites`, `astra lidar radial` also writes `profile_smooth_m`. It leaves out points more
than 0.1 m from the body, fits a local quadratic over 1 m either side (kept apart at steps of more than 0.15 m between
neighbouring bins, such as a cap), and thins the result to the fewest points within 1 cm. Use it as the lathe's
`profile_m`; `smooth.spikes` lists the heights where the per-bin medians stray more than 5 cm (awnings, a sign,
people). Composites are then shaded smooth, with edges sharper than 30 degrees kept sharp. A
profile of 45 raw bins becomes about 20 points; single-bin bumps of up to 13 cm, which show as rings, are gone.

`astra specs check --run <project> --buildings <inventory> [--tiles <textures manifest>] [--street <street spec>]`:
footprints must not overlap each other, nor the road between the curbs when a street spec is given.

## Street, ground and road: `derived/static/street_specs_vNNN.json`

One file for the road surface, sidewalks, paint, street objects and the ground around them. Street coordinates:
`s` along `world.street_axis_xy`, `t` along `world.street_lateral_xy` (both from `world_v001.json`; t > 0 is the left side).
Helpers: `astra street-candidates` (vertical LiDAR structures: poles, posts, trunks, with review overlays) and
`astra ground-mesh` (the ground mesh from the LiDAR, from this spec's `road` and `ground` blocks).

Top level:

| Field | Meaning |
|---|---|
| `world` | a copy of `derived/geometry/world_v001.json` (the generator reads the street axes and the ground, plane or `ground_surface`, from here) |
| `road` | road surface, curbs, sidewalks, paint (below) |
| `style` | colours, [r, g, b, a] in 0-1: `road_color`, `concrete_color`, `metal_color`, `leaf_color`; `curb_height` (m, default 0.145) |
| `bridge` (optional) | `{span_s: [s0, s1], parapet_t: [right t, left t], confidence}`: the water / harbour span crossed by the street (the generator draws water under it and parapets along those lines); leave it out when the street crosses none. With the feature `bridge_tool`: `parapets: false` instead of `parapet_t`, the railings and barriers coming from `astra bridge` (the recipe's `bridge`) |
| `objects` | street objects (below) |
| `ground` | parameters for `astra ground-mesh` (below) |
| `mainland_ground` | path of the ground file `astra ground-mesh` wrote |
| `ground_patches` (optional) | raised/lowered pedestrian ground: `{id, center_xy, radius_m, offset_from_nominal_sidewalk_m, evidence}` |
| `access_crossings` (optional) | driveways through a sidewalk: `{side, flat_s, ramp_s, flat_t, ramp_t, lowering_m, evidence, confidence}` |
| `ground_labels` (optional) | the label grid `astra curbs` wrote (`derived/static/curbs_vNNN.npz`): the road and the ground take the photos' asphalt, concrete or grass (smoothed, in world coordinates); asphalt where no photo sees the ground |

`road`:

| Field | Meaning |
|---|---|
| `curb_fits.left`, `curb_fits.right` | curb line `t = intercept + slope * s` (m), `sidewalk_width_m`, `evidence`, `confidence`, `source` |
| `sidewalk_strips` (optional) | the sidewalks along any curve, built instead of the `curb_fits` sidewalks: `{id, curb_xy: [[x, y], ...] (the curb's road-side edge, local metres), side: left or right (where the sidewalk lies, walking along curb_xy), width_m (or widths_m, one per point), curb_height_m (default style.curb_height), corner_radius_m (optional: rounds each corner between the points with an arc), evidence, confidence}`; each strip is one continuous piece with a curb face. `astra curbs` writes them from the photos and the LiDAR. Without them the `curb_fits` sidewalks are built continuous over `sidewalk_s_range` minus `sidewalk_gaps` |
| `local_curb_adjustments` (optional) | `{side, s_center, half_length_m, offset_t_m, evidence}`: a smooth local shift of a curb |
| `extent_s` | [s0, s1] of the modelled street |
| `slab` | `{thickness_m}` of the road slab |
| `slabs` | road slabs `{s_start, s_end, corridor_from_curbs: true}` or with explicit `t_min`, `t_max` (e.g. a cross street) |
| `sidewalk_s_range` | [s0, s1] where sidewalks exist |
| `sidewalk_gaps` | `{left: [[s0, s1], ...], right: [...]}`: openings (cross streets) |
| `parking_dashes` | `{s_range: [s0, s1], step_m, offset_m}`: white parking-lane dashes, `offset_m` from each curb |
| `centerline_points` | [[x, y], ...] local metres along the yellow centre line |
| `crosswalk` | `{street_st: [[s, t], ...]}`: one zebra crossing per station |
| `reviewed_crosswalks` (optional) | `{world_corners, bars, stripe_fraction}` for crossings traced in the images; corners `[x, y]` (the build puts them on the ground) |
| `lane_lines` (optional) | extra painted lines the photos show (bike lanes, lane edges): `{points_st: [[s, t], ...], color: white or yellow, style: solid, dashed or double, width_m, dash_m, gap_m, evidence}`, in street coordinates (s along `street_axis_xy`, t along `street_lateral_xy`) |
| `road_symbols` (optional) | painted symbols: `{kind: bicycle, s, t, direction: 1 or -1 (facing +s or -s), length_m (1.8), arrow (true), evidence}` |
| `paint` | `{white_border_m, white_dash_width_m, width_double_yellow_m, centerline_exclusion_intervals: [{s_start, s_end}]}` |

`objects`: each `{id (unique), kind, location: [x, y, z of the base], height (m), evidence, confidence}` (the build rests
each object on the built surface under it, so z is only a starting value), plus, by kind:

| `kind` | Extra fields |
|---|---|
| `lamp` | `lamp_profile {foot_radius_m, shaft_radius_m, lantern_radius_m, head_length_m}`; optional `attached_plate {center_height_m, height_m, width_m, normal_xy}` |
| `stone_light` | `stone_profile {height_m, base_width_m, lantern_width_m, glass_bottom_fraction, glass_top_fraction, pedestal_profile}` |
| `tree` | `radius` (crown, m); `foliage {mode (broadleaf, drooping, conifer), branch_count, leaf_count, leaf_length_m, leaf_width_m, crown_bottom_fraction, crown_center_fraction}`; from `astra trees`: `crown_xy` [x, y] (the crown's centre: the build leans the trunk from `location` to it), `crown_profile` [[height above the ground, radius], ...] (the crown's radius by height; the build keeps the crown inside it, else the ellipsoid of radius, height and the crown fractions), `crown_shape` (round, conical, columnar, spreading: conical and columnar crowns grow in whorls up the trunk). Every crown is leaves in clusters at branch tips |
| `hedge` | `astra vegetation` writes them: leaves around a solid core, each leaf on the built surface under it. `outline_xy` [[x, y], ...] (the hedge from above) and `height`; or `line_xy` [[x, y], ...] (its middle), `depth_m` (its width across) and `height` or `heights` (one per point), optional `bottoms` (per point, where its leaves start: a hedge seen only above a fence or wall hangs over it). `top` `clipped` (flat, small dense leaves; default) or `loose`; `color` [r, g, b] (linear, the mid leaf) and optional `shades` {`light`, `dark`}; optional `leaf_m` [length, width]. `location`: any point of its base |
| `shrub` | a free-standing bush, leaves around a lumpy core from the ground up: `radius`, `height`, optional `crown_profile` [[height above the ground, radius], ...] from the bottom up; `color`, `shades`, `leaf_m` as a hedge. `location`: its centre on the ground |
| `grass` | tufts of blades over an area on the built ground (the ground labels' green stays under them): `outline_xy` [[x, y], ...], `height` (the blades', 0.02-1.5 m), optional `density` (tufts per m2, default 40), `color`, `shades` |
| (refit) | a hedge or shrub the audit's vegetation check flags (too big against the photos' masks, or on the road or a paved sidewalk) is re-measured from its own LiDAR with `astra vegetation --refit <id> --spec <street spec> --out <file>` and the shape the photos show: `--as hedge` or `--as shrub`, `--raise` (its leaves start where they are seen, over a fence or wall), `--keep-off sidewalk` (no low leaves on the paving; the object moves back until its ground part is off it). The file's object replaces the old one (same id) |
| `bike_dock` | `dimensions` [l, w, h] |
| `signal`, `parking_sign`, `hydrant`, `mailbox`, `cone`, `bin`, `kiosk`, `alarm` | none |

With the feature `cone_types`, a `cone` may carry `type`: `cone`, `post` (a tall channelizer: a slim post on a
rubber base) or `drum` (a barrel); without it the build takes the type its annotated box gives (1.1 m or taller: post;
0.5 m or wider and lower: drum; else cone), else its height. `astra cones` lists each cone's type with crops of the photos;
`specs check` warns when a `type` disagrees with its box.

An annotated cone or barrier keeps its `annotation_instance` (the instance token; a composite that stands for one or
more of them carries it too, one token or a list). Annotated cones and barriers you leave out go under the street spec's
`excluded` (`{instance_token, reason}`); `specs check` lists the ones neither placed nor excluded.

Keep `source_candidate` (the street-candidates id) and `point_count` when an object comes from a LiDAR candidate. The
generator puts every object on the modelled support surface under it (no separate support step): an object where you
modelled no road, sidewalk, plaza, ground or rear road stays unsupported. `astra specs check` reports such objects, and
annotated vehicle positions or ego positions outside the modelled street (2 m margin), as errors.

`ground` (for `astra ground-mesh`): `domain_s` [s0, s1], `domain_t` [t0, t1]; optional `cell_m` (1.0), `lidar_radius_m` (1.8),
`percentile` (40), `min_returns` (12), `fallback_below_plane_m` (0.02), `clip_below_support_m` (0.025);
`road_plane_regions`: `{s: [s0, s1], beyond_curb: left | right}` or `{s, t}` areas that follow the road plane;
`local_planes`: `{id, center_xy, inner_radius_m, outer_radius_m}` (plane fitted from the LiDAR, or give `coeff`);
`access_crossings` as above; `extensions`: `{s, t}` blocks at road-plane height beyond the domain.

## Rear road: `derived/static/rear_road_vNNN.json`

The road behind the first camera position (s < 0), bent towards a line fitted in the back camera, plus a gateway truss.

| Field | Meaning |
|---|---|
| `fit` | `{line_t_intercept_m, line_t_slope, camera, index, observed_pixels, observed_world_st}`: centre line t(s) for s < 0, fitted to points traced in that image |
| `implementation` | `{current_bridge_centerline_t_m, rear_extent_s_min_m}`: the street's centre line at s = 0, and how far back to model |
| `samples` | per station `{s_m, slab_t_min_m, slab_t_max_m, confidence, source}`: the rear slab's edges |
| `truss` | `{id, station_s_m, left_t_m, right_t_m, top_z_m, top_band_height_m, assumed_longitudinal_depth_m, post_width_m, cross_beam_width_m, diagonal_width_m, lattice_bays, steel_color, evidence}` |
| `final_collision_audit` | `{scope, tested_buildings, overlapping_buildings, road_s_extent, inventory}`: what you checked the rear road against |
