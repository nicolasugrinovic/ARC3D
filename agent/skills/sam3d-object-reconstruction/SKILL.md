---
name: sam3d-object-reconstruction
description: Get a 3D mesh (GLB) for a vehicle or bicycle in nuScenes scene-0103 — car, truck, bus, trailer, van, construction vehicle, motorcycle, bicycle (all treated as one "vehicle" class). First reuse an existing SAM 3D asset reconstructed for this scene; if none exists or it is unusable, generate one with SAM 3D Objects from a camera frame plus the object's mask. Use only for vehicles and bicycles, never for buildings, poles, trees, pedestrians or cyclists.
---

# SAM 3D assets for vehicles and bicycles (scene-0103)

Use this skill for one job: getting a mesh for a **vehicle or bicycle**. Everything
else in the scene is modelled procedurally. Pedestrians and cyclists are not
reconstructed at all.

**All vehicle labels are synonyms.** `car`, `truck`, `bus`, `trailer`, `van`,
`construction_vehicle`, `motorcycle` and `bicycle` are one class, "vehicle", here. The
segmenter often labelled one physical vehicle several ways (in `CAM_BACK_LEFT` one is both `car_17` and
`truck_00`, a truck and its trailer are both `truck_00` and `trailer_01`), and the
asset folders were named after whichever label won. So:

- a `car_*` asset may be a truck, bus or van, and is the right asset for it;
- never conclude a truck/bus/trailer/motorcycle has no asset because no `truck_*`
  folder exists. Check the inventory, which matches across labels;
- take the true category from the nuScenes annotation, not from the folder name.

**With the astra toolkit** (`{{toolkit}}/bin/astra`), use its commands for
the mechanical parts; this skill explains the data behind them:
- `astra sam3d-frames` matches every vehicle of your spec to the existing assets (as below, asset by asset) and ranks
  its views by visibility;
- `astra sam3d-generate` runs Option 2 for many vehicles at once, one per GPU, and writes a preview of each mesh;
- `astra vehicle-mesh` does the placement fit (scale, orientation, front direction) described at the end.

**SAM3D first.** A procedural body is the last resort, allowed only when (a) no view of the vehicle is usable (too
small, truncated or occluded in every frame) or (b) the matched assets and a new generation are all unusable (a
fragment, the wrong shape). Record which, with its evidence (`fallback` in the spec format). A partly occluded mask is
not a reason to reject an asset: the asset was already generated; pick a cleaner view for the outline instead.

Two ways to get an asset, in this order:

1. **Reuse** an asset that was already generated for this scene (fast, 144 available).
2. **Generate** a new one with SAM 3D from a keyframe image and an object mask
   (minutes per object, needs a GPU).

All paths below are read-only inputs. Never write into `{{inputs_repo}}/`.
Write every output into your own project (`derived/…`), driven by a saved script in
`scripts/`, as the main prompt requires.

## Step 0: inventory (always do this first)

```bash
{{toolkit}}/bin/astra py \
    .agents/skills/sam3d-object-reconstruction/scripts/list_vehicle_assets.py \
    --json <project>/derived/agents/sam3d_inventory.json
```

(`astra py` has the numpy and Pillow it needs; the system `python3` has neither. It runs in a few seconds.)

The command prints and writes two lists:

- **Existing assets.** Per asset: camera, keyframe, LiDAR-matched views, generation
  status, SAM 3D layout IoU, and the `asset.glb` path. The
  JSON also includes `views` (every camera/object where this physical object was
  segmented) and `lidar_centroid_ref_m`.
- **Vehicles labelled differently from their asset**, e.g. `CAM_BACK_RIGHT/truck_01`
  → asset `car_108`. These are matched when their masks overlap a labelled-and-built
  vehicle in the same camera and keyframe (IoU ≥ `--synonym_iou`, default 0.5), and
  followed transitively. **Use the named asset for these; do not generate a new one.**
- **Segmented vehicles with no asset.** At the time of writing there are 7, which make up
  5 physical objects: two truck+trailer pairs (marked `same object as …`; generate
  **one** asset per pair, from the larger or less truncated mask), one far-away bus
  (1472 px, probably too small for SAM 3D), and two motorcycles. These need option 2,
  or a procedural fallback if the mask is too small or truncated.

`--missing_only` prints only the last list. In the JSON, every row has
`class: "vehicle"` plus the original `label`. Segmented rows also have `group` (the
asset ID they belong to) and `group_via` (`cross_view`, `label synonym of …`, or
`same object as …`).

## Option 1: reuse an existing asset

Root: `{{inputs_root}}/03_assets/data_01/scene-0103/assets/`

Each run is `<asset>_<CAMERA>/` (for example `car_42_CAM_FRONT/`). Only the
`car_*` and `bicycle_*` runs are in scope. Together they cover every vehicle category;
the name is just the label that won, see above. The rest (`building_*`, `pole_*`, `tree_*`)
must not be used.

| file | what it is |
|---|---|
| `asset.glb` | **the mesh to import.** In SAM 3D's normalised object space, **not metric** |
| `asset_low10.glb` | decimated copy, for quick previews |
| `asset.ply` | Gaussian splat output; ignore it for Blender |
| `image.png`, `mask.png`, `cutout.png` | the frame and mask the asset was generated from |
| `inspect/turntable.png`, `asset.mp4` | renders of the asset; **look at these** before trusting it |
| `run_info.json` | `camera`, `frame_idx`, source `image`, `mask_source`, mask `quality`, generation status |
| `layout.json` | SAM 3D's pose of the object in the camera (`rotation` quaternion wxyz, `translation`, `scale`) and `iou` |
| `placement.json`, `placed_*/` | out of scope. Do not open, read or import them |

### Asset IDs vs. segmentation IDs

The two ID spaces do not match:

- Asset folders use **cross-view** IDs (`car_42`): one ID per physical object, built
  from its best view across all cameras.
- Segmentation folders use **per-camera** IDs (`CAM_FRONT/car_01`). The same car
  gets a different ID in every camera it appears in.

`list_vehicle_assets.py` resolves this for you, across labels as well: the `views` and
`source_object` fields for an asset, and the `group` field for a segmented object. The underlying
files are `02_cross_view/data_01/scene-0103/associations.json` (groups → per-camera
views, plus a LiDAR centroid in the first-keyframe `LIDAR_TOP` frame) and
`02_cross_view_selected/data_01/scene-0103/selection.json`.

### Matching an asset to a nuScenes annotation

Match by position, not by name. Compare the asset's `lidar_centroid_ref_m`, or your
own LiDAR cluster, with the annotation box centres at `frame_idx`. Then confirm
visually with `cutout.png` against the source image. Record the match and its evidence.

### Accept or reject an existing asset

Open `inspect/turntable.png` and `cutout.png`. Reject the asset and go to option 2
(with a better view or mask) if:

- the mask covers another object or is cut by an occluder;
- the shape is wrong for the class, or is flat or fragmentary;
- `layout.json` `iou` is low (roughly < 0.5) **and** the turntable confirms a bad shape;
- it is a parked-row duplicate whose mask merged two cars;
- the annotation says truck/bus/trailer but the asset is car-sized or car-shaped (a
  merged label can also mean SAM 3D only saw the cab, not the whole truck).

Log the decision and its reason for each asset.

## Segmented images (to look at or to source masks from)

- **One selected view per object (preferred):**
  `{{inputs_root}}/02_segmentation_selected/data_01/scene-0103/<CAMERA>/<object>/`
  holds exactly one `<ttt>_<object>.jpg` (cutout) and `<ttt>_<object>_mask.jpg`, where
  `<ttt>` is the keyframe index. `scores.json` shows why that frame was chosen.
  `<CAMERA>.jpg` is a contact sheet of every object in that camera. Index:
  `selection.json`.
- **All frames per object (raw tracking):**
  `{{inputs_root}}/01_image_seg/data_01/scene-0103/segmentation/<CAMERA>/<object>/`
  holds `<ttt>_<object>.jpg` and `<ttt>_<object>_mask.jpg` for every keyframe the
  object was tracked in. Use these to pick a cleaner or less occluded frame.
  `<CAMERA>/objects.json` maps `frame_idx` to the source image, and
  `object_grids/<CAMERA>/<object>.jpg` shows all of an object's frames at once.

Masks are binary JPEGs at the full 1600×900 frame. Threshold them at 127.

## Option 2: generate with SAM 3D

Entry point: `tools/sam3d/asset_from_mask.py`. It takes **one image and one mask** and
nothing else. SAM 3D runs MoGe on the image internally for depth, then generates the
object.

```bash
CUDA_VISIBLE_DEVICES=<free gpu> python3 \
    {{toolkit}}/toolkit/sam3d/asset_from_mask.py \
    --image <frame.jpg> --mask <mask.png> \
    --out_dir <project>/derived/sam3d/<object>_<CAMERA>
```

- Launch it with the system `python3`, not `astra py` (which points the model caches elsewhere). If that Python can't import `sam3d_objects`, the script
  re-runs itself under `{{sam3d_env}}` (override with
  `--sam3d_python`). Do not activate that env yourself.
- `--mask` must be a binary mask (white = object) drawn on that exact `--image`. Use a
  full frame, not a crop. A JPEG mask is fine; it is thresholded at 127.
- Pick the GPU with `astra gpus` (a `free` one, or a `helpers` one with at least 8 GiB free). Run one object per GPU. One
  object takes about 3–4 min, mostly model loading. Run batches in the background and
  log their output.
- Other flags: `--seed` (default 42) and `--sam3d_config` (checkpoint `pipeline.yaml`,
  found automatically).

Outputs in `--out_dir`:

| file | what it is |
|---|---|
| `asset.glb` | the mesh (vertex colours), in SAM 3D's canonical object frame, **not metric** |
| `layout.json` | the object's pose in the camera: `rotation` (w-first quaternion), `translation` (MoGe units), `scale`, and `iou` (how well the posed asset re-projects onto the mask) |
| `run_info.json` | inputs, seed, outputs, `ok`, and `error` on failure |

There are no turntable renders. To inspect a new asset, render it yourself in Blender.

### Where to get the image and mask

- **A vehicle with no asset (most common).** Run
  `list_vehicle_assets.py --missing_only`; each row gives the `mask` (from
  `02_segmentation_selected`) and the `image` it was drawn on. Pass both as they are.
- **A cleaner frame of the same object.** The raw run
  `01_image_seg/data_01/scene-0103/segmentation/<CAMERA>/<object>/` has
  `<ttt>_<object>_mask.jpg` for every tracked keyframe `<ttt>`. The matching image is
  `frames[<ttt>].image` in `<CAMERA>/objects.json`.
- **A mask you built yourself** (from LiDAR projection or classical vision). Save it at
  the image's resolution and pass it with that image.

### Failure

On failure the script exits non-zero and writes `ok: false` and the `error` to
`run_info.json`. Log it, try a different frame or mask once, and then fall back to a
procedural model of the right class and dimensions, recording `evidence: assumed`.

## Placement in Blender (applies to both options)

- `asset.glb` is **not metric and not in world coordinates**. Re-orient and scale
  it yourself. Fit its bounding box to the nuScenes annotation box (`size` = w, l, h;
  `rotation`; `translation`) or to the LiDAR cluster. Rotate so the vehicle's long axis
  matches the box heading, scale to the box dimensions (uniformly, or per axis with a
  logged reason), and put the lowest point on the fitted ground surface.
- Check the result by reprojecting into the source camera at `frame_idx` and computing
  IoU against the mask. This feeds the per-object IoU check in the main prompt.
- For dynamic agents, reuse one asset along the annotation track (per-keyframe pose,
  interpolated to the timeline). Do not regenerate per frame.
- Record per object: source (`existing:<run dir>` or `generated:<run dir>`), the
  annotation or LiDAR match, the scale and fit residual, the IoU, and the confidence.
