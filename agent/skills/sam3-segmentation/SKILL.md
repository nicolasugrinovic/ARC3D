---
name: sam3-segmentation
description: Masks of anything you can name in the scene's photos (sidewalk, median, traffic sign, ...) from SAM3, an open-vocabulary segmenter, through `astra segment`. Use for objects the LiDAR does not show well. Existing outdoor3D masks are reused; the model runs only for prompts they lack.
---

# SAM3 masks for the scene's photos

outdoor3D already segmented 19 prompts in every camera at the 40 keyframes: building, tree, pole, traffic light, road,
car, truck, bus, trailer, construction vehicle, pedestrian, motorcycle, bicycle, traffic cone, barrier, fence, wall,
house, bus station. For anything else (a sidewalk, a median, a traffic sign, a bollard):

```bash
astra segment --run <project> --prompts sidewalk "traffic sign" [--cameras CAM_FRONT ...] [--frames 0 10 20]
```

It needs a GPU: ask for escalated permissions on the first call. It prints one line per prompt: where the existing
masks are, or how many frames it computed and where (`derived/masks/<prompt>/<CAMERA>/<frame>_<k>.jpg`, one per
instance, `index.json` with the scores). Frames already computed are skipped, so asking again costs nothing. Ask only
the frames you need: about 1 s per frame after 35 s of loading.

Masks are evidence like the photos: say which prompt and frames a value came from. Use short nouns; a prompt that finds
nothing is a fact to record, not a reason to try many wordings.
