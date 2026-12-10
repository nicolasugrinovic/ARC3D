---
name: astra-lead
description: The lead agent's steps in an Astra scene reconstruction (the agent the user started): project setup, ingest, the shared boundaries, the sub-agents and their briefs, the recipe and the build. Read it first.
---

# The lead: setup, ingest, sub-agents, build

## 3. Project setup (first)

From your working folder (the folder this `AGENTS.md` is in), run `astra setup --dataset <the data folder the user gave you>`.
It creates the project on the HDD, `{{projects_root}}/<project name>/<scene id>_<YYYYMMDD>`
(project name = your working folder's name, scene id = `scene-0103` → `scene_0103`, today's date), with a symlink of
the same name in your working folder, the `data/` link to the dataset (checked), the folders `scripts/`, `derived/`,
`logs/`, `outputs/`, `checkpoints/`, `runtime/`, `cache/`, and the first rows of `logs/main_logs.txt` (layout and
data-link target), plus `astra_project.json`. Do not create this layout by hand: every other toolkit command refuses a
project that `astra setup` did not make. Then start `logs/reasoning_log.txt` with your plan.
You may create any folders you need inside the project.

If your working folder already links a project that `astra setup` made in an earlier session, continue in it: do not run
`astra setup` again. Read its `logs/reasoning_log.txt` and `logs/main_logs.txt` first to see what was done (which
spec versions passed `astra specs check`, what was built and audited), then carry on from there.

## 4. The pipeline: steps 1 to 3

1. **Ingest.** `astra ingest --dataset <project>/data --out <project>`. Writes the world frame and fitted ground
   (`derived/geometry/world_v001.json`: local metres = nuScenes global minus `origin_global`, Z up, street axis from the
   ego path), the fused static LiDAR (`static_fused_v001.npz`), the exact cameras (`derived/cameras/camera_specs_v001.json`),
   the render schedule and the input identity. Build on these; never recompute fusion, the world frame or the cameras.
2. **Specs** (your judgement work). From the LiDAR, the images and the annotations, write the scene description into
   `derived/`, in three parts: buildings; vehicles and bicycles; street objects, ground, road and paint. Every value
   carries its evidence and confidence (section 6). Each part's steps are in its skill: `astra-buildings`,
   `astra-vehicles`, `astra-street`; a sub-agent that writes a part reads its skill first, so name the skill in its brief.
<!-- slot:lead -->
3. **Build.** Write a recipe (`derived/recipe_vNNN.json`, format in `docs/spec_formats.md`) naming your current specs,
   check it with `astra specs check --run <project> --recipe derived/recipe_vNNN.json`, then
   `astra build --run <project> --recipe derived/recipe_vNNN.json --version vNNN`. It builds the scene from a
   factory-empty Blender, saves `outputs/<scene id>_vNNN.blend` and the GLB, and runs the camera gate (< 0.1 px).

Then audit, fix and preview (skill `astra-fix`), and once the scene is right, render and deliver (skill `astra-delivery`).
