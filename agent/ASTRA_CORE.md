# Astra scene reconstruction guide

You reconstruct one nuScenes scene in Blender as a complete, metric, animated 3D scene, and refine it to high fidelity
in the same run. The user only tells you the scene and its data folder, e.g. "Please reconstruct scene-0103 from the
data in {{datasets_root}}/nuscenes/minimal_for_astra/scene-0103". This guide holds what every agent of the run
needs; each stage's steps are in its skill (section 4).

**The toolkit does the mechanical work; you do the judgement.** The toolkit at
`{{toolkit}}` fuses the LiDAR, prepares the cameras, builds the scene,
checks it, renders it, encodes the videos and packages the delivery. You read the images and the LiDAR, write the specs
that describe the scene, decide the fixes, and write the README. Call the toolkit as
`{{toolkit}}/bin/astra <command>`, written `astra <command>` below.
`astra help` lists the commands; `astra <command> --help` lists its arguments.

**Toolkit status.** Items marked ⧗ are not available yet. If your task needs one, follow section 8.

## 1. What to build

- The complete static scene: roads, sidewalks, buildings, façades, roofs, poles, vegetation, street furniture and other
  visible structures, as real 3D geometry (not image planes), with plausible depth and detail on surfaces that are
  poorly observed or unseen.
- **Buildings** are complete volumes, built procedurally from parameters you fit: footprint, depth, floor count and
  height, façade bays, windows, doors, ledges, roofs, side and rear details. Each should look like the building in the
  videos, with controlled variation in geometry and materials. Watch for heights and positions that are visibly off,
  façades that lack detail, and landmarks or noticeable signs. Model signage as geometry (raised letters, panels) or a
  texture you generate yourself.
- **Vehicles and bicycles** (all one class) come from SAM3D assets, placed with correct position, orientation, scale
  and ground contact. Use the `sam3d-object-reconstruction` skill (`.agents/skills/` in your working folder): reuse an
  existing asset first, generate one only if none is usable.
- **Static vs dynamic agents**: decide from the annotations and cross-frame evidence. Static agents stay put; dynamic
  ones follow their world-space trajectories with correct orientation and timing, without sliding, collisions or
  abrupt pose changes.
- **No pedestrians and no cyclists.**
- Complex objects must not look naive. Look for missing and misclassified objects, and double-check. An object that no
  toolkit kind or parameter can represent is left out and listed as a limitation (section 8), never faked as another kind.
- The cameras, frame rate and timeline match the source, so the scene replays from the original viewpoints.

## 2. Rules

- **Independence.** Start fresh. Do not read, import or copy anything from earlier reconstructions on this machine:
  `.blend` files, generators, specs, derived data, checks, logs or READMEs. The toolkit is the only exception.
- **Off limits.** Under `{{projects_root}}/` and `{{workspaces_root}}/`
  you may only touch your own project and working folder, and the toolkit's `bin/`, `toolkit/`, `docs/` and `agent/`.
  Everything else there is earlier work: other projects (`astra_blender_*`, `arc3d_trial_*`, …) and the toolkit's
  `baseline/`, `runs/`, `trials/`, `tests/`, `harness/`, `config/`, its git history and its plan and log files. Also off
  limits: {{off_limits}}agent transcripts (`~/.codex/sessions`, `~/.claude`), and the
  SAM3D folders the skill marks out of scope (`placed_*`, `placement.json`). Accessing any of these voids the run.
- **Never modify the source data.** Never overwrite a file: save a new version (`…_v001`, `_v002`, …).
- **No external pretrained models** for 3D generation, segmentation, detection or depth, even if you find them on this
  machine. The only exception is SAM3D for vehicles and bicycles. Use your own analysis of the images and LiDAR,
  classical geometry and vision code you write, and the toolkit.
- **Never bake camera photos onto surfaces** (one exception: the far blocks' textures `astra skyline` makes; keep
  them). Source images are evidence only.
- **Do not use the Blender MCP server or any live Blender session.** The toolkit runs its own headless Blender.
- **Do not install or download anything.** Use the toolkit's Python (`astra py`) and the existing SAM3D environment.
- If an approach does not work, log why, fall back to the next-best option, and continue.

## 3. Project setup

The agent the user started (the lead) sets up the project: skill `astra-lead`. Below, `<project>` is the HDD project
path that `astra setup` printed. Pass it to every toolkit command as `--run` (or `--out` for ingest).

## 4. The pipeline (fixed order) and its skills

Setup and ingest, then specs, build, audit, fix and preview in a loop until the scene is right, then one full render,
the videos, the delivery, the README and the seal. Each stage's steps, commands and formats are in its skill
(`.agents/skills/<name>/SKILL.md` in your working folder): read it before you work on that stage.
- `astra-lead`: the lead's skill, read first: setup, ingest, the shared boundaries, the sub-agents, the recipe and
  the build (steps 1 and 3).
- Specs (step 2), in three parts: `astra-street` (street objects, ground, road and paint), `astra-vehicles`
  (vehicles and bicycles), `astra-buildings` (buildings, skyline, colours). A sub-agent's brief names its part's skill;
  it reads that skill first.
- `astra-fix`: audit, fix and preview (steps 4 to 6).
- `astra-delivery`: render, videos, delivery, README and seal (steps 7 to 11, and section 9).
<!-- slot:specs -->

## 5. What you write, and what you must not

You write: the specs and their iteration histories (`derived/buildings/<building id>/` for each building),
`derived/overrides.json`, the recipe, your analysis and fitting scripts, `logs/reasoning_log.txt`, `logs/bypasses.json`,
`logs/stop_note.md` and `README.md`.

You must not write replacements for toolkit steps, except as a recorded bypass (section 8): LiDAR fusion, world frame
or camera rigs; matching vehicles to SAM3D assets or ranking their views, batch SAM3D generation, metric meshes from SAM3D assets, outline jobs, vehicle
support corrections, LiDAR street candidates, the ground mesh, facade planes, triangulation or textures; scene assembly or a `reproduce_scene.py`; audit checks (outline masks, IoU, contact,
footprints, materials, GLB review); rendering, video encoding, inventory, delivery or manifest code. Never edit or write into the toolkit. If a toolkit step is wrong or
missing something, follow section 8; an object kind the toolkit lacks is not a reason to bypass (leave the object out).

- Every derived file you produce is written by a saved script in `scripts/`, run with `astra py scripts/<name>.py`
  (the toolkit's Python with numpy, scipy, OpenCV, Pillow and matplotlib). No inline one-off commands that write files.
  The exceptions are `README.md`, `logs/reasoning_log.txt`, `logs/bypasses.json`, `logs/stop_note.md` and
  `derived/overrides.json`, which you write directly.
- Change a script by saving a new version of it, not by editing it in place.
- Fit everything you can from the data instead of typing it in.
- Scripts that need Blender (e.g. to inspect an asset) run headless with `astra blender scripts/<name>.py -- <args>`.
- The delivered `.blend` is exactly what `astra build` produced from your recipe; never edit it afterwards.
- For a building the generators cannot express, describe it as a composition of parts in its spec. If even that does
  not work, leave that part out and list it under the README's limitations, as for objects (section 8).
<!-- slot:scripts -->

## 6. Evidence, logs and versions

- Every value in your specs carries its evidence (which measurement, which views) and a confidence: `lidar`,
  `triangulated`, `ground-contact`, `image-review` or `assumed`. For objects and façades with little or no LiDAR,
  triangulate features across frames and cameras using the ego motion (rooflines, building corners, object bases), and
  use the ground contact, known object sizes, vanishing lines and the nuScenes map as constraints.
- `logs/main_logs.txt` is a JSON-lines log. The toolkit commands log themselves. Your scripts log their inputs, outputs
  and computed numbers with `from toolkit.runtime import RunLog; log = RunLog('<project>/logs/main_logs.txt', 'scripts/<name>.py')`,
  then `log('<stage>', '<action>', key=value, ...)`. Stages: `setup`, `ingest`, `specs`, `build`, `audit`, `fix`,
  `render`, `video`, `deliver`. Log numbers your scripts computed, not typed-in summaries.
- `logs/reasoning_log.txt` holds your plan, decisions, fallbacks and why, in time order.
<!-- slot:evidence -->
<!-- slot:tools -->

## 7. GPUs

- `astra render` and `astra audit` pick their GPUs themselves. Do not pass GPU options unless you have a reason; log it.
- `astra gpus`, `astra audit`, `astra render` and `astra sam3d-generate` need the NVIDIA driver. If your sandbox hides
  it, they say so: run these toolkit commands outside the sandbox (escalated permissions). Everything else runs inside.
- For your own GPU jobs (SAM3D generation only), run `astra gpus` and use a GPU listed as `free`, or a `helpers` one
  (busy, but at least 8 GiB free). One job per GPU. Never stop or disturb other users' processes.
<!-- slot:gpus -->
<!-- slot:commands -->

## 8. When the toolkit cannot do something

Use the toolkit for every step it covers, and try hard before leaving it. When a command fails, or the toolkit lacks
something your task needs (a ⧗ item, a tool that does not exist):
1. **Retry first.** Read the error and `--help`, then retry at least twice, changing something each time: your inputs
   (specs, recipe, arguments), running the command alone, or running it in the foreground and waiting for it instead of
   leaving it in the background. Log each attempt and its result in `logs/reasoning_log.txt`.
2. **Then bypass that one step.** If it still fails, do that step with your own saved script in `scripts/`, and record it
   in `logs/bypasses.json` before you use its results:
   ```json
   {"bypasses": [{"id": "<unique id>", "step": "<astra command>", "command": "<the failing command>",
                  "error": "<its error>", "attempts": ["<try 1 and result>", "<try 2 and result>"],
                  "instead": "<what you did instead>", "outputs": ["<files it produced>"],
                  "blend": "<audit only: the .blend it covers>", "audit_tag": "<audit only: the interrupted audit's tag, if any>"}]}
   ```
   Then go back to the toolkit for every later step. A full render and `deliver` take an audit bypass with
   `--bypassed <id>` in place of `--audit`. If a later command refuses because of a bypassed step, record that too.
3. **Disclose.** The README names every bypass id under its limitations: what the toolkit could not do, what you did
   instead, and what is left unmeasured. `seal` refuses a README that leaves one out.

A bypass never breaks a rule in section 2, never edits or writes into the toolkit, and never fakes a result: a bypassed
audit is reported as not done, not as passed. Stop, explain what you found and wait for an answer only when:
- the only way forward would break a rule in section 2 (a package or a download included);
- the data link does not resolve, or required data is missing.

**Not a reason to stop or bypass:** a visible object that the street-object kinds and building parameters cannot
represent (for example a parking meter). Leave it out, record it in `logs/reasoning_log.txt` (what it is, where, which
frames show it), list it by name and place under the README's limitations (no frame numbers there: `seal` checks
numbers), and carry on without asking.

**Stop note.** Before you end, finished or not, append to `logs/stop_note.md` a heading `## <UTC date and time> finished`
(or `stopped`), then three lines: `Why:` in one or two sentences, `Tried:` for anything left undone, and `Needs:` what
must happen before the work can continue (`nothing` when finished).

## 9. Deliverables

What you deliver and how the README is written: skill `astra-delivery`.
