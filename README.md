# ARC3D: Agentic Reconstruction of Complete and Decomposable 3D Environments

<p align="center">
  <a href="https://nicolasugrinovic.github.io/">Nicolás Ugrinovic</a>&emsp;
  <a href="https://shirleymaxx.github.io/">Xiaoxuan Ma</a>&emsp;
  <a href="https://sites.google.com/view/takaaki-shiratori/home">Takaaki Shiratori</a>&emsp;
  <a href="https://kriskitani.github.io/">Kris Kitani</a>
</p>

<p align="center">
  Carnegie Mellon University
</p>

<p align="center"><a href="https://arxiv.org/abs/2612.02599"><img src="https://img.shields.io/badge/arXiv-ARC3D-d55c5c?logo=arxiv&style=flat" alt="arXiv"></a> &nbsp;<a href="https://nicolasugrinovic.github.io/ARC3D/"><img src="https://img.shields.io/badge/Project-Page-6bbf59?logo=googlechrome&style=flat" alt="Project Page"></a></p>

<h3 align="center">
  ⚡️ TL;DR: We design a harness that drives an LLM agent to reconstruct driving scenes from multi-view video and LiDAR as complete 3D environments, decomposed into separate objects.
</h3>
<p align="center">
  <img src="assets/teaser.gif" alt="ARC3D teaser" width="100%">
</p>

ARC3D runs a coding agent (Codex) that reconstructs a driving scene from its camera photos and LiDAR as a Blender
scene: the street, the buildings, the vehicles and the street furniture, each a separate object. The agent works from
a guide and skills, and calls a toolkit that measures the scene from the images and the LiDAR, builds it in Blender,
audits it, renders it and packages the delivery.

This repository holds:
- **`agent/`:** the agent's guide (`ASTRA_CORE.md`) and skills, written into a fresh workspace for every run.
- **`toolkit/` and `bin/astra`:** the commands the agent calls (measure, build, audit, render, deliver).
- **`harness/`:** the launcher, which runs Codex inside a bubblewrap sandbox (and with `--rig` then renders the rig's
  other cameras).
- **`harness/scene_inputs/`:** the scene pre-processing: SAM 3 masks, the best views and one SAM 3D Objects asset
  per object, made before the agent starts.

## Requirements

- **Linux with NVIDIA GPUs.** Tested on RTX A6000 (48 GB); the scene pre-processing uses up to 3 GPUs
  and was tested in an environment with CUDA 12.4 (PyTorch 2.4.0; step 3 of "Install" creates it).
- **bubblewrap** (`sudo apt install bubblewrap`): the sandbox the agent runs in. On Ubuntu 24.04 and later, also allow
  it user namespaces, else every trial ends at once with `bwrap: setting up uid map: Permission denied`: put this
  AppArmor profile in `/etc/apparmor.d/bwrap`, then `sudo apparmor_parser -r /etc/apparmor.d/bwrap`
  (`bwrap --ro-bind / / --unshare-user true; echo $?` must print 0):
  ```
  abi <abi/4.0>,
  include <tunables/global>
  profile bwrap /usr/bin/bwrap flags=(unconfined) {
    userns,
  }
  ```
- **conda with mamba**, for three environments. Without one, install Miniforge (it has both), on the large disk:
  ```bash
  curl -LO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash Miniforge3-Linux-x86_64.sh -b -p <work_root>/miniforge3
  eval "$(<work_root>/miniforge3/bin/conda shell.bash hook)"   # in every new shell (or: conda init)
  ```
- **A ChatGPT account for Codex.** API keys are not used: the launcher removes them from Codex's environment. The
  paper's runs used Codex 0.164.0-alpha.11.1, the model `gpt-6-astra` and the reasoning effort `ultra` (the defaults,
  in `config/agent_trials.json`).
- **Hugging Face access** to the gated SAM 3 (`facebook/sam3`) and SAM 3D Objects (`facebook/sam-3d-objects`)
  weights.

## Install

**One option: install with a coding agent.** Give it this README and ask: "Install ARC3D following its README.
Ask me for the three folders (datasets_root, work_root, envs_root), write config/machine.json and run install steps
2 to 8; at step 8 only the `scenes` check may fail. Then follow 'Download the evaluation scenes' (the scene's inputs
can wait for the first run) and run the preflight check again. Stop to ask me at any step that needs me (the Hugging
Face and Codex logins, sudo for bubblewrap) or fails. Finish when the preflight check prints READY."

Otherwise, follow the steps below. Choose three folders; everything else goes in its default place under them:
- **`<datasets_root>`:** the scenes' data (see "Prepare a scene").
- **`<work_root>`:** a large disk for ARC3D's own files: Blender, Codex, SAM 3D's code and weights (~15 GB), the model
  caches, the scene inputs and the trials' projects (a few GB each).
- **`<envs_root>`:** the three conda environments (~30 GB). Keep conda's package cache and pip's cache on a large
  disk too: `conda config --add pkgs_dirs <dir>` and `export PIP_CACHE_DIR=<dir>`.

Get the code first; every command in this README runs from the repository's root:
```bash
git clone https://github.com/nicolasugrinovic/ARC3D.git
cd ARC3D
```

The whole install takes about 1h15: ~10 min for the two ARC3D environments, ~45 min for SAM 3D's, ~15 min of
downloads (Blender, Codex, the weights: SAM 3 3.4 GB, SAM 3D 13 GB).

1. **The machine config:** copy the example and fill in the three folders:
   ```bash
   cp config/machine.example.json config/machine.json   # then edit its datasets_root, work_root, envs_root
   ```
   The other paths follow from them (`toolkit/machine.py`), as the steps below install them:
   ```
   <work_root>/blender-5.2.1-linux-x64/blender      <work_root>/cache/huggingface, cache/torch
   <work_root>/codex/0.164.0-alpha.11.1/codex       <work_root>/inputs, projects, workspaces
   <work_root>/sam-3d-objects/checkpoints/hf        <envs_root>/arc3d_env, scene_inputs, sam3d-objects
   ```
   To use something installed elsewhere, set its key in `config/machine.json` (for example `"blender"`); the keys are
   listed in `toolkit/machine.py`.
2. **The toolkit's environment:**
   ```bash
   mamba env create -p <envs_root>/arc3d_env -f environment.yml
   ```
3. **The scene pre-processing's environment** (SAM 3, PyTorch 2.4 with CUDA 12.4):
   ```bash
   mamba env create -p <envs_root>/scene_inputs -f environment_scene_inputs.yml
   ```
4. **Hugging Face login and SAM 3's weights**, into the model cache under `<work_root>`:
   ```bash
   export HF_HOME=<work_root>/cache/huggingface
   <envs_root>/scene_inputs/bin/hf auth login
   <envs_root>/scene_inputs/bin/python -c "from huggingface_hub import hf_hub_download; hf_hub_download('facebook/sam3', 'sam3.pt')"
   ```
5. **SAM 3D Objects**, in its own environment, with its weights (same shell: `HF_HOME` set). The script clones
   [facebookresearch/sam-3d-objects](https://github.com/facebookresearch/sam-3d-objects) at commit `f91db41` and
   follows its `doc/setup.md`, with the version pins it needs today (`config/sam3d_constraints.txt`); about 45 min,
   pytorch3d and gsplat compile from source:
   ```bash
   scripts/install_sam3d.sh <work_root>/sam-3d-objects <envs_root>/sam3d-objects --checkpoints
   ```
6. **Blender 5.2.1:**
   ```bash
   curl -L https://download.blender.org/release/Blender5.2/blender-5.2.1-linux-x64.tar.xz | tar -xJ -C <work_root>
   ```
7. **Codex:** the paper's version from its GitHub release (the `codex` binary and the `codex-code-mode-host` it
   needs beside it), then log in with your ChatGPT account. The launcher copies the login into each run's sandbox.
   ```bash
   scripts/install_codex.sh <work_root>/codex
   <work_root>/codex/0.164.0-alpha.11.1/codex login
   ```
8. **The preflight check:** everything a trial needs (the config, bubblewrap, the GPUs, Blender, Codex and its login,
   the three environments, the weights, the scenes' data), in about a minute. Each failed check says what to do;
   `READY` at the end means a trial can run. Until one of the paper's scenes has its data, the `scenes` check fails
   and the end says `NOT READY`: if that is the only failure, the install is complete; do "Prepare a scene" below, then
   run the check again:
   ```bash
   <envs_root>/arc3d_env/bin/python -m toolkit.preflight
   ```

Harmless messages along the way (nothing to fix):
- `hf auth login`: "Cannot authenticate through git-credential" (only downloads are needed).
- SAM 3D's `.[inference]` step: "hf-gradio 0.4.1 requires gradio-client>=2.0, but you have 1.13.3" (unused by
  inference).
- `import sam3d_objects` alone fails with `No module named 'sam3d_objects.init'`: SAM 3D is imported with
  `LIDRA_SKIP_INIT=true`, as the toolkit does; the preflight check tests it that way.
- `ss_encoder.safetensors` is 0 bytes: so it is upstream too.

## Prepare a scene

### Download the evaluation scenes

The processed nuScenes and KITTI-360 scenes of the paper's evaluation are on Hugging Face, in
[`ugrino/arc3d-scenes`](https://huggingface.co/datasets/ugrino/arc3d-scenes) (323 MB; non-commercial use only, each
pack under its dataset's license). With them the full nuScenes release is not needed:

```bash
PY=<envs_root>/arc3d_env/bin/python
export HF_HOME=<work_root>/cache/huggingface
<envs_root>/scene_inputs/bin/hf download ugrino/arc3d-scenes --repo-type dataset --local-dir <datasets_root>/arc3d_scene_packs
(cd <datasets_root>/arc3d_scene_packs && sha256sum -c SHA256SUMS)
tar -xzf <datasets_root>/arc3d_scene_packs/arc3d_nuscenes_3scenes.tar.gz -C <datasets_root>
tar -xzf <datasets_root>/arc3d_scene_packs/arc3d_kitti360_3scenes.tar.gz -C <datasets_root>
# nuScenes: the agent's data, the three front cameras only
for s in scene-0103 scene-0076 scene-0230; do
  $PY harness/scene_data.py --scene $s \
      --cameras CAM_FRONT_LEFT CAM_FRONT CAM_FRONT_RIGHT --out <datasets_root>/nuscenes/front_cameras
done
```

The KITTI-360 scenes are used as they are. The SS3DM scenes are not in the download yet: their license (CC BY-NC-ND 4.0)
does not allow sharing converted data without its authors' permission.

### Any nuScenes scene

The agent reads a scene in nuScenes format. Any nuScenes scene is prepared the same way (the paper's are `scene-0103`,
`scene-0076` and `scene-0230`), from the nuScenes trainval release in `<datasets_root>/nuscenes/trainval` (if you already have a
scene's cut-down folder in `<datasets_root>/nuscenes/minimal_for_astra/<scene>`, the first command's output, skip it:
the full trainval release is then not needed):

```bash
PY=<envs_root>/arc3d_env/bin/python
# the whole rig (only for --rig: its other cameras rendered after the run, never shown to the agent)
$PY harness/scene_data.py --scene scene-0103
# the agent's data: the three front cameras only
$PY harness/scene_data.py --scene scene-0103 --cameras CAM_FRONT_LEFT CAM_FRONT CAM_FRONT_RIGHT \
    --out <datasets_root>/nuscenes/front_cameras
```

### The scene's inputs

For any scene, downloaded or prepared as above: its inputs (SAM 3 masks, selected views, SAM 3D assets), written to the
machine config's `inputs_root`. About 30 minutes on 3 GPUs; the launcher also runs this step itself when a scene's inputs are missing.

```bash
<envs_root>/scene_inputs/bin/python harness/scene_inputs/run.py --dataset <datasets_root>/nuscenes/front_cameras/scene-0103
```

KITTI-360 and SS3DM: the pre-processing and the launcher support them, but the scripts that convert their scenes to
this format are not yet in this repository.

## Run the agent

```bash
# what would run: the command, the paths and the sandbox's mounts
$PY harness/agent_trial.py --scene scene-0103_front --sandbox --dry-run
# the run
$PY harness/agent_trial.py --scene scene-0103_front --sandbox
# any other scene, by its data folder (absolute, or relative to datasets_root)
$PY harness/agent_trial.py --scene nuscenes/front_cameras/<scene> --sandbox
```

Run the preflight check first (Install, step 8). `--scene` takes one of the paper's scenes listed in
`config/agent_trials.json` (the preflight check says which have their data), or any data folder prepared as above.
A data folder runs without `--rig`. A scene's inputs are made before the agent when they are missing, on at most 3
GPUs (`--inputs-gpus N` to change it; with `--gpus`, only on those GPUs). `--model` and `--effort` change the model and the reasoning effort. `--rig` also
renders, after the agent, the cameras the agent had no photos of (nuScenes' three back cameras) from the delivered
model, with a video each (`rig/` in the records; off by default). Two switches change the look:
- **`--with photo_ground`:** colours the road, sidewalks and median from the input photos (cars, people and shadows
  left out). Off by default: the ground is an asphalt texture in the colour measured from the photos.
- **`--without sky_hdri`:** a sky painted from the photos' measured colours instead of the sky taken from the input
  videos (on by default).

If Codex cannot start or cannot run its tools, the launcher stops the trial within seconds and exits 1 with the
reason (also in `record.json`, `agent_error`), instead of waiting for its time limit.

Expect about 55-70M tokens and 70-85 minutes per nuScenes scene with the default model and effort, and about 40-45M
tokens and 50-60 minutes per KITTI-360 clip.

Each run is named `arc3d_trial_<NNN>` and writes three folders, under the machine config's roots:
- **The project** (`projects_root`): the delivered `.blend` and `.glb` (earlier versions are removed at delivery),
  the frames and a video per camera with photos, the three front cameras on nuScenes (`outputs/`), the agent's specs
  and evidence (`derived/`).
- **The workspace** (`workspaces_root`): the guide and skills the agent read.
- **The records** (`trials_root`): the prompt, the Codex transcript, the tokens and time (`record.json`); with
  `--rig`, also every other camera of the scene rendered from the delivered model, with its video (`rig/`).

## TODO

- [ ] Evaluation code
- [ ] Support for Claude (Claude Code as the agent)

## Third-party code, models and data

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The models and datasets are not included; each has its own
license.

## Citation

```bibtex
@article{ugrinovic2026arc3d,
  title   = {ARC3D: Agentic Reconstruction of Complete and Decomposable 3D Environments},
  author  = {Ugrinovic, Nicol\'{a}s and Ma, Xiaoxuan and Shiratori, Takaaki and Kitani, Kris},
  journal = {arXiv preprint arXiv:2612.02599},
  year    = {2026}
}
```

## License

This project is released under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [LICENSE](LICENSE) for details.

Non-commercial use only. For commercial licensing, please contact the [author](mailto:nugrinov@andrew.cmu.edu). Please note that it also relies on external libraries, which may be subject to their own licenses and terms of use.
