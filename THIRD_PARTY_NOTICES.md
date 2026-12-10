# Third-party notices

What in this repository, or what it runs, is not this repository's own, with its origin and license. The models and
datasets are not included: each is downloaded by the user under its own license.

## Code in this repository with another origin

| Part | Origin | Notes |
|---|---|---|
| `harness/scene_inputs/o3d/` | outdoor3D, the first author's research code (commit `d317d1e`) | Adapted: the scene's own cameras instead of nuScenes' six; paths from the machine config. |

`toolkit/sam3d/` calls SAM 3D Objects and contains none of its code. `toolkit/defaults/asphalt_v001.png` is generated
noise, not a photograph or a third-party texture.

## Models (not included)

| Model | Source | License |
|---|---|---|
| SAM 3 | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) (commit `96914d2`), weights `facebook/sam3` on Hugging Face | SAM License |
| SAM 3D Objects | [facebookresearch/sam-3d-objects](https://github.com/facebookresearch/sam-3d-objects) (commit `f91db41`), weights `facebook/sam-3d-objects` on Hugging Face | SAM License; the models it loads in turn (e.g. MoGe for the point map) under their own licenses |

MapAnything, which outdoor3D also runs, is not used here; the port's path names still mention its folders.

## Programs the release runs (not included)

| Program | License |
|---|---|
| [Blender](https://www.blender.org/) 5.2.1: builds, audits and renders the scene | GPL-2.0-or-later |
| [Codex](https://github.com/openai/codex): the agent | Apache-2.0 (the CLI); the model is used through a ChatGPT account under OpenAI's terms |
| [bubblewrap](https://github.com/containers/bubblewrap): the agent's sandbox | LGPL-2.0-or-later |

The Python packages are listed in `environment.yml` and `environment_scene_inputs.yml`, each under its own license
(among them PyTorch, NumPy, SciPy, OpenCV, Pillow, trimesh, the nuScenes devkit and pyquaternion).

## Datasets (not included)

| Dataset | License | In this repository |
|---|---|---|
| [nuScenes](https://www.nuscenes.org/) | nuScenes Terms of Use, CC BY-NC-SA 4.0 (non-commercial) | `harness/scene_data.py` copies a scene out of the user's trainval release; the scene folder keeps the dataset's license file. |
| [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) | CC BY-NC-SA 3.0 | The scene names of the paper's clips; the conversion script is not yet included. |
| SS3DM | CC BY-NC-ND 4.0 (its dataset card) | The scene names of the paper's sequences; the conversion script is not yet included. |
