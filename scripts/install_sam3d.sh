#!/usr/bin/env bash
# SAM 3D Objects in its own conda env, as its doc/setup.md at the pinned commit, with the fixes that doc needs today:
#   - no pypi.ngc.nvidia.com index (it no longer exists; everything it served is on pypi.org)
#   - config/sam3d_constraints.txt for every pip step (pipdeptree 3.x makes pip fail with ResolutionTooDeep)
#   - the pip config files nvidia-pyindex (a SAM 3D requirement) writes are undone afterwards: they send every later
#     pip on the machine to the dead NGC index and turn its cache off
#
#   scripts/install_sam3d.sh SAM3D_REPO ENV_PREFIX [--checkpoints]
#
# SAM3D_REPO   where to clone facebookresearch/sam-3d-objects (kept if already there, checked out at the pinned commit)
# ENV_PREFIX   the conda env to create (machine config's sam3d_env); an existing env is reused (pip steps run again)
# --checkpoints  also download the weights into SAM3D_REPO/checkpoints/hf (gated: hf auth login first; ~13 GB)
# Uses mamba if on PATH, else conda (or $CONDA_EXE). Takes ~45 min: pytorch3d and gsplat compile from source.
set -euo pipefail
COMMIT=f91db41
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
[ $# -ge 2 ] || { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
REPO="$(readlink -m "$1")"; ENV="$(readlink -m "$2")"; CKPT="${3:-}"
[ -z "$CKPT" ] || [ "$CKPT" = --checkpoints ] || { echo "unknown option $CKPT" >&2; exit 2; }
CONDA="$(command -v mamba || command -v conda || echo "${CONDA_EXE:-}")"
[ -n "$CONDA" ] || { echo "install_sam3d: neither mamba nor conda found" >&2; exit 2; }
step() { echo; echo "== install_sam3d: $*"; }

step "SAM 3D repo at $REPO ($COMMIT)"
[ -d "$REPO/.git" ] || git clone https://github.com/facebookresearch/sam-3d-objects.git "$REPO"
git -C "$REPO" checkout -q "$COMMIT"

step "conda env $ENV"
[ -x "$ENV/bin/python" ] || "$CONDA" env create -y -p "$ENV" -f "$REPO/environments/default.yml"
PIP=("$ENV/bin/python" -m pip)

# pip config files nvidia-pyindex may write: remember which exist now, to undo only its changes
CONFS=("$HOME/.pip/pip.conf" "$HOME/.config/pip/pip.conf" "$ENV/pip.conf")
SAVE="$(mktemp -d)"; trap 'rm -rf "$SAVE"' EXIT
for i in "${!CONFS[@]}"; do [ ! -f "${CONFS[$i]}" ] || cp -p "${CONFS[$i]}" "$SAVE/$i"; done

export PIP_CONSTRAINT="$ROOT/config/sam3d_constraints.txt"
export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu121"
cd "$REPO"
step "pip: .[dev]";  "${PIP[@]}" install -e '.[dev]'
step "pip: .[p3d]";  "${PIP[@]}" install -e '.[p3d]'   # pytorch3d needs torch installed first (their 2-step approach)
step "pip: .[inference]"
PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html" "${PIP[@]}" install -e '.[inference]'
step "hydra patch"; PATH="$ENV/bin:$PATH" ./patching/hydra

step "undo nvidia-pyindex's pip config"
for i in "${!CONFS[@]}"; do
  f="${CONFS[$i]}"
  if [ -f "$SAVE/$i" ]; then
    cmp -s "$SAVE/$i" "$f" || { cp -p "$SAVE/$i" "$f"; echo "restored $f"; }
  elif [ -f "$f" ] && grep -q 'NVIDIA PyIndex' "$f"; then
    rm "$f"; echo "removed $f"
    [ "$f" = "$ENV/pip.conf" ] || rmdir --ignore-fail-on-non-empty "$(dirname "$f")"
  fi
done

if [ -n "$CKPT" ]; then
  step "checkpoints into $REPO/checkpoints/hf"
  if [ -f checkpoints/hf/pipeline.yaml ]; then echo "already there"
  else
    "$ENV/bin/hf" download --repo-type model --local-dir checkpoints/hf-download --max-workers 1 facebook/sam-3d-objects
    mv checkpoints/hf-download/checkpoints checkpoints/hf && rm -rf checkpoints/hf-download
  fi
fi

step "check"
"$ENV/bin/python" -c "import torch, pytorch3d, kaolin, gsplat; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "done. machine config: \"sam3d_env\": \"$ENV\", \"sam3d_repo\": \"$REPO\", \"sam3d_checkpoints\": \"$REPO/checkpoints/hf\""
