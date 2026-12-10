"""SAM3's image model on project photos. Runs under outdoor3D's `extend3d` environment (torch, sam3), started by
`astra segment` (toolkit/segment.py) with one GPU; reads nothing but the photos and writes only the masks.

    python segment_worker.py --run <project> --prompt sidewalk --frames CAM_FRONT/000=samples/CAM_FRONT/....jpg ...

Each frame: one mask per instance with a score of at least 0.5, as <project>/derived/masks/<prompt>/<CAMERA>/<frame>_<k>.jpg,
and its scores into index.json (frames already there are skipped by the caller).
"""
import argparse
import glob
import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image

sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))  # the checkout, for the machine config
from toolkit import machine  # noqa: E402

CHECKPOINT = str(machine.path('hf_home') / 'hub/models--facebook--sam3/snapshots/*/sam3.pt')


def load():
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    model = build_sam3_image_model(device='cuda', checkpoint_path=sorted(glob.glob(CHECKPOINT))[-1], load_from_HF=False)
    return Sam3Processor(model, resolution=1008, device='cuda', confidence_threshold=0.5)


def segment(processor, path, prompt):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        state = processor.set_text_prompt(prompt=prompt, state=processor.set_image(Image.open(path).convert('RGB')))
    return state['masks'].squeeze(1).cpu().numpy(), state['scores'].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--prompt', required=True)
    ap.add_argument('--frames', nargs='+', required=True, help='CAMERA/frame=photo path relative to the project')
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    out = run / 'derived' / 'masks' / a.prompt.replace(' ', '_')
    index_path = out / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.is_file() else {}
    processor = load()
    for item in a.frames:
        key, photo = item.split('=', 1)
        cam, frame = key.split('/')
        masks, scores = segment(processor, run / photo, a.prompt)
        (out / cam).mkdir(parents=True, exist_ok=True)
        for k, mask in enumerate(masks):
            Image.fromarray(mask.astype(np.uint8) * 255).save(out / cam / f'{frame}_{k}.jpg')
        index[key] = [round(float(s), 3) for s in scores]
        index_path.write_text(json.dumps(index, indent=1))


if __name__ == '__main__':
    main()
