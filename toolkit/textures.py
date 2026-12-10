"""textures: surface tiles for the build: a brick tile per building with a brick colour, and the asphalt tile.

    python -m toolkit.textures --run RUN_DIR --inventory derived/buildings/building_inventory_v001.json
                               --out derived/materials/surface_tiles_v001.json [--seed 103]

For every building of the inventory (in its order) whose spec has `brick_color` (linear RGB, 0-1), a 1024x1024 tile of
16 courses x 8 bricks (staggered, mortar at 64 % of the colour, each brick's colour varied by N(1, 0.075) clipped to
0.80-1.18, fine noise N(0, 0.012)), written as derived/materials/<id>_brick_<out version>.png; the tile covers 1.92 x 1.20 m.
The asphalt entry is the toolkit's default tile (toolkit/defaults/asphalt_v001.png, 4 x 4 m). Writes the manifest the
build reads (`manifest` of apply_surface_tiles in the recipe): per key {file, tile_size_m, base_color_linear,
building_spec, evidence, confidence}. No source photograph is sampled. Never overwrites.

A fixed seed: the same inventory gives the same pixels. The asphalt is the toolkit default.
With the feature `measured_asphalt` the asphalt entry also gets `variation`: the road's colour measured from the photos
(toolkit/asphalt.py: half-metre cells of the lit road against its mean, blurred over a metre, times the tile-to-road
chroma shift), as derived/materials/asphalt_variation_<out version>.png (values / 2, row 0 at the largest y) over
`bounds_xy`; the build multiplies the tile by it. A statistic, not the photos' pixels.
"""
import argparse
import json
import pathlib

import numpy as np

from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.textures'
ASPHALT = pathlib.Path(__file__).resolve().parent / 'defaults' / 'asphalt_v001.png'
ASPHALT_FEATURE = 'measured_asphalt'


def _srgb(x):
    return np.where(x < .0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - .055)


def brick_tile(base, rng, N=1024, rows=16, cols=8):
    linear = np.zeros((N, N, 3), dtype=float)
    linear[:] = base * .64
    rh, cw = N // rows, N // cols
    for row in range(rows):
        for col in range(-1, cols + 1):
            left = col * cw + (cw // 2 if row % 2 else 0)
            x0, x1, y0, y1 = max(left + 3, 0), min(left + cw - 3, N), row * rh + 3, (row + 1) * rh - 3
            if x1 <= x0:
                continue
            linear[y0:y1, x0:x1] = base * np.clip(rng.normal(1, .075), .80, 1.18)
    linear = np.clip(linear + rng.normal(0, .012, (N, N, 1)), 0, 1)
    return (_srgb(linear) * 255).astype(np.uint8)


def textures(run_dir, inventory, out, seed=103):
    from PIL import Image
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('specs', 'textures_start', inventory=inventory, out=out)
    try:
        out_path = run / out
        if out_path.exists():
            raise FileExistsError(f'{out} exists; never overwrite: choose a new --out version')
        version = out_path.stem.rsplit('_', 1)[-1]
        rng = np.random.default_rng(seed)
        manifest = {}
        for item in json.loads((run / inventory).read_text())['objects']:
            spec = json.loads((run / item['path']).read_text())
            if 'brick_color' not in spec:
                continue
            base = np.array(spec['brick_color'][:3], float)
            path = run / 'derived' / 'materials' / f'{spec["id"]}_brick_{version}.png'
            if path.exists():
                raise FileExistsError(f'{path.relative_to(run)} exists; never overwrite')
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(brick_tile(base, rng)).save(path)
            manifest[spec['id']] = {'file': str(path.relative_to(run)), 'tile_size_m': [1.92, 1.2], 'base_color_linear': base.tolist(),
                                    'building_spec': item['path'], 'evidence': 'brick_color of the building spec; generated pattern',
                                    'confidence': .5, 'producer': PRODUCER}
        manifest['asphalt'] = {'file': str(ASPHALT), 'tile_size_m': [4, 4], 'evidence': 'toolkit default aggregate texture (assumed)',
                               'confidence': .4, 'producer': PRODUCER}
        measured = None
        if feature_enabled(ASPHALT_FEATURE, run):
            from toolkit import asphalt
            vmap, bounds, measured = asphalt.measure(run, asphalt.tile_colour(ASPHALT))
            if vmap is not None:
                path = run / 'derived' / 'materials' / f'asphalt_variation_{version}.png'
                if path.exists():
                    raise FileExistsError(f'{path.relative_to(run)} exists; never overwrite')
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray((np.clip(vmap / 2, 0, 1) * 255 + .5).astype(np.uint8)).save(path)
                manifest['asphalt']['variation'] = {'file': str(path.relative_to(run)), 'bounds_xy': bounds, 'encoding_scale': 2.0,
                                                    'evidence': 'measured: the lit road in the photos (low-pass; no photo pixels)',
                                                    **measured}
        write_new_json(out_path, manifest)
        summary = {'out': out, 'brick_tiles': len(manifest) - 1}
        if measured:
            summary['asphalt_measured'] = {k: measured[k] for k in ('photos', 'cells_seen', 'chroma_shift', 'luminance_variation_p5_p95')
                                           if k in measured}
        log('specs', 'textures_complete', **summary)
        return summary
    except Exception as e:
        log('specs', 'textures_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='Brick tiles per building and the asphalt tile, with the manifest the build reads')
    ap.add_argument('--run', required=True)
    ap.add_argument('--inventory', required=True, help='building inventory, relative to the run folder')
    ap.add_argument('--out', required=True, help='e.g. derived/materials/surface_tiles_v001.json')
    ap.add_argument('--seed', type=int, default=103)
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(textures(a.run, a.inventory, a.out, a.seed), indent=2))


if __name__ == '__main__':
    main()
