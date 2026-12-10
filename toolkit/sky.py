"""sky: the sky the cameras saw, measured from the photos for the render (feature measured_sky).

    python -m toolkit.sky --run RUN_DIR --out derived/light/sky_v001.json

In every second keyframe photo, sky pixels are those above the horizon (from the camera's calibration) that no outdoor3D
mask covers (buildings, trees, poles, vehicles, ...) and that are not dark. Each is blue sky (saturated, blue) or cloud
(grey or white). Measured, relative to the same photo's lit road (so the photo's exposure cancels): the colour of the
blue sky in elevation bands, the cloud cover, the cloud colour, and the sky's brightness against the road. The build
paints the sky the cameras see from these numbers (a gradient by elevation and procedural clouds at that cover); no
photo pixels are copied. Name the file in the recipe (`sky`). Never overwrites.
"""
import argparse
import json
import pathlib

import numpy as np

from toolkit import photo_stats as ps
from toolkit.runtime import RunLog, feature_enabled, require_project, write_new_json

PRODUCER = 'toolkit.sky'
FEATURE = 'measured_sky'
BANDS = (1, 8, 20, 40, 90)  # elevation bands, degrees
CLOUD_SAT = 0.12            # sRGB saturation at or below which a sky pixel is cloud or haze
MIN_SKY_PX = 1000           # fewer sky pixels (at a quarter of the resolution): not measured (mostly unmasked structures)


class SkyError(RuntimeError):
    pass


def _srgb(lin):
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)


def measure(run, every=2):
    """Per-photo sky statistics relative to its lit road, and their medians."""
    rows = []
    for cam, frame, step in ps.keyframes(run, every):
        road = ps.mask(run, cam, step, ('road',))
        objects = ps.mask(run, cam, step, ps.OBJECTS)
        if road is None or objects is None:
            continue
        rgb = ps.photo(run, frame)
        lum = ps.luminance(rgb)
        split = ps.road_split(lum[road & ~objects]) if (road & ~objects).sum() > 400 else None
        if not split:
            continue
        d, _ = ps.rays(frame, lum.shape)
        el = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
        cand = (el > BANDS[0]) & ~objects & ~road
        if cand.sum() < MIN_SKY_PX:
            continue
        cand &= lum >= 0.25 * np.quantile(lum[cand], .99)
        if cand.sum() < MIN_SKY_PX:
            continue
        s = _srgb(rgb)
        sat = (s.max(-1) - s.min(-1)) / np.maximum(s.max(-1), 1e-6)
        blue = cand & (sat > CLOUD_SAT) & (s[..., 2] > s[..., 0])
        cloud = cand & (sat <= CLOUD_SAT)
        ref = split[0]
        row = {'camera': cam, 'frame': frame['index'], 'sky_pixels': int(cand.sum()),
               'cloud_cover': round(float(cloud.sum() / max(cloud.sum() + blue.sum(), 1)), 3),
               'sky_over_road': round(float(np.median(lum[cand]) / ref), 3), 'bands': []}
        if cloud.sum() > 50:
            row['cloud_rgb'] = (np.median(rgb[cloud], 0) / ref).round(4).tolist()
        for lo, hi in zip(BANDS[:-1], BANDS[1:]):
            b = blue & (el >= lo) & (el < hi)
            a = cand & (el >= lo) & (el < hi)
            row['bands'].append({'deg': [lo, hi], 'blue_rgb': (np.median(rgb[b], 0) / ref).round(4).tolist() if b.sum() > 30 else None,
                                 'sky_rgb': (np.median(rgb[a], 0) / ref).round(4).tolist() if a.sum() > 30 else None})
        rows.append(row)
    return rows


def summarize(rows):
    def med(vals):
        vals = [v for v in vals if v is not None]
        return np.median(np.array(vals), 0).round(4).tolist() if vals else None
    bands = []
    for i, (lo, hi) in enumerate(zip(BANDS[:-1], BANDS[1:])):
        blue = med([r['bands'][i]['blue_rgb'] for r in rows])
        bands.append({'deg': [lo, hi], 'blue_rgb': blue, 'sky_rgb': med([r['bands'][i]['sky_rgb'] for r in rows]),
                      'photos': sum(r['bands'][i]['blue_rgb'] is not None for r in rows)})
    return {'bands': bands, 'cloud_cover': round(float(np.median([r['cloud_cover'] for r in rows])), 3),
            'cloud_rgb': med([r.get('cloud_rgb') for r in rows]),
            'sky_over_road': round(float(np.median([r['sky_over_road'] for r in rows])), 3)}


def sky(run_dir, out):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('light', 'sky_start', out=out)
    try:
        if not feature_enabled(FEATURE, run):
            raise SkyError(f'`astra sky` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        if (run / out).exists():
            raise SkyError(f'{out} exists; never overwrite: choose a new version')
        if ps.segmentation(run) is None:
            raise SkyError('no outdoor3D segmentation for this scene: the sky cannot be told from buildings and trees')
        rows = measure(run)
        if not rows:
            raise SkyError('no photo with enough sky and road to measure')
        report = {'producer': PRODUCER, **summarize(rows), 'photos': len(rows), 'per_photo': rows,
                  'colours': 'linear RGB relative to the same photo\'s lit road luminance',
                  'evidence': 'measured: sky pixels of the photos (above the horizon, outside every outdoor3D mask)'}
        write_new_json(run / out, report)
        summary = {'out': out, 'photos': len(rows), 'cloud_cover': report['cloud_cover'], 'sky_over_road': report['sky_over_road'],
                   'zenith_blue': report['bands'][-1]['blue_rgb'], 'horizon_blue': report['bands'][0]['blue_rgb']}
        log('light', 'sky_complete', **summary)
        return summary
    except Exception as e:
        log('light', 'sky_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def main():
    ap = argparse.ArgumentParser(description='The sky the cameras saw, measured from the photos (colour by elevation, clouds)')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/light/sky_v001.json')
    a = ap.parse_args()
    require_project(a.run)
    print(json.dumps(sky(a.run, a.out), indent=1))


if __name__ == '__main__':
    main()
