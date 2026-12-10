"""sun: the sun's direction and strength for the render, from the scene's place and time and its photos (feature
measured_sun).

    python -m toolkit.sun --run RUN_DIR --out derived/light/sun_v001.json

Direction: the sun's azimuth and elevation (NOAA solar position) at the scene's location (its nuScenes log: boston-seaport
or one of the Singapore maps, at the reference coordinates nuScenes publishes) and the middle of its keyframes (UTC),
turned into the world frame (nuScenes global minus an origin: x east, y north, z up). Measured, not assumed.
Strength: in every keyframe photo (every second one), the road (outdoor3D's road mask minus every object mask) splits
into lit and shadowed pixels; lit / shadow = 1 + sun irradiance / sky irradiance in the shadow. With SKY_VISIBILITY of the
sky seen from a street (assumed), that ratio sets sun against sky; both are scaled so the light on open ground equals
the toolkit's default daylight (the calibrated exposure stays right). A low ratio (overcast) gives a weak, soft sun.
Name the file in the recipe (`sun`); the build lights the scene with it. Never overwrites.

Feature image_sun: the direction comes from the images and the LiDAR instead (toolkit/sun_image.py:
the sun's disc where a camera sees it, else the shadows the LiDAR's height map casts fitted to the photos' dark road),
never from the log's place and time, so SS3DM's towns get one too; where neither decides it (an overcast day), the
default daylight's direction, marked assumed. The strength is measured as above.

Feature log_sun: `--source log` (the default) takes the direction from the log's place and time as above (KITTI-360's
Karlsruhe too, its clock local time: LOCAL_CLOCK); `--source images` is the image method. With the log, the image fit
still runs as the check (`log_vs_images`: its direction, its agreement, the angle between; a large disagreement is
flagged for the review), and the strength comes from the road the LiDAR's shadows at the log's sun and the photo agree
on (open shadow both see against lit road both see, the image fit's points) where enough photos have both, else from
the photos' own lit/shadow cut; and where the photos show shadows (lit/shadow 1.3 or more) the sun is its own disc,
0.53 degrees: the width does not follow the contrast (the photos' contrast is the camera's). An SS3DM town has no place
or time: the images.
"""
import argparse
import datetime as dt
import json
import math
import pathlib
import sys

import numpy as np

from toolkit import photo_stats as ps
from toolkit.runtime import RunLog, dataset_kind, feature_enabled, require_project, scene_name, write_new_json

PRODUCER = 'toolkit.sun'
FEATURE = 'measured_sun'
IMAGE_SUN = 'image_sun'  # the direction from the images, not the place and time
LOG_SUN = 'log_sun'  # the log's place and time by default, --source images the image method
SOURCES = ('log', 'images')
DISAGREE_DEG = 25.0  # a determined image fit this far from the log's sun is flagged for the review
REFERENCE = {'karlsruhe': (49.0069, 8.4037),  # KITTI-360's city (a city is enough: 0.01 degree per km)
             'boston-seaport': (42.336849169438615, -71.05785369873047),  # nuScenes devkit's reference coordinates
             'singapore-onenorth': (1.2882100868743724, 103.78475189208984),
             'singapore-hollandvillage': (1.2993652317780957, 103.78217697143555),
             'singapore-queenstown': (1.2782562240223188, 103.76741409301758)}
SKY_VISIBILITY = 0.6  # share of the sky a street-level point sees (assumed)
LOCAL_CLOCK = {'karlsruhe': 'Europe/Berlin'}  # KITTI-360's timestamps are local time (its clips'
#   shadows agree better with CEST than with UTC; its north is the GPS north)
MIN_SPLIT_PHOTOS = 5  # photos with both lit and shadowed road at the log's sun for that split to set the strength
DEFAULT = pathlib.Path(__file__).resolve().parent / 'defaults' / 'appearance_v001.json'
SHARP, SOFT = 0.00935, 0.5  # sun disc angle (0.53 degrees) and the default's soft overcast angle, radians


class SunError(RuntimeError):
    pass


def solar_position(when, lat, lon):
    """(azimuth clockwise from north, elevation) in degrees; NOAA's equations (no refraction). `when` is UTC."""
    jd = when.timestamp() / 86400 + 2440587.5
    jc = (jd - 2451545) / 36525
    L0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360
    M = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    r = math.radians
    C = (math.sin(r(M)) * (1.914602 - jc * (0.004817 + 0.000014 * jc)) + math.sin(r(2 * M)) * (0.019993 - 0.000101 * jc)
         + math.sin(r(3 * M)) * 0.000289)
    app = L0 + C - 0.00569 - 0.00478 * math.sin(r(125.04 - 1934.136 * jc))
    obliq = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60 + 0.00256 * math.cos(r(125.04 - 1934.136 * jc))
    decl = math.degrees(math.asin(math.sin(r(obliq)) * math.sin(r(app))))
    y = math.tan(r(obliq / 2)) ** 2
    eqt = 4 * math.degrees(y * math.sin(2 * r(L0)) - 2 * e * math.sin(r(M)) + 4 * e * y * math.sin(r(M)) * math.cos(2 * r(L0))
                           - 0.5 * y * y * math.sin(4 * r(L0)) - 1.25 * e * e * math.sin(2 * r(M)))
    minutes = when.hour * 60 + when.minute + when.second / 60 + when.microsecond / 6e7
    tst = (minutes + eqt + 4 * lon) % 1440
    ha = tst / 4 - 180 if tst / 4 >= 0 else tst / 4 + 180
    zen = math.degrees(math.acos(max(-1, min(1, math.sin(r(lat)) * math.sin(r(decl)) + math.cos(r(lat)) * math.cos(r(decl)) * math.cos(r(ha))))))
    a = math.degrees(math.acos(max(-1, min(1, (math.sin(r(lat)) * math.cos(r(zen)) - math.sin(r(decl))) / (math.cos(r(lat)) * math.sin(r(zen)))))))
    az = (a + 180) % 360 if ha > 0 else (540 - a) % 360
    return az, 90 - zen


def location(run):
    """The scene's nuScenes map location, from its log."""
    tables = pathlib.Path(run) / 'data' / 'v1.0-trainval'
    name = scene_name(run)
    scene = next((s for s in json.loads((tables / 'scene.json').read_text()) if s['name'] == name), None)
    if scene is None:
        raise SunError(f'{name} not in {tables / "scene.json"}')
    log = next(l for l in json.loads((tables / 'log.json').read_text()) if l['token'] == scene['log_token'])
    return log['location'], log.get('date_captured')


def default_direction():
    """The default daylight's direction to the sun (world frame): appearance_v001's sun_rotation applied to +z."""
    from scipy.spatial.transform import Rotation
    up = Rotation.from_euler('xyz', json.loads(DEFAULT.read_text())['sun_rotation']).apply([0, 0, 1])
    return up / np.linalg.norm(up)


def default_light():
    """The default daylight's sun energy, elevation and sky radiance (appearance_v001: what exposure was set for)."""
    from scipy.spatial.transform import Rotation
    a = json.loads(DEFAULT.read_text())
    up = Rotation.from_euler('xyz', a['sun_rotation']).apply([0, 0, 1])
    sky = float(np.mean([np.mean(c[:3]) for _, c in a['sky_ramp']])) * a['world_strength']
    return a['sun_energy'], max(float(up[2]), 0.05), sky


def shadow_contrast(run, every=2):
    """Per photo: lit / shadowed road luminance (road mask minus objects). Returns rows and the median ratio."""
    rows = []
    for cam, frame, step in ps.keyframes(run, every):
        road = ps.mask(run, cam, step, ('road',))
        if road is None:
            continue
        objects = ps.mask(run, cam, step, ps.OBJECTS)
        sel = road & ~objects if objects is not None else road
        if sel.sum() < 400:
            continue
        split = ps.road_split(ps.luminance(ps.photo(run, frame))[sel])
        if split and .1 <= split[2] <= .9:
            rows.append({'camera': cam, 'frame': frame['index'], 'lit_over_shadow': round(split[0] / split[1], 3),
                         'lit_share': round(split[2], 3)})
    ratio = float(np.median([r['lit_over_shadow'] for r in rows])) if rows else None
    return rows, ratio


def sun(run_dir, out, source=None):
    run = pathlib.Path(run_dir).resolve()
    log = RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)
    log('light', 'sun_start', out=out)
    try:
        if not feature_enabled(FEATURE, run):
            raise SunError(f'`astra sun` is not part of this trial\'s toolkit version ({FEATURE} is off)')
        if (run / out).exists():
            raise SunError(f'{out} exists; never overwrite: choose a new version')
        image = None
        log_on = feature_enabled(LOG_SUN, run)
        if source is not None and not log_on:
            raise SunError(f'--source is not part of this trial\'s toolkit version ({LOG_SUN} is off)')
        if source is not None and source not in SOURCES:
            raise SunError(f'--source must be one of {SOURCES}')
        if log_on and source is None:
            source = 'log'
        fallback = None
        if source == 'log' and dataset_kind(run) == 'ss3dm':
            source, fallback = 'images', ('an SS3DM scene is a CARLA town: its log has no place or time; the direction from the '
                                          'images')
        use_images = source == 'images' or (source is None and feature_enabled(IMAGE_SUN, run))
        check = split = None
        if use_images:  # from the images, not the log's place and time
            from toolkit import sun_image
            image = sun_image.image_sun(run)
            place = date = when = lat = lon = None
            if image['direction_to_sun_world']:
                to_sun, az, el = image['direction_to_sun_world'], image['solar_azimuth_deg'], image['solar_elevation_deg']
            else:
                v = default_direction()
                to_sun = [round(float(x), 5) for x in v]
                az, el = float(np.degrees(np.arctan2(v[0], v[1])) % 360), float(np.degrees(np.arcsin(v[2])))
        else:
            if dataset_kind(run) == 'ss3dm':
                raise SunError('an SS3DM scene is a CARLA town: it has no real place or time to compute the sun from; leave '
                               '`sun` out of the recipe (the default daylight) or set the light from the photos')
            place, date = location(run)
            if place not in REFERENCE:
                raise SunError(f'no reference coordinates for location {place!r}')
            lat, lon = REFERENCE[place]
            cams = json.loads((run / 'derived' / 'cameras' / 'camera_specs_v001.json').read_text())
            stamps = [f['timestamp_us'] for c in cams['cameras'].values() for f in c['frames']]
            when = dt.datetime.fromtimestamp((min(stamps) + max(stamps)) / 2e6, dt.timezone.utc)
            clock = LOCAL_CLOCK.get(place)
            if clock:  # the log's clock reads local time, stored as if UTC: read it as local time
                import zoneinfo
                when = when.replace(tzinfo=zoneinfo.ZoneInfo(clock)).astimezone(dt.timezone.utc)
            az, el = solar_position(when, lat, lon)
            to_sun = [math.sin(math.radians(az)) * math.cos(math.radians(el)), math.cos(math.radians(az)) * math.cos(math.radians(el)),
                      math.sin(math.radians(el))]
            if log_on and feature_enabled(IMAGE_SUN, run):  # the image fit as the check, the road split at this sun
                from toolkit import sun_image
                check = sun_image.image_sun(run, at=to_sun)
                split = check['image_sun'].get('at_given')
        rows, ratio = shadow_contrast(run)
        cut_ratio, used_split = ratio, False
        if split and split.get('lit_over_shadow') and split.get('photos', 0) >= MIN_SPLIT_PHOTOS:
            ratio, used_split = split['lit_over_shadow'], True
        s0, up0, sky0 = default_light()
        open_ground = s0 * up0 + math.pi * sky0 * SKY_VISIBILITY  # the default's light on open ground
        r = max(ratio or 1.0, 1.0)
        world = open_ground / (math.pi * SKY_VISIBILITY * r)
        energy = (r - 1) * math.pi * world * SKY_VISIBILITY / max(math.sin(math.radians(el)), 0.05)
        sharp = min(max((r - 1.3) / 1.2, 0.0), 1.0)  # 1.3: overcast, 2.5 and more: clear sun
        if source == 'log' and r >= 1.3:  # a known direction and shadows in the photos: the sun's own disc
            sharp = 1.0
        report = {'producer': PRODUCER, 'location': place, 'date_captured': date,
                  'reference_lat_lon': None if lat is None else [lat, lon], 'time_utc': when.isoformat() if when else None,
                  'log_clock': (LOCAL_CLOCK.get(place) or 'UTC') if place else None,
                  'solar_azimuth_deg': round(az, 2), 'solar_elevation_deg': round(el, 2),
                  'direction_to_sun_world': [round(x, 5) for x in to_sun],
                  'frame': 'world = nuScenes global minus the origin: x east, y north, z up',
                  'shadow_contrast': {'lit_over_shadow_median': None if ratio is None else round(ratio, 3), 'photos': len(rows),
                                      'per_photo': rows},
                  'sun_energy': round(energy, 4), 'world_strength': round(world, 4), 'sun_angle_rad': round(SOFT + (SHARP - SOFT) * sharp, 5),
                  'assumed': {'sky_visibility': SKY_VISIBILITY, 'open_ground_light_as_default': round(open_ground, 4)},
                  'evidence': 'measured: direction from place and time; strength from the photos\' lit and shadowed road'}
        if source == 'log':
            info = check['image_sun'] if check else {}
            report['direction_source'] = 'log'
            report['strength_from'] = ('the road the LiDAR\'s shadows at the log\'s sun and the photos agree on' if used_split else
                                       'the photos\' own lit/shadow cut')
            report['shadow_contrast']['lit_over_shadow_cut'] = None if cut_ratio is None else round(cut_ratio, 3)
            if split:
                report['shadow_contrast']['at_log_sun'] = split
            if check:
                d = check.get('direction_to_sun_world')
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(d, to_sun)))))) if d else None
                fit = info.get('shadow_fit') or {}
                fd = [math.sin(math.radians(fit['azimuth_deg'])) * math.cos(math.radians(fit['elevation_deg'])),
                      math.cos(math.radians(fit['azimuth_deg'])) * math.cos(math.radians(fit['elevation_deg'])),
                      math.sin(math.radians(fit['elevation_deg']))] if fit else None
                report['log_vs_images'] = {
                    'image_determined': bool(info.get('determined')), 'image_source': info.get('source'),
                    'image_direction_deg': None if not d else [check['solar_azimuth_deg'], check['solar_elevation_deg']],
                    'angle_deg': None if ang is None else round(ang, 1),
                    'shadow_fit_deg': None if not fit else [fit['azimuth_deg'], fit['elevation_deg']],
                    'shadow_fit_angle_deg': None if not fd else round(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(fd, to_sun)))))), 1),
                    'shadow_fit_agreement': info.get('mcc'), 'agreement_at_log_sun': (split or {}).get('mcc'),
                    'disagree_limit_deg': DISAGREE_DEG}
                report['image_sun'] = info
            report['evidence'] = ('measured: direction from the log\'s place and time; strength from '
                                  + report['strength_from'] + ('; the sun\'s disc (0.53 degrees): shadows in the photos' if r >= 1.3 else ''))
        if fallback:
            report['source_fallback'] = fallback
        if image is not None and source != 'log':
            info = image['image_sun']
            report['image_sun'] = info
            report['direction_source'] = info['source'] if info['determined'] else 'assumed'
            report['evidence'] = ((f'measured: direction from the images ({info["source"]})' if info['determined'] else
                                   f'assumed: the default daylight\'s direction ({info["reason"]})')
                                  + '; strength from the photos\' lit and shadowed road')
        if not rows:
            report['evidence'] += '; no road photo split into lit and shadow: strength as overcast (assumed)'
        _review_parts(run, report, run / out)
        write_new_json(run / out, report)
        summary = {'out': out, 'azimuth_deg': report['solar_azimuth_deg'], 'elevation_deg': report['solar_elevation_deg'],
                   'direction_source': report.get('direction_source', 'place and time'),
                   'lit_over_shadow': report['shadow_contrast']['lit_over_shadow_median'], 'photos': len(rows),
                   'sun_energy': report['sun_energy'], 'world_strength': report['world_strength']}
        if 'flags' in report:
            summary.update(flags=[x['flag'] for x in report['flags']], review_sheet=report.get('review_sheet'))
        log('light', 'sun_complete', **summary)
        return summary
    except Exception as e:
        log('light', 'sun_error', error=f'{type(e).__name__}: {str(e)[:800]}')
        raise


def _review_parts(run, report, out):
    """With the feature stage_review: the report's flags and its compact review sheet (toolkit/review.py)."""
    from toolkit import review
    if feature_enabled(review.FEATURE, run):
        report['flags'] = review.flags_sun(report)
        p = out.with_name(out.stem + '_review.jpg')
        report['review_sheet'] = p.name if review.review_sheet('sun', run, report, p) else None


def correct(run_dir, src_rel, out_rel):
    """A reviewer's correction: a new sun file from `src_rel` with the default daylight's direction (marked assumed);
    the strength stays the measured one."""
    run = pathlib.Path(run_dir).resolve()
    if (run / out_rel).exists():
        raise FileExistsError(f'{out_rel} exists; never overwrite: choose a new --out version')
    rep = json.loads((run / src_rel).read_text())
    v = default_direction()
    rep.update(direction_to_sun_world=[round(float(x), 5) for x in v], direction_source='assumed',
               solar_azimuth_deg=round(math.degrees(math.atan2(v[0], v[1])) % 360, 2),
               solar_elevation_deg=round(math.degrees(math.asin(v[2])), 2), corrected_from=src_rel,
               corrections={'assume_default': True},
               evidence='assumed: the default daylight\'s direction (the review); strength from the photos\' lit and shadowed road')
    _review_parts(run, rep, run / out_rel)
    write_new_json(run / out_rel, rep)
    RunLog(run / 'logs' / 'main_logs.txt', PRODUCER)('light', 'sun_corrected', src=src_rel, out=out_rel)
    return rep


def main():
    ap = argparse.ArgumentParser(description='The sun\'s direction (place and time, or the images) and '
                                             'strength (shadows in the photos)')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True, help='e.g. derived/light/sun_v001.json')
    ap.add_argument('--from', dest='src', help='(stage_review) correct this file instead of measuring: --assume-default')
    ap.add_argument('--assume-default', action='store_true', help='with --from: the default daylight\'s direction')
    ap.add_argument('--source', choices=SOURCES, help='the direction from the log\'s place and time '
                                                     '(log, the default) or from the photos and the LiDAR (images)')
    a = ap.parse_args()
    require_project(a.run)
    if a.src:
        if not a.assume_default:
            sys.exit('astra sun: --from needs --assume-default')
        rep = correct(a.run, a.src, a.out)
        print(json.dumps({'out': a.out, 'corrected_from': a.src, 'direction_source': 'assumed',
                          'flags': len(rep.get('flags', []))}, indent=1))
        return
    print(json.dumps(sun(a.run, a.out, a.source), indent=1))


if __name__ == '__main__':
    main()
