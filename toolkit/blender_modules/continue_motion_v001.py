"""Moving vehicles continued past their last pose (feature continued_motion). Runs in the build right after the vehicles
(agents_apply_v022 or v023), which keyframe each moving vehicle at its poses, or at support-fit's
`dynamic_support_poses`.

Without it Blender holds a moving vehicle at its last keyframe. For every moving vehicle of the spec whose motion
continues (toolkit.motion.continuation: its last speed, along the street in its lane or straight on, held when slower
than 0.5 m/s, stopped where it would leave the modelled road), at every camera timestamp after its last pose: x, y and
heading from toolkit.motion; z the ground there plus the vehicle's height above the ground at its last pose, as built;
roll and pitch as at its last pose. A keyframe already at such a timestamp (support-fit's) is kept when it lies on the
continued path, within KEEP_M in x and y (support-fit fitted its height and tilt there); one off the path (a hold
written from a build without this feature) is replaced. Before the first pose nothing changes. Removed: from the first
camera timestamp no camera sees it within 40 m, or its road ends (toolkit.motion), it is hidden and scaled to zero
(constant keys: it vanishes in renders and in the exported GLB), and keeps no keyframes after that; the audit's checks
skip it from then on.

Writes each continued vehicle's `continued_motion` property and the scene's `continued_motion_report`.
"""
import json
import pathlib

KEEP_M = 0.05


def _channels(obj):
    from agents_apply_v002 import curves
    act = obj.animation_data.action if obj.animation_data else None
    out = {}
    for fc in (curves(act) if act else []):
        if fc.data_path in ('location', 'rotation_euler'):
            out[(fc.data_path, fc.array_index)] = fc
    return out


def apply(project, spec_path, street_path=None):
    import bpy
    import numpy as np
    from hdd_runtime_environment import ground_model, log

    p = pathlib.Path(project)
    spec = json.loads((p / spec_path).read_text())
    cams = json.loads((p / 'derived/cameras/camera_specs_v001.json').read_text())
    world = json.loads((p / 'derived/geometry/world_v001.json').read_text())
    ground = ground_model(p, world)  # puts the toolkit on sys.path
    from toolkit import motion
    street = motion.street_support(p, street_path)
    gz = ground.z
    t0, fps = cams['t0_us'], cams['fps']
    frame_of = lambda t: 1 + (t - t0) * fps / 1e6  # noqa: E731
    times = sorted({f['timestamp_us'] for c in cams['cameras'].values() for f in c['frames']})
    report = {'moving': 0, 'street': street_path if street is not None else None, 'continued': [], 'stopped': [],
              'kept_keys': 0, 'replaced_keys': 0, 'added_keys': 0}
    for v in spec['vehicles']:
        if v.get('static'):
            continue
        obj = bpy.data.objects.get(v['object_name'])
        if obj is None:
            continue
        report['moving'] += 1
        c = motion.continuation(v, ground, street, cams)
        if c['state'] != 'continued':
            report['stopped'].append({'object': obj.name, 'speed_mps': round(c['speed_mps'], 2), 'state': c['state']})
            continue
        ch = _channels(obj)
        if not ch:
            continue
        f_last = frame_of(c['t_us'])
        loc_end = [ch[('location', i)].evaluate(f_last) if ('location', i) in ch else obj.location[i] for i in range(3)]
        rot_end = [ch[('rotation_euler', i)].evaluate(f_last) if ('rotation_euler', i) in ch else obj.rotation_euler[i]
                   for i in range(3)]
        above = loc_end[2] - float(gz(loc_end[0], loc_end[1]))
        # keyframes after the last pose: support-fit's on the continued path stay, any other goes
        later = sorted({round(k.co.x, 6) for fc in ch.values() for k in fc.keyframe_points if k.co.x > f_last + 1e-4})
        kept = set()
        f_gone = frame_of(c['removed_us']) if c['removed_us'] is not None else None
        for f in later:
            x, y, _, _ = motion.at(c, t0 + (f - 1) * 1e6 / fps)
            if f_gone is not None and f >= f_gone - 1e-4:
                x, y = float('inf'), float('inf')  # nothing kept from its removal on
            lx = ch[('location', 0)].evaluate(f) if ('location', 0) in ch else None
            ly = ch[('location', 1)].evaluate(f) if ('location', 1) in ch else None
            if lx is not None and ly is not None and np.hypot(lx - x, ly - y) <= KEEP_M:
                kept.add(f)
                continue
            for fc in ch.values():
                for k in [k for k in fc.keyframe_points if abs(k.co.x - f) < 1e-4]:
                    fc.keyframe_points.remove(k)
            report['replaced_keys'] += 1
        report['kept_keys'] += len(kept)
        added, at_end, f_prev = 0, False, f_last
        for t in times:
            if t <= c['t_us'] or (c['removed_us'] is not None and t >= c['removed_us']):
                continue
            f = frame_of(t)
            f_prev = max(f_prev, f)
            x, y, yaw, stopped = motion.at(c, t)
            at_end = at_end or stopped
            if any(abs(f - k) < 1e-4 for k in kept):
                continue
            obj.location = (x, y, float(gz(x, y)) + above)
            obj.rotation_euler = (rot_end[0], rot_end[1], rot_end[2] + motion._wrap(yaw - c['yaw']))
            obj.keyframe_insert('location', frame=f)
            obj.keyframe_insert('rotation_euler', frame=f)
            added += 1
        for fc in _channels(obj).values():
            for k in fc.keyframe_points:
                k.interpolation = 'LINEAR'
        if f_gone is not None:  # gone from its removal on: hidden and scaled to zero, constant (no shrinking in between)
            size = tuple(obj.scale)
            for f, hidden, s in ((f_prev, False, size), (f_gone, True, (0.0, 0.0, 0.0))):
                obj.hide_render = obj.hide_viewport = hidden
                obj.scale = s
                for prop in ('hide_render', 'hide_viewport', 'scale'):
                    obj.keyframe_insert(prop, frame=f)
            from agents_apply_v002 import curves
            for fc in curves(obj.animation_data.action):
                if fc.data_path in ('hide_render', 'hide_viewport', 'scale'):
                    for k in fc.keyframe_points:
                        k.interpolation = 'CONSTANT'
        report['added_keys'] += added
        info = {'after_s': round((c['t_us'] - t0) / 1e6, 3), 'speed_mps': round(c['speed_mps'], 3), 'mode': c['mode'],
                'removed_s': round((c['removed_us'] - t0) / 1e6, 3) if c['removed_us'] is not None else None,
                'reach_m': round(min(c['reach_m'], 1e6), 2), 'seconds': round((times[-1] - c['t_us']) / 1e6, 3),
                'stopped_at_road_end': at_end, 'kept_keys': len(kept), 'added_keys': added}
        obj['continued_motion'] = json.dumps(info)
        if f_gone is not None:
            obj['removed_after_us'] = str(c['removed_us'])  # the audit's checks skip it from then on
        report['continued'].append(dict(info, object=obj.name))
    bpy.context.scene['continued_motion_report'] = json.dumps(report)
    log('agents', 'continued_motion', producer=__file__, spec=spec_path, street=street_path, moving=report['moving'],
        continued=len(report['continued']), stopped=len(report['stopped']), kept_keys=report['kept_keys'],
        replaced_keys=report['replaced_keys'], added_keys=report['added_keys'])
    print('CONTINUED_MOTION', json.dumps({k: (len(x) if isinstance(x, list) else x) for k, x in report.items()}))
    return report
