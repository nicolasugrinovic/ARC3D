"""Street objects lifted or lowered by their support_offset_m (feature object_contact):
`astra support-fit` writes it into a street object of the street spec from an audit's object contact; the static scene
(apply_static_v010) has rested each object at its centre, and this moves the whole object by that much, so its deepest
point rests on the surface under it."""
import json
import pathlib


def apply(project, spec_path):
    import bpy
    from hdd_runtime_environment import log
    s = json.loads((pathlib.Path(project) / spec_path).read_text())
    moved, missing = [], []
    for o in s.get('objects', []):
        off = o.get('support_offset_m')
        if not off:
            continue
        root = bpy.data.objects.get(o['id'])
        if root is None:
            missing.append(o['id'])
            continue
        root.location.z += float(off)
        root['support_offset_m'] = float(off)
        moved.append({'id': o['id'], 'support_offset_m': float(off)})
    log('static', 'object_support_applied', producer=__file__, spec=spec_path, moved=len(moved), missing=missing,
        max_abs_offset_m=max((abs(m['support_offset_m']) for m in moved), default=0.0))
    return {'moved': moved, 'missing': missing}
