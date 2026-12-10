"""overrides: small corrections to existing spec values, applied by build (step 5, "Fix").

derived/overrides.json (named by the recipe's `overrides`):
    {"overrides": [
      {"id": "o001",
       "file": "derived/buildings/L03_red_warehouse/spec_v005.json",   a spec the recipe uses (vehicles, street, rear road)
                                                                        or a building spec its inventory names
       "select": {"object_name": "Vehicle_84755505e705"},               optional: one record in a list of the file
                                                                        (vehicles by object_name, street objects and
                                                                        composites by id)
       "field": "height_m",                                             dotted path in that record; integers index lists
                                                                        ("location.0", "dynamic_support_poses.4.location.2")
       "was": 13.6, "value": 14.2,                                      `was` = the value in the file now
       "evidence": {"source": "audit v003 roofline, CAM_FRONT 12 ...", "confidence": "triangulated"},
       "reason": "roof 0.6 m low in the audit"}]}

A correction changes one existing number (or a list of numbers of the same length, or a true/false) and nothing else:
no new fields, no strings, no colours (textures are made from them), no removals. Anything else is a structural change
and a new spec version. The build never edits your files: it writes corrected copies under
outputs/validation/overridden_<version>/ (with the inventory pointing at corrected building specs), builds from those,
and records every applied entry in outputs/validation/overrides_applied_<version>.json.
"""
import copy
import json
import pathlib

CONFIDENCE = ('lidar', 'triangulated', 'ground-contact', 'image-review', 'assumed')


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _same_kind(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool)
    if _num(a):
        return _num(b)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_num(x) for x in a) and all(_num(x) for x in b)
    return False


def _record(data, select):
    """The record `select` names (one dict in a list-valued field of the file), or the file itself."""
    if not select:
        return data, None
    hits = [r for v in data.values() if isinstance(v, list) for r in v
            if isinstance(r, dict) and all(r.get(k) == x for k, x in select.items())]
    if len(hits) != 1:
        return None, f'select {select} matches {len(hits)} records (needs exactly 1)'
    return hits[0], None


def _walk(rec, field):
    """(container, key) of a dotted field path, or an error."""
    parts = field.split('.')
    cur = rec
    for p in parts[:-1]:
        key = int(p) if p.isdigit() and isinstance(cur, list) else p
        try:
            cur = cur[key]
        except (KeyError, IndexError, TypeError):
            return None, None, f'field {field}: {p} not found'
    last = parts[-1]
    key = int(last) if last.isdigit() and isinstance(cur, list) else last
    try:
        cur[key]
    except (KeyError, IndexError, TypeError):
        return None, None, f'field {field}: {last} not found (overrides change existing values only)'
    return cur, key, None


def allowed_files(run, recipe):
    """Files a correction may target: the recipe's specs and the building specs its inventory names."""
    out = {recipe[k] for k in ('vehicles', 'street', 'rear_road', 'composites') if recipe.get(k)}
    try:
        inv = json.loads((run / recipe['buildings']).read_text())
        out |= {row['path'] for row in inv.get('objects', []) if isinstance(row, dict) and row.get('path')}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return out


def problems(run, recipe):
    """Errors in the recipe's overrides file (empty if none or all fine)."""
    run = pathlib.Path(run)
    rel = recipe.get('overrides')
    if not rel:
        return []
    try:
        data = json.loads((run / rel).read_text())
    except (OSError, ValueError) as e:
        return [f'{rel}: not readable JSON ({e})']
    entries = data.get('overrides') if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return [f'{rel}: expected {{"overrides": [...]}}']
    allowed, out, seen, cache = allowed_files(run, recipe), [], set(), {}
    for i, o in enumerate(entries):
        w = f'{rel} overrides[{i}] {o.get("id", "?") if isinstance(o, dict) else "?"}'
        if not isinstance(o, dict):
            out.append(f'{w}: not an object')
            continue
        miss = [k for k in ('id', 'file', 'field', 'was', 'value', 'evidence', 'reason') if k not in o]
        if miss:
            out.append(f'{w}: needs {miss}')
            continue
        if o['id'] in seen:
            out.append(f'{w}: id repeated')
        seen.add(o['id'])
        if o['file'] not in allowed:
            out.append(f'{w}: {o["file"]} is not a spec this recipe builds (its vehicles, street, rear road or a building '
                       'spec its inventory names)')
            continue
        ev = o['evidence']
        if not (isinstance(ev, dict) and ev.get('source') and ev.get('confidence') in CONFIDENCE):
            out.append(f'{w}: evidence needs source and confidence ({", ".join(CONFIDENCE)})')
        if not isinstance(o['field'], str) or o['field'].split('.')[-1].endswith('color'):
            out.append(f'{w}: field must be a dotted path, and not a colour (a new spec version re-makes its texture)')
            continue
        if o['file'] not in cache:
            cache[o['file']] = json.loads((run / o['file']).read_text())
        rec, err = _record(cache[o['file']], o.get('select'))
        if err:
            out.append(f'{w}: {err}')
            continue
        cont, key, err = _walk(rec, o['field'])
        if err:
            out.append(f'{w}: {err}')
            continue
        cur = cont[key]
        if cur != o['was']:
            out.append(f'{w}: was {o["was"]!r} but the file has {cur!r} (stale correction?)')
        if not (_same_kind(cur, cur) and _same_kind(cur, o['value'])):
            out.append(f'{w}: only a number, a list of numbers of the same length, or true/false can be corrected '
                       f'(file has {cur!r}, value {o["value"]!r}); anything else is a new spec version')
    return out


def apply(run, recipe, version):
    """Corrected copies of the targeted files; returns (recipe with paths replaced, applied report)."""
    run = pathlib.Path(run)
    bad = problems(run, recipe)
    if bad:
        raise ValueError('; '.join(bad))
    entries = json.loads((run / recipe['overrides']).read_text())['overrides']
    base = f'outputs/validation/overridden_{version}'
    files = {}
    for o in entries:
        data = files.setdefault(o['file'], copy.deepcopy(json.loads((run / o['file']).read_text())))
        rec, _ = _record(data, o.get('select'))
        cont, key, _ = _walk(rec, o['field'])
        cont[key] = o['value']
    moved = {f: f'{base}/{f}' for f in files}
    out = dict(recipe)
    inv_rel = recipe['buildings']
    inv = json.loads((run / inv_rel).read_text())
    if any(row.get('path') in moved for row in inv.get('objects', [])):
        inv = copy.deepcopy(inv)
        for row in inv['objects']:
            row['path'] = moved.get(row['path'], row['path'])
        files[inv_rel], moved[inv_rel] = inv, f'{base}/{inv_rel}'
    for f, data in files.items():
        p = run / moved[f]
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('x') as fh:
            json.dump(data, fh, indent=1)
    for k in ('vehicles', 'street', 'rear_road', 'buildings', 'composites'):
        if recipe.get(k) in moved:
            out[k] = moved[recipe[k]]
    report = {'producer': 'toolkit.overrides', 'overrides': recipe['overrides'], 'applied': entries, 'corrected_files': moved}
    return out, report
