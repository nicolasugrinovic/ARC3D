"""bypass: the agent's record of toolkit steps it did with its own scripts (logs/bypasses.json, guide section 8).

    {"bypasses": [{"id": "audit_v003", "step": "audit",
                   "command": "astra audit --run ... --blend outputs/scene_0103_v003.blend ... --version audit_v003",
                   "error": "exit 143 (killed), no audit summary",
                   "attempts": ["audit_v003: next to a preview render, exit 143", "audit_v003_retry: alone, exit 143"],
                   "instead": "what was done instead", "outputs": ["derived/..."],
                   "blend": "outputs/scene_0103_v003.blend", "audit_tag": "audit_v003"}]}

The agent writes the file directly. A bypass is allowed only after at least two attempts with the toolkit. An audit
bypass names the scene it covers (`blend`) and may name an interrupted audit (`audit_tag`) whose part reports deliver
then uses. render and deliver take an audit bypass with --bypassed <id> in place of a passed audit; seal refuses a README
that does not name every bypass id.
"""
import json
import pathlib

PATH = 'logs/bypasses.json'
FIELDS = ('id', 'step', 'command', 'error', 'attempts', 'instead', 'outputs')
MIN_ATTEMPTS = 2


class BypassError(RuntimeError):
    pass


def load(run):
    """Every bypass in RUN/logs/bypasses.json ([] without the file), or BypassError listing what is wrong."""
    path = pathlib.Path(run) / PATH
    if not path.is_file():
        return []
    try:
        entries = json.loads(path.read_text())['bypasses']
    except (ValueError, KeyError, TypeError) as e:
        raise BypassError(f'{PATH} is not {{"bypasses": [...]}}: {type(e).__name__}: {e}')
    problems, seen = [], set()
    for i, b in enumerate(entries):
        name = b.get('id', f'entry {i}') if isinstance(b, dict) else f'entry {i}'
        if not isinstance(b, dict):
            problems.append(f'{name}: not an object')
            continue
        missing = [f for f in FIELDS if f != 'outputs' and not b.get(f)]
        if missing:
            problems.append(f'{name}: missing or empty {missing}')
        if not (isinstance(b.get('attempts'), list) and len(b['attempts']) >= MIN_ATTEMPTS):
            problems.append(f'{name}: attempts must list at least {MIN_ATTEMPTS} tries with the toolkit')
        if not isinstance(b.get('outputs'), list):
            problems.append(f'{name}: outputs must be a list of files (empty if it made none)')
        if b.get('step') == 'audit' and not b.get('blend'):
            problems.append(f'{name}: an audit bypass names the scene it covers in "blend"')
        if b.get('id') in seen:
            problems.append(f'{name}: id used twice')
        seen.add(b.get('id'))
    if problems:
        raise BypassError(f'{PATH}: ' + '; '.join(problems) + ' (format: toolkit/bypass.py, guide section 8)')
    return entries


def require(run, bypass_id, step, blend=None):
    """The bypass `bypass_id` for `step` (and, for an audit, this exact .blend), or BypassError."""
    run = pathlib.Path(run)
    found = {b['id']: b for b in load(run)}
    if bypass_id not in found:
        raise BypassError(f'no bypass {bypass_id!r} in {PATH} (ids: {sorted(found) or "none"}); record it first (guide section 8)')
    b = found[bypass_id]
    if b['step'] != step:
        raise BypassError(f'bypass {bypass_id!r} is for step {b["step"]!r}, not {step!r}')
    if blend is not None and (run / b['blend']).resolve() != (run / blend).resolve():
        raise BypassError(f'bypass {bypass_id!r} covers {b["blend"]}, not {blend}: record a bypass for this scene')
    return b
