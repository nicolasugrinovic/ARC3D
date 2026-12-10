"""requests: the agent's toolkit requests, logs/toolkit_requests.json (feature toolkit_requests).

An object no street kind, building parameter or composite part can express, or one the agent could only build roughly
from the parts there are, is recorded here besides the README's limitations (guide section 8), for later toolkit
versions to build:

    {"requests": [{"id": "<unique>", "object": "<what it is>", "where": "<where in the scene>",
                   "seen_in": ["CAM_FRONT/012", ...], "missing": "<what no kind, part or parameter expresses>",
                   "tried": "<what the agent built or tried instead>"}]}

Read only here: the agent writes the file directly.
"""
import json
import pathlib
import re

FILE = 'logs/toolkit_requests.json'
FIELDS = ('id', 'object', 'where', 'seen_in', 'missing', 'tried')
VIEW = re.compile(r'CAM_[A-Z_]+/\d+')


class RequestsError(ValueError):
    pass


def load(project):
    """The project's requests ([] without the file); RequestsError for a file that is not in the format."""
    path = pathlib.Path(project) / FILE
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text())
    except ValueError as e:
        raise RequestsError(f'{FILE} is not JSON ({e})') from None
    items = data.get('requests') if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise RequestsError(f'{FILE} needs {{"requests": [...]}}')
    ids = set()
    for i, r in enumerate(items):
        if not isinstance(r, dict):
            raise RequestsError(f'{FILE} requests[{i}] is not an object')
        missing = [k for k in FIELDS if not r.get(k)]
        if missing:
            raise RequestsError(f'{FILE} requests[{i}] {r.get("id", "?")} lacks {missing}')
        if r['id'] in ids:
            raise RequestsError(f'{FILE} requests[{i}]: id {r["id"]} repeated')
        ids.add(r['id'])
        if not (isinstance(r['seen_in'], list) and all(isinstance(v, str) and VIEW.fullmatch(v) for v in r['seen_in'])):
            raise RequestsError(f'{FILE} requests[{i}] {r["id"]}: seen_in is a list of views like CAM_FRONT/012')
    return items
