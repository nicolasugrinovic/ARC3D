"""Run one agent trial: a fresh working folder, Codex non-interactive inside the sandbox, then the trial's record and
the rig's videos.

    python harness/agent_trial.py --sandbox --dry-run                        # what would run: command, paths, mounts
    python harness/agent_trial.py --sandbox                                  # the real trial (Codex, model and effort as configured)
    python harness/agent_trial.py --scene Town01_150_front --sandbox         # another scene of config/agent_trials.json
    python harness/agent_trial.py --scene nuscenes/front_cameras/scene-0553 --sandbox   # any scene, by its data folder
    python harness/agent_trial.py --without long_waits --sandbox             # an ablation (config/harness_versions.json)
    python harness/agent_trial.py --agent-cmd 'bash x.sh'                    # a stand-in agent (no Codex, no transcript)

A scene entry names its data folder (`dataset`, relative to the machine config's datasets_root) and may name the scene
(`name`, what the prompt and the guide say; default its key), the cameras with photos (`photo_cameras`: the others are
left out of the data, harness/scene_data.py --cameras), the bucket its inputs are read through (`outdoor3d`, default
data_01) and the scene's whole data (`rig_dataset`, never mounted): with --rig, after the agent, the harness renders
the other cameras of the rig from the delivered scene and makes a video per camera (harness/rig_render.py). Off by
default: the trial's videos are the agent's own, of the cameras with photos. Before the agent, the
scene's inputs (SAM 3 masks, selected views, SAM 3D assets) are made from its data folder when they are missing
(harness/scene_inputs/run.py). A scene not in config/agent_trials.json is given by its data folder (scene_from_folder).

One trial = one name, arc3d_trial_<NNN> (the roots from the machine config, toolkit/machine.py):
    <workspaces_root>/<name>/<name>/   working folder: AGENTS.md (the guide) + skills
                                       (agent/new_workspace.py; <name>/ holds nothing else)
    <projects_root>/<name>/            the agent's HDD project root
    <trials_root>/<name>/              records (the agent never sees them):
        prompt.txt, AGENTS.md, command.json, events.jsonl (codex --json), stderr.log, last_message.md, run.json,
        transcript.json, profile.json, record.json (tokens and wall time), rig/ (with --rig: the rig's renders, videos)
Steps: create the folders → launch the agent in the working folder → find the trial's Codex sessions → profile time and
tokens → with --rig, render the rig's other cameras from the delivered scene.
`--finish trials/<name>` writes the record (and with --rig the rig's videos) again from the records alone, without a new
agent run.
Service errors: an agent run that ends on an error of the model service is resumed where it left off, never restarted:
the same Codex session (`codex exec resume <thread>`), in the same sandbox, workspace and project, after a wait
(RESUME_WAITS_S), the waits not counted against the timeout; each resume is a line of resumes.jsonl and run.json.
`--resume trials/<name>` does the same for a trial whose launch already ended (or died), then finishes it again.
Codex runs with --approve-for-me (workspace-write sandbox, approvals by the automatic reviewer), the HDD project root
and the shared trial cache as extra writable folders, and the Blender MCP server switched off.
The Codex binary is pinned: config/agent_trials.json names its version, the machine config its path (`codex`); a
binary reporting another version is refused, `--codex PATH` runs another one on purpose (its version is recorded in
command.json). The model and the reasoning effort are config/agent_trials.json's (the paper's), or --model and
--effort.
Never through a paid API: Codex must be logged in with the ChatGPT account (subscription), and API-key variables are
removed from its environment.
--sandbox: the agent (Codex, or a stand-in) runs inside a bubblewrap sandbox that mounts only what the trial needs
(harness/sandbox.py), with a Codex home of its own in records/sandbox/ (only the login and the config copied in; the
sessions are read from there; a refreshed login is copied back). Codex's own sandbox stays on inside it. A Codex trial
must run with --sandbox; stand-ins may run without it.
"""
import argparse
import datetime as dt
import glob
import importlib.util
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'agent'))
import codex_transcripts as ct  # noqa: E402
import outdoor3d_inputs  # noqa: E402
import rig_render  # noqa: E402
import sandbox as sbx  # noqa: E402
from new_workspace import HDD_ROOT, HOME_ROOT, new_workspace, resolve, workspace_path  # noqa: E402
from outdoor3d_inputs import machine  # noqa: E402

TRIALS = machine.path('trials_root')
CONFIG = ROOT / 'config' / 'agent_trials.json'
SCENE_INPUTS = HERE / 'scene_inputs' / 'run.py'  # the scene's image inputs, made before the agent
SCENE_INPUTS_PYTHON = machine.get('scene_inputs_python')

API_KEY_VARS = ('OPENAI_API_KEY', 'CODEX_API_KEY', 'OPENAI_BASE_URL')
# Errors of the model service, not of the agent: the run is resumed after a wait (one wait per resume, then it stops).
RETRYABLE = re.compile(r'at capacity|rate.?limit|too many requests|try again|overloaded|stream disconnected|server error|'
                       r'service unavailable|bad gateway|gateway timeout|connection (reset|refused|closed)', re.I)
RESUME_WAITS_S = (300, 600, 1200, 1800)
RESUME_PROMPT = ('Your previous turn was cut off by an error of the model service, not by anything you did. Continue the '
                 'task from where you stopped: check what is already in the project (logs/, derived/, outputs/) and in '
                 'your subagents\' reports before redoing anything.')


def check_chatgpt_login(codex_home=os.path.expanduser('~/.codex')):
    """Refuse to run unless Codex uses the ChatGPT login (subscription), never an API key."""
    try:
        auth = json.loads(pathlib.Path(codex_home, 'auth.json').read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f'Codex login not readable ({e}); log in with ChatGPT first')
    if auth.get('auth_mode') != 'chatgpt' or auth.get('OPENAI_API_KEY'):
        raise SystemExit(f'Codex auth_mode is {auth.get("auth_mode")!r} (or an API key is stored): trials run only on the ChatGPT login')
    return auth['auth_mode']


def find_codex(setting, override=None):
    """The Codex binary a trial runs. The pinned one (setting {version}, its path the machine config's `codex`, or the
    setting's `path`), refused when its --version is not the pinned one; `override` (--codex PATH) runs another binary
    on purpose, its version recorded. 'auto' (the newest binary of the VS Code extension) and a plain path are also
    accepted."""
    if override:
        return str(override)
    if isinstance(setting, dict):
        path, want = setting.get('path') or machine.get('codex'), setting['version']
        if not os.path.isfile(path):
            raise ValueError(f'the pinned Codex {path} is missing (the machine config\'s codex)')
        got = _version(path) or ''
        if want not in got.split():
            raise ValueError(f'the pinned Codex {path} reports {got!r}, not {want}: refused (pass --codex PATH to run '
                             'another version on purpose)')
        return path
    if setting != 'auto':
        return setting
    found = sorted(glob.glob(os.path.expanduser('~/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex')),
                   key=os.path.getmtime)
    return found[-1] if found else shutil.which('codex')


def trial_name(n):
    return f'arc3d_trial_{n:03d}'


def next_name(roots):
    """The first trial name free in every root."""
    n = 1
    while any((pathlib.Path(r) / trial_name(n)).exists() for r in roots):
        n += 1
    return trial_name(n)


def code_version():
    """The repo's commit and whether tracked files differ from it."""
    git = lambda *a: subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {'commit': git('rev-parse', '--short', 'HEAD'), 'dirty': bool(git('status', '--porcelain', '--untracked-files=no'))}


def blender_mcp_off(codex_home=None):
    """['-c', 'mcp_servers.blender.enabled=false'] when the user's Codex config defines a Blender MCP server (the agent
    builds through the toolkit, never through it), else []: on a machine without one, the override would create a
    [mcp_servers.blender] table with no command or url, which Codex refuses ("invalid transport"). The config read is
    the one the sandbox copies in (sandbox.prepare_box), or $CODEX_HOME's outside it."""
    import tomllib
    home = pathlib.Path(codex_home or os.environ.get('CODEX_HOME') or sbx.CODEX_HOME)
    try:
        config = tomllib.loads((home / 'config.toml').read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return []
    return ['-c', 'mcp_servers.blender.enabled=false'] if 'blender' in config.get('mcp_servers', {}) else []


def codex_command(codex, cfg, workspace, project_root, cache, last_message, prompt):
    return [codex, 'exec', '--json', '--skip-git-repo-check', '-C', str(workspace), '--approve-for-me',
            '--add-dir', str(project_root), '--add-dir', str(cache), '-m', cfg['model'],
            '-c', f'model_reasoning_effort="{cfg["effort"]}"', *blender_mcp_off(),
            '-o', str(last_message), prompt]


def codex_resume_command(codex, cfg, tid, project_root, cache, last_message, prompt):
    """The interrupted session resumed with codex_command's settings (`exec resume` takes no -C, --add-dir or
    --approve-for-me: the working folder is the process's, the rest as config)."""
    roots = json.dumps([str(project_root), str(cache)])
    return [codex, 'exec', 'resume', '--json', '--skip-git-repo-check', '-m', cfg['model'],
            '-c', f'model_reasoning_effort="{cfg["effort"]}"', *blender_mcp_off(),
            '-c', 'approval_policy="on-request"', '-c', 'approvals_reviewer="auto_review"',
            '-c', 'sandbox_mode="workspace-write"', '-c', f'sandbox_workspace_write.writable_roots={roots}',
            '-o', str(last_message), tid, prompt]


def service_error(events_path):
    """The model-service error the agent run ended on (the last error after the last completed turn), else None."""
    last = None
    try:
        lines = open(events_path, errors='replace').readlines()
    except OSError:
        return None
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get('type') == 'turn.completed':
            last = None
        elif d.get('type') in ('error', 'turn.failed'):
            last = d.get('message') or (d.get('error') or {}).get('message') or ''
    return last if last and RETRYABLE.search(last) else None


# fail fast: a Codex that cannot run tools is stopped in seconds, not at its time limit
TOOL_ITEMS = ('command_execution', 'file_change', 'mcp_tool_call', 'collab_tool_call', 'web_search')
TOOL_ERROR = 'codex_core::tools::router: error='  # a tool call Codex could not run (stderr)
TOOL_ERRORS_MAX = 3  # this many, before any tool ran: the agent cannot work
FATAL = re.compile(r'fail closed', re.I)  # e.g. "Code Mode is unavailable ... Code mode will fail closed"
WATCH_S = 5


class AgentBroken(Exception):
    """The agent cannot work (its tools fail): stopped early (agent_health)."""


def agent_health(records):
    """'ok' once a tool ran, a reason the agent cannot work (Codex said its tools fail closed, or TOOL_ERRORS_MAX tool
    calls failed before any ran), else None (too early to tell)."""
    fatal = None
    try:
        with open(records / 'events.jsonl', errors='replace') as f:
            for line in f:
                try:
                    item = json.loads(line).get('item') or {}
                except ValueError:
                    continue
                if item.get('type') in TOOL_ITEMS and item.get('status') != 'in_progress':
                    return 'ok'
                if item.get('type') == 'error' and FATAL.search(item.get('message') or ''):
                    fatal = item['message']
    except OSError:
        pass
    if fatal:
        return f'Codex cannot run tools: {fatal[:400]}'
    try:
        errors = [l.strip() for l in open(records / 'stderr.log', errors='replace') if TOOL_ERROR in l]
    except OSError:
        errors = []
    if len(errors) >= TOOL_ERRORS_MAX:
        return f'{len(errors)} tool calls failed and none ran: {errors[0][-400:]}'
    return None


def stderr_tail(records, n=5):
    try:
        lines = [l.rstrip() for l in open(records / 'stderr.log', errors='replace') if l.strip()]
    except OSError:
        return ''
    return ' | '.join(lines[-n:])[-600:]


class TrialStopped(BaseException):
    """The trial's launcher was told to stop (SIGTERM, SIGHUP: the parallel launcher or the user): the agent is ended
    and the cleanup of a normal end runs (the login returned, its copy deleted)."""


def _stop(signum, frame):
    raise TrialStopped(f'stopped by signal {signum}')


def _on_stop(handler):
    """Install `handler` for SIGTERM and SIGHUP (main thread only); returns the earlier handlers."""
    try:
        return {s: signal.signal(s, handler) for s in (signal.SIGTERM, signal.SIGHUP)}
    except ValueError:  # not the main thread: the caller's own signals apply
        return {}


def _end(proc):
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        return proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        return proc.wait()


def _wait(proc, records, budget_s, watch):
    """proc's exit code; with `watch`, until a tool ran, agent_health every WATCH_S: AgentBroken (the agent ended) if
    it cannot work."""
    deadline = time.monotonic() + max(budget_s, 1)
    while watch:
        try:
            return proc.wait(timeout=max(min(WATCH_S, deadline - time.monotonic()), 0.01))
        except subprocess.TimeoutExpired:
            if time.monotonic() >= deadline:
                raise
        health = agent_health(records)
        if health == 'ok':
            break
        if health:
            _end(proc)
            raise AgentBroken(health)
    return proc.wait(timeout=max(deadline - time.monotonic(), 0.01))


def _run_agent(cmd, ws, env, records, mode, budget_s, watch=False):
    """One agent process (the first run or a resume): its events and stderr appended in mode 'a'. (exit code, timed out).
    Stopped (TrialStopped), it ends the agent's process group before passing the stop on. With `watch` (Codex), an agent
    that cannot run tools is ended at once (AgentBroken)."""
    with open(records / 'events.jsonl', mode) as out, open(records / 'stderr.log', mode) as err:
        proc = subprocess.Popen(cmd, cwd=ws, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            return _wait(proc, records, budget_s, watch), False
        except TrialStopped:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                return proc.wait(timeout=30), True
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                return proc.wait(), True


def _resume_loop(records, rc, timed_out, budget_left, make_resume, env, ws, agent_cmd, done=0, sleep=time.sleep):
    """Resume the agent while its run ends on a service error (RESUME_WAITS_S). Returns (exit code, timed out, resumes)."""
    resumes = []
    while not timed_out and done + len(resumes) < len(RESUME_WAITS_S):
        why = service_error(records / 'events.jsonl')
        tid = 'stand-in' if agent_cmd else thread_id(records / 'events.jsonl')
        if not why or not tid:
            break
        wait = RESUME_WAITS_S[done + len(resumes)]
        row = {'n': done + len(resumes) + 1, 'after_exit': rc, 'error': why[:300], 'thread': tid, 'wait_s': wait,
               'at': dt.datetime.now(dt.timezone.utc).isoformat()}
        with open(records / 'resumes.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')
        sleep(wait)
        t = time.monotonic()
        rc, timed_out = _run_agent(make_resume(tid), ws, dict(env, TRIAL_RESUME=str(row['n'])), records, 'a', budget_left,
                                   watch=not agent_cmd)
        budget_left -= time.monotonic() - t
        row.update(exit_code=rc, timed_out=timed_out, agent_s=round(time.monotonic() - t))
        resumes.append(row)
    return rc, timed_out, resumes


def thread_id(events_path):
    for line in open(events_path):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get('type') == 'thread.started':
            return d.get('thread_id')
    return None


def scene_from_folder(folder):
    """A scene given by its data folder (absolute, or relative to the machine config's datasets_root) instead of a key
    of config/agent_trials.json: named after the folder, its inputs' scene the one its scene table names, read through
    the bucket the pre-processing writes for its dataset (harness/scene_inputs/run.py). No whole-rig folder, so no
    --rig render. None when the folder holds no scene table."""
    spec = importlib.util.spec_from_file_location('scene_inputs_run', SCENE_INPUTS)
    pre = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pre)
    folder = machine.data_path(folder)
    table = folder / pre.VERSION / 'scene.json'
    if not table.is_file():
        return None
    scene = json.loads(table.read_text())[0]['name']  # the inputs' folder name (outdoor3d_inputs.scene_name)
    return {'name': folder.name, 'dataset': str(folder), 'scene_id': re.sub(r'^scene-(\d{4})$', r'scene_\1', scene),
            'outdoor3d': pre.default_bucket(folder)}


def scene_config(cfg, scene):
    """A scene of config/agent_trials.json with its data folders (`dataset`, `rig_dataset`) as absolute paths (they
    are relative to the machine config's datasets_root), or a scene given by its data folder (scene_from_folder)."""
    if scene not in cfg['scenes']:
        sc = scene_from_folder(scene)
        if sc is None:
            raise ValueError(f'unknown scene {scene!r}: neither a scene of config/agent_trials.json '
                             f'({sorted(cfg["scenes"])}) nor a data folder with v1.0-trainval/scene.json')
        return sc
    sc = dict(cfg['scenes'][scene])
    for key in ('dataset', 'rig_dataset'):
        if sc.get(key):
            sc[key] = str(machine.data_path(sc[key]))
    return sc


def scene_inputs(sc, bucket, make=True, gpus=None, count=None):
    """The scene's image inputs (SAM 3 masks, selected views, SAM 3D assets) are made by the harness from its data
    folder, before the agent starts and outside its sandbox (harness/scene_inputs/run.py: outdoor3D's image stages,
    ported), into the machine config's inputs_root: made now when missing (`make`), else reported. Never made where
    the machine config says the inputs were made otherwise (make_scene_inputs false: outdoor3D's own, which have no
    record). A scene with `scene_inputs: false` reads inputs made otherwise and gets None. On at most `count` GPUs
    (default the scene's `scene_inputs_gpus`, else 3), and with `gpus` (the trial's, e.g. '2,3') only among those."""
    if not sc.get('scene_inputs', True):
        return None
    record = outdoor3d_inputs.scene_dirs(sc['scene_id'], bucket)['03_assets'] / 'scene_inputs.json'
    count = int(count or sc.get('scene_inputs_gpus', 3))
    if not record.is_file() and make and machine.flag('make_scene_inputs'):
        on = f' on GPUs {gpus}' if gpus else ''
        print(f'[scene_inputs] making {bucket} for {sc["scene_id"]} before the agent (at most {count} GPUs{on}, '
              'about an hour)', flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus)) if gpus else None  # the stages keep to these GPUs
        subprocess.run([SCENE_INPUTS_PYTHON, str(SCENE_INPUTS), '--dataset', sc['dataset'], '--bucket', bucket,
                        '--gpus', str(count)], check=True, env=env)
    return {'record': str(record), 'made': record.is_file(), 'gpus': count, 'on': gpus}


def run_trial(step='e2e', name=None, prompt=None, agent_cmd=None, timeout_min=None, dry_run=False,
              home_root=HOME_ROOT, hdd_root=HDD_ROOT, trials_root=TRIALS, sessions_dir=ct.SESSIONS,
              harness=None, with_=(), without=(), scene=None, sandbox=False, sandbox_ro=(), codex=None,
              gpus=None, siblings=(), barrier=None, model=None, effort=None, rig=False, inputs_gpus=None):
    """One trial. Run side by side with others (harness/launch_parallel.py): `gpus` pins it to those GPUs (ASTRA_GPUS,
    for the toolkit's tools and the harness's renders); `siblings` names the other trials; with `barrier` (a folder
    shared by the set) it finishes only once every sibling's agent has ended, so the harness's renders never run beside
    another trial's agent. `model`, `effort`: instead of config/agent_trials.json's (the paper's)."""
    cfg = json.loads(CONFIG.read_text())
    cfg.update({k: v for k, v in (('model', model), ('effort', effort)) if v})
    if gpus:
        os.environ['ASTRA_GPUS'] = str(gpus)
    scene = scene or cfg['scene']
    sc = scene_config(cfg, scene)
    version, features = resolve(harness, with_, without)
    hv = {'version': version, 'features': features, **code_version(), 'toolkit': str(ROOT)}
    st = cfg['steps'][str(step)]
    trials_root = pathlib.Path(trials_root)
    name = name or next_name([home_root, hdd_root, trials_root])
    ws, proj_root = workspace_path(name, home_root), pathlib.Path(hdd_root) / name
    records, cache = trials_root / name, trials_root / '_runtime_cache'
    box = records / 'sandbox'  # the sandboxed agent's own folder: its Codex home, /tmp and last message
    last = box / 'last_message.md' if sandbox else records / 'last_message.md'
    bucket = sc.get('outdoor3d', outdoor3d_inputs.DEFAULT_BUCKET)
    inputs = scene_inputs(sc, bucket, make=not dry_run, gpus=gpus, count=inputs_gpus)  # made by the harness
    named = sc.get('name', scene)  # what the prompt and the guide call the scene
    prompt = prompt or f'{cfg["prompt"].format(scene=named, dataset=sc["dataset"])}. {st["suffix"]}'
    timeout_min = timeout_min or st['timeout_min']
    max_rounds = sc.get('max_rounds', st.get('max_rounds'))  # the build-audit-fix rounds allowed
    codex = find_codex(cfg['codex'], codex)
    if sandbox_ro and not agent_cmd:
        raise ValueError('sandbox_ro is for scripted stand-ins only: a Codex trial sees nothing but what the sandbox mounts')
    mounts = sbx.mounts(ws.parent, proj_root, cache, box, hv['toolkit'], sc['dataset'], sc['scene_id'], bucket,
                        codex, sandbox_ro) if sandbox else None
    make_cmd = lambda pr: (lambda c: sbx.wrap(c, mounts, ws) if sandbox else c)(  # noqa: E731
        ['bash', '-c', agent_cmd] if agent_cmd else codex_command(codex, cfg, ws, proj_root, cache, last, pr))
    make_resume = lambda tid: (lambda c: sbx.wrap(c, mounts, ws) if sandbox else c)(  # noqa: E731
        ['bash', '-c', agent_cmd] if agent_cmd else codex_resume_command(codex, cfg, tid, proj_root, cache, last, RESUME_PROMPT))
    cmd = make_cmd(prompt)
    fill = {'workspace': str(ws), 'trial_home': str(ws.parent), 'project_root': str(proj_root), 'records': str(records),
            'cache': str(cache), 'dataset': sc['dataset'], 'photos': sc['dataset']}
    if dry_run:
        return {'name': name, 'scene': scene, 'command': cmd, 'paths': fill, 'harness': hv,
                'outdoor3d': outdoor3d_inputs.buckets(bucket), 'model': cfg['model'], 'effort': cfg['effort'],
                'photo_cameras': sc.get('photo_cameras'), 'rig_dataset': sc.get('rig_dataset'), 'rig': bool(rig),
                'scene_inputs': inputs,
                'sandbox': [f'{k} {d}' for k, _, d in mounts] if sandbox else None,
                'timeout_min': timeout_min, 'codex_version': _version(codex) if not agent_cmd else None,
                'gpus': gpus, 'siblings': list(siblings), 'max_rounds': max_rounds}

    if not sandbox and not agent_cmd:
        raise ValueError('a Codex trial runs inside the sandbox only (--sandbox)')
    login = None if agent_cmd else check_chatgpt_login()
    records.mkdir(parents=True)
    cache.mkdir(exist_ok=True)
    if sandbox:
        sbx.prepare_box(box)
    made = new_workspace(name, home_root, hdd_root, features, named,
                         outdoor3d=outdoor3d_inputs.buckets(bucket) if bucket != outdoor3d_inputs.DEFAULT_BUCKET else None,
                         max_rounds=max_rounds)
    (records / 'prompt.txt').write_text(prompt + '\n')
    shutil.copy(ws / 'AGENTS.md', records / 'AGENTS.md')
    (records / 'command.json').write_text(json.dumps({'command': cmd, 'cwd': str(ws), 'harness': hv,
                                                      'env': {'ASTRA_CACHE': str(cache), **({'ASTRA_GPUS': str(gpus)} if gpus else {})},
                                                      'parallel': {'siblings': list(siblings), 'barrier': str(barrier) if barrier else None},
                                                      'codex_version': None if agent_cmd else _version(codex),
                                                      'sandbox': mounts, 'scene_inputs': inputs}, indent=1))

    login_returned = False
    earlier = _on_stop(_stop)  # a stop ends the agent and still cleans up
    stopped = agent_error = None
    try:
        t0 = dt.datetime.now(dt.timezone.utc)
        env = {k: v for k, v in os.environ.items() if k not in API_KEY_VARS}
        env['ASTRA_CACHE'] = str(cache)
        if sandbox:  # the trial's own Codex home; host temp folders do not exist inside
            env.update(CODEX_HOME=str(box / 'codex_home'), TMPDIR='/tmp', TMP='/tmp', TEMP='/tmp')
        if agent_cmd:  # what a stand-in needs to know; Codex finds it from the guide and writes -o itself
            env.update(TRIAL_WORKSPACE=str(ws), TRIAL_PROJECT_ROOT=str(proj_root), TRIAL_LAST_MESSAGE=str(last))
        m0 = time.monotonic()
        rc, timed_out = _run_agent(cmd, ws, env, records, 'w', timeout_min * 60, watch=not agent_cmd)
        rc, timed_out, resumes = _resume_loop(records, rc, timed_out, timeout_min * 60 - (time.monotonic() - m0), make_resume,
                                              env, ws, agent_cmd)
        t1 = dt.datetime.now(dt.timezone.utc)
    except TrialStopped as e:
        stopped, t1 = str(e), dt.datetime.now(dt.timezone.utc)
        t0 = locals().get('t0', t1)
        rc, timed_out, resumes = None, False, []
    except AgentBroken as e:
        agent_error, t1 = str(e), dt.datetime.now(dt.timezone.utc)
        rc, timed_out, resumes = None, False, []
    finally:
        if sandbox:
            if last.is_file():
                shutil.copy(last, records / 'last_message.md')
            login_returned = sbx.return_login(box)
            sbx.drop_login(box)
        for s, h in earlier.items():
            signal.signal(s, h)
    if not stopped and not agent_error and not agent_cmd and not thread_id(records / 'events.jsonl'):
        agent_error = f'Codex never started a session (exit {rc}): {stderr_tail(records) or "no output"}'
    (records / 'run.json').write_text(json.dumps({
        'name': name, 'step': str(step), 'workspace': str(ws), 'trial_home': str(ws.parent), 'project_root': str(proj_root),
        'start': t0.isoformat(),
        'end': t1.isoformat(), 'exit_code': rc, 'timed_out': timed_out, 'agent_cmd': agent_cmd, 'codex': codex,
        'login': login, 'marker': made['marker'], 'harness': hv,
        'scene': scene, 'dataset': sc['dataset'], 'scene_id': sc['scene_id'], 'outdoor3d': bucket, 'photos': fill['photos'],
        'photo_cameras': sc.get('photo_cameras'), 'rig_dataset': sc.get('rig_dataset'), 'rig': bool(rig),
        'model': cfg['model'], 'effort': cfg['effort'],
        'sandbox': {'mounts': mounts, 'login_returned': login_returned} if sandbox else None,
        'sessions_dir': str(box / 'codex_home' / 'sessions') if sandbox else None, 'resumes': resumes,
        'timeout_min': timeout_min, 'gpus': gpus, 'siblings': list(siblings), 'max_rounds': max_rounds,
        'stopped': stopped, 'agent_error': agent_error}, indent=1))
    if stopped:  # not finished: the user or the parallel launcher stopped it
        return {'name': name, 'stopped': stopped}
    if barrier:
        wait_for_siblings(barrier, name, siblings, records, (timeout_min + 30) * 60)
    return finish(records, sessions_dir)


def wait_for_siblings(barrier, name, siblings, records, limit_s, poll_s=30):
    """Mark this trial's agent as ended in the shared barrier folder, then wait until every sibling's has (or `limit_s`
    passes: a sibling the parallel launcher saw end is marked by it too). Writes records/parallel.json."""
    barrier = pathlib.Path(barrier)
    barrier.mkdir(parents=True, exist_ok=True)
    (barrier / f'{name}.agent_done').write_text(dt.datetime.now(dt.timezone.utc).isoformat() + '\n')
    t0 = time.monotonic()
    waiting = [s for s in siblings if not (barrier / f'{s}.agent_done').exists()]
    while waiting and time.monotonic() - t0 < limit_s:
        time.sleep(poll_s)
        waiting = [s for s in siblings if not (barrier / f'{s}.agent_done').exists()]
    (records / 'parallel.json').write_text(json.dumps({'siblings': list(siblings), 'barrier': str(barrier),
                                                       'waited_s': round(time.monotonic() - t0), 'still_running': waiting}, indent=1))


def resume_trial(records, sessions_dir=ct.SESSIONS, waits=True):
    """Resume a trial whose launch already ended on a service error (or died): the same session, sandbox, workspace and
    project (command.json, run.json), with the time left of its timeout; then finishes it again."""
    records = pathlib.Path(records)
    run, command = json.loads((records / 'run.json').read_text()), json.loads((records / 'command.json').read_text())
    cfg = json.loads(CONFIG.read_text())
    cfg.update({k: run[k] for k in ('model', 'effort') if run.get(k)})  # as the trial was launched
    if run['agent_cmd']:
        raise ValueError('--resume is for Codex trials')
    why = service_error(records / 'events.jsonl')
    tid = thread_id(records / 'events.jsonl')
    if not why or not tid:
        raise ValueError(f'{records.name} did not end on a service error (last error: {why}; thread {tid}): nothing to resume')
    done = len(run.get('resumes') or [])
    ws, proj_root, box = pathlib.Path(run['workspace']), pathlib.Path(run['project_root']), records / 'sandbox'
    cache, mounts = records.parent / '_runtime_cache', command['sandbox']
    last = box / 'last_message.md' if mounts else records / 'last_message.md'
    if mounts:
        sbx.prepare_box(box)  # the login as the launch returned it (a refresh token is used once)
    used = (dt.datetime.fromisoformat(run['end']) - dt.datetime.fromisoformat(run['start'])).total_seconds()
    used -= sum(r['wait_s'] for r in run.get('resumes') or [])
    timeout_min = run.get('timeout_min') or cfg['steps'][run['step']]['timeout_min']
    make_resume = lambda t: (lambda c: sbx.wrap(c, mounts, ws) if mounts else c)(  # noqa: E731
        codex_resume_command(run['codex'], cfg, t, proj_root, cache, last, RESUME_PROMPT))
    env = {k: v for k, v in os.environ.items() if k not in API_KEY_VARS}
    env['ASTRA_CACHE'] = str(cache)
    if mounts:
        env.update(CODEX_HOME=str(box / 'codex_home'), TMPDIR='/tmp', TMP='/tmp', TEMP='/tmp')
    earlier = _on_stop(_stop)
    try:
        try:
            rc, timed_out, resumes = _resume_loop(records, run['exit_code'], False, timeout_min * 60 - used, make_resume,
                                                  env, ws, None, done, time.sleep if waits else (lambda s: None))
        except AgentBroken as e:
            run['agent_error'], rc, timed_out, resumes = str(e), None, False, []
    finally:
        if mounts:
            if last.is_file():
                shutil.copy(last, records / 'last_message.md')
            sbx.return_login(box)
            sbx.drop_login(box)
        for s_, h in earlier.items():
            signal.signal(s_, h)
    run.update(end=dt.datetime.now(dt.timezone.utc).isoformat(), exit_code=rc, timed_out=timed_out,
               resumes=(run.get('resumes') or []) + resumes)
    (records / 'run.json').write_text(json.dumps(run, indent=1))
    return finish(records, sessions_dir)


def project(run):
    """The trial's project folder (<project root>/<scene id>_<date>), or None unless there is exactly one."""
    root = pathlib.Path(run['project_root'])
    found = sorted(p for p in root.glob(f'{run["scene_id"]}_*') if p.is_dir()) if root.is_dir() else []
    return found[0] if len(found) == 1 else None


def rig_videos(run, records):
    """The rig's other cameras rendered from the delivered scene and a video per camera (harness/rig_render.py), for a
    scene with `rig_dataset` in a trial run with --rig; a summary, or why there is none."""
    if not run.get('rig_dataset') or not run.get('rig'):
        return None
    proj = project(run)
    if proj is None or not any((proj / 'outputs/inventory').glob('delivery_v*.json')):
        return {'error': f'no delivered project under {run["project_root"]}'}
    try:
        return rig_render.make(proj, run['rig_dataset'], pathlib.Path(records) / 'rig')
    except Exception as e:  # the trial's own delivery stands either way
        return {'error': f'{type(e).__name__}: {str(e)[:300]}'}


def finish(records, sessions_dir=ct.SESSIONS, rig=None):
    """(Re)write a finished trial's record from its records: its Codex sessions, time and tokens (record.json), and the
    rig's videos if the trial was run with --rig (`rig`: True or False instead)."""
    records = pathlib.Path(records)
    run = json.loads((records / 'run.json').read_text())
    if rig is not None:
        run['rig'] = rig
    t0, t1 = dt.datetime.fromisoformat(run['start']), dt.datetime.fromisoformat(run['end'])
    agent_cmd = run['agent_cmd']

    tid = None if agent_cmd else thread_id(records / 'events.jsonl')
    sessions_dir = run.get('sessions_dir') or sessions_dir  # a sandboxed trial's Codex home is its own
    sessions = ct.find_sessions(tid, sessions_dir, since=t0) if tid else []
    prof = ct.profile(sessions)
    cmds = ct.commands(sessions)
    loaded = ct.guide_loaded(sessions, run['marker']) if sessions else None
    (records / 'transcript.json').write_text(json.dumps({'thread': tid, 'sessions': sessions, 'guide_loaded': loaded,
                                                         'toolkit_commands': cmds}, indent=1))
    (records / 'profile.json').write_text(json.dumps(prof, indent=1))
    root_ctx = next((s for s in prof['sessions'] if s['role'] == 'root'), {})
    rig = None if run.get('agent_error') else rig_videos(run, records)
    record = {
        'name': run['name'], 'step': run['step'], 'records': str(records), 'workspace': run['workspace'],
        'project_root': run['project_root'], 'start': run['start'], 'wall_min': round((t1 - t0).total_seconds() / 60, 2),
        'exit_code': run['exit_code'], 'timed_out': run['timed_out'],
        'agent': 'stand-in: ' + agent_cmd if agent_cmd else {'codex': run['codex'], 'login': run['login'],
                                                             'model': root_ctx.get('model'), 'effort': root_ctx.get('effort'),
                                                             'sandbox': root_ctx.get('sandbox'), 'approval': root_ctx.get('approval')},
        'thread': tid, 'sessions': len(sessions), 'tokens_total': prof['tokens_total'], 'tokens_by_group': prof['tokens_by_group'],
        'tool_calls': prof['tool_calls'], 'guide_loaded': loaded, 'harness': run.get('harness'),
        'rig': rig and ({k: rig[k] for k in ('videos', 'video_files', 'cameras', 'rendered_cameras') if k in rig}
                        if 'error' not in rig else rig),
        'agent_error': run.get('agent_error'),
    }
    (records / 'record.json').write_text(json.dumps(record, indent=1))
    return record


def _version(codex):
    try:
        return subprocess.run([codex, '--version'], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--step', default='e2e', choices=['e2e'])
    ap.add_argument('--finish', metavar='RECORDS', help="write a finished trial's record (and with --rig the rig's videos) again from its records (no new run)")
    ap.add_argument('--rig', action='store_true', help="after the agent, also render the rig's other cameras (rig_dataset: "
                    "nuScenes' back cameras) from the delivered scene, with a video per camera; off: the trial's videos are "
                    "the agent's own, of the cameras with photos")
    ap.add_argument('--resume', metavar='RECORDS', help='resume a trial that ended on a service error (same session), then finish it')
    ap.add_argument('--name')
    ap.add_argument('--prompt', help='replace the configured prompt (user prompt + suffix)')
    ap.add_argument('--agent-cmd', help='stand-in agent: a shell command run in the working folder instead of Codex')
    ap.add_argument('--timeout-min', type=float)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--harness', help='harness version (config/harness_versions.json; default: its "default")')
    ap.add_argument('--with', dest='with_', nargs='+', default=[], help='add features to the version (ablation)')
    ap.add_argument('--without', nargs='+', default=[], help='leave features of the version out (ablation)')
    ap.add_argument('--scene', help='a scene of config/agent_trials.json (default: its "scene"), or a data folder '
                    '(absolute, or relative to the machine config\'s datasets_root)')
    ap.add_argument('--codex', metavar='PATH', help='run this Codex binary instead of the pinned one (the machine config\'s '
                    'codex), on purpose; its version is recorded')
    ap.add_argument('--model', help='the model instead of config/agent_trials.json\'s (the paper\'s: gpt-6-astra)')
    ap.add_argument('--effort', help='the reasoning effort instead of config/agent_trials.json\'s (the paper\'s: ultra)')
    ap.add_argument('--sandbox', action='store_true', help='run the agent inside the bubblewrap sandbox (harness/sandbox.py); required for Codex')
    ap.add_argument('--gpus', help='pin the trial to these GPUs, e.g. 2,3 (ASTRA_GPUS; trials side by side)')
    ap.add_argument('--inputs-gpus', type=int, help="GPUs used at most to make the scene's inputs when they are "
                    "missing (default 3; with --gpus, only among those)")
    ap.add_argument('--siblings', nargs='*', default=[], help='the other trials run side by side')
    ap.add_argument('--barrier', help="a folder shared by trials run side by side: finish only once every sibling's agent has ended")
    a = ap.parse_args()
    if a.finish:
        r = finish(a.finish, rig=True if a.rig else None)
    elif a.resume:
        r = resume_trial(a.resume)
    else:
        r = run_trial(a.step, a.name, a.prompt, a.agent_cmd, a.timeout_min, a.dry_run, harness=a.harness, with_=a.with_,
                      without=a.without, scene=a.scene, sandbox=a.sandbox, codex=a.codex,
                      gpus=a.gpus, siblings=a.siblings, barrier=a.barrier, model=a.model, effort=a.effort, rig=a.rig,
                      inputs_gpus=a.inputs_gpus)
    print(json.dumps(r, indent=1))
    if isinstance(r, dict) and r.get('agent_error'):
        sys.exit(f'agent_trial: the trial failed: {r["agent_error"]}')


if __name__ == '__main__':
    machine.toolkit_bin_on_path()  # ffmpeg for the rig's videos, and for the agent (its PATH is inherited)
    main()
