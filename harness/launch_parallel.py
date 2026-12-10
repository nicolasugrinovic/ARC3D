"""E2e trials side by side, each with its own name and GPUs.

    python harness/launch_parallel.py \
        --trial scene-0103_front:2,3 --trial Town01_150_front:4,5 --trial kitti360_0009_02890_02996:6,7    # scene:gpus
    python harness/launch_parallel.py --trial scene-0103_front+photo_ground~sky_hdri:0    # switches on (+) and off (~)
    python harness/launch_parallel.py --trial nuscenes/front_cameras/scene-0553:0    # any scene, by its data folder
    ... --dry-run                     # each trial's dry run (names, GPUs, sandbox), nothing started
    ... --agent-cmd 'bash x.sh'       # stand-in agents instead of Codex (tests)

What it does, in order:
  1. refuses before anything starts: an unknown scene, a GPU twice, a scene twice whose inputs are still to be made
     (scenes whose inputs are there may repeat: reproducibility rounds), a switch the version does not
     offer, or (with Codex) no ChatGPT login; a trial's switches (the version's `switches`: `+name` turns one on,
     `~name` off) go to agent_trial.py's --with and --without;
  2. gives every trial its name first (the next free e2e numbers), so two launches never take the same one;
  3. starts the trials one after the other, `--stagger-s` apart (default 60 s), each an ordinary agent_trial.py run with
     --sandbox, --gpus (the toolkit then keeps to those GPUs), --siblings (the other trials of the set) and --barrier
     (a shared folder: each trial finishes, its rig render included, only once every agent of the set has ended);
  4. watches them: a trial that fails within EARLY_S of its start (the sandbox, the login, the setup: what would fail
     the others too) stops the others (SIGTERM; their launchers stop Codex and return the login); a trial that ends is
     marked in the barrier folder, so the others never wait for one that ended without marking;
  5. writes status.json in its own folder under OUT_ROOT and prints one line per event.
Times are printed in Eastern Time.
"""
import argparse
import datetime as dt
import json
import pathlib
import re
import signal
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent_trial as at  # noqa: E402

OUT_ROOT = at.machine.path('projects_root').parent / 'arc3d_parallel'  # beside the projects, not among them
EARLY_S = 300  # a trial failing this soon failed on what the others share (sandbox, login, setup)
ET = dt.timezone(dt.timedelta(hours=-5), 'EST')
try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo('America/New_York')  # the user's clock
except ImportError:
    pass


def now():
    return dt.datetime.now(ET).strftime('%Y-%m-%d %H:%M:%S ET')


def say(msg):
    print(f'{now()}  {msg}', flush=True)


def parse_trials(specs):
    trials = []
    for s in specs:
        scene, _, gpus = s.rpartition(':')
        scene, *marks = re.split(r'([+~])', scene)
        names = marks[1::2]
        if not scene or not all(g.strip().isdigit() for g in gpus.split(',')) or not all(names):
            raise SystemExit(f'--trial {s!r}: expected scene[+switch][~switch]:gpus (e.g. scene-0103_front+photo_ground:2,3)')
        trials.append({'scene': scene, 'with': [w for m, w in zip(marks[::2], names) if m == '+'],
                       'without': [w for m, w in zip(marks[::2], names) if m == '~'],
                       'gpus': ','.join(g.strip() for g in gpus.split(','))})
    return trials


def refuse(trials, scenes, switches=()):
    """Every reason not to start, before anything starts. `switches`: those the version offers (its `switches`). A
    scene is a key of config/agent_trials.json or a data folder (agent_trial.scene_config)."""
    cfg, found, problems = {'scenes': scenes}, {}, []
    for t in trials:
        try:
            found[t['scene']] = at.scene_config(cfg, t['scene'])
        except ValueError:
            problems.append(f'unknown scene {t["scene"]}')
    problems += [f'{t["scene"]}: no switch {w} in this version (its switches: {list(switches)})'
                 for t in trials for w in t.get('with', []) + t.get('without', []) if w not in switches]
    # A scene may repeat (reproducibility rounds): its inputs are read-only. Not one whose inputs the harness is still
    # to make before the agent: two trials would make them at once. One data folder is one scene, however it is named.
    folders = [found[t['scene']]['dataset'] for t in trials if t['scene'] in found]
    twice = {sc['dataset']: (s, sc) for s, sc in found.items() if folders.count(sc['dataset']) > 1}
    to_make = [s for s, sc in sorted(twice.values(), key=lambda x: x[0]) if at.machine.flag('make_scene_inputs') and
               not (at.scene_inputs(sc, sc.get('outdoor3d', at.outdoor3d_inputs.DEFAULT_BUCKET), make=False)
                    or {'made': True})['made']]
    problems += [f'the scene {s} twice (its inputs are still to be made: launch one first)' for s in to_make]
    gpus = [g for t in trials for g in t['gpus'].split(',')]
    problems += [f'GPU {g} given to two trials' for g in sorted({g for g in gpus if gpus.count(g) > 1})]
    if problems:
        raise SystemExit('not started:\n  ' + '\n  '.join(problems))


def names(n):
    """The next n free e2e names, in order."""
    roots = [at.HOME_ROOT, at.HDD_ROOT, at.TRIALS]
    out, k = [], 1
    while len(out) < n:
        name = at.trial_name(k)
        if not any((pathlib.Path(r) / name).exists() for r in roots):
            out.append(name)
        k += 1
    return out


def command(a, t, siblings, barrier):
    cmd = [sys.executable, str(HERE / 'agent_trial.py'), '--step', 'e2e', '--harness', a.harness, '--scene', t['scene'],
           '--name', t['name'], '--sandbox', '--gpus', t['gpus'], '--siblings', *siblings, '--barrier', str(barrier)]
    if t.get('with'):
        cmd += ['--with', *t['with']]
    if t.get('without'):
        cmd += ['--without', *t['without']]
    if a.rig:
        cmd += ['--rig']
    if a.agent_cmd:
        cmd += ['--agent-cmd', a.agent_cmd]
    if a.timeout_min:
        cmd += ['--timeout-min', str(a.timeout_min)]
    if a.inputs_gpus:
        cmd += ['--inputs-gpus', str(a.inputs_gpus)]
    return cmd + (['--dry-run'] if a.dry_run else [])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--harness', help="the harness version of every trial (default: the versions config's default)")
    ap.add_argument('--trial', action='append', required=True, metavar='SCENE[+SWITCH][~SWITCH]:GPUS')
    ap.add_argument('--stagger-s', type=float, default=60)
    ap.add_argument('--agent-cmd')
    ap.add_argument('--rig', action='store_true', help="every trial also renders the rig's other cameras (agent_trial.py --rig)")
    ap.add_argument('--timeout-min', type=float)
    ap.add_argument('--inputs-gpus', type=int, help="GPUs used at most to make a scene's missing inputs, among the "
                    "trial's own (agent_trial.py --inputs-gpus; default 3)")
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out-root', default=str(OUT_ROOT))
    a = ap.parse_args()
    cfg = json.loads(at.CONFIG.read_text())
    trials = parse_trials(a.trial)
    versions_cfg = json.loads((HERE.parent / 'config' / 'harness_versions.json').read_text())
    versions, a.harness = versions_cfg['versions'], a.harness or versions_cfg['default']
    if a.harness not in versions:
        raise SystemExit(f'not started: no harness version {a.harness}')
    refuse(trials, cfg['scenes'], versions[a.harness].get('switches', []))
    if not a.agent_cmd and not a.dry_run:
        at.check_chatgpt_login()
    for t, n in zip(trials, names(len(trials))):
        t['name'] = n
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S')
    out = pathlib.Path(a.out_root) / f'parallel_{stamp}'
    barrier = out / 'barrier'
    sib = lambda t: [u['name'] for u in trials if u is not t]  # noqa: E731

    if a.dry_run:
        rows = []
        for t in trials:
            p = subprocess.run(command(a, t, sib(t), barrier), capture_output=True, text=True, cwd='/tmp')
            if p.returncode:
                raise SystemExit(f'{t["name"]} dry run failed:\n{p.stderr[-2000:]}')
            d = json.loads(p.stdout)
            rows.append({'scene': t['scene'], 'with': t['with'], 'without': t['without'], 'name': d['name'], 'gpus': d['gpus'],
                         'siblings': d['siblings'], 'switches_on': [w for w in versions[a.harness].get('switches', [])
                                                                    if w in d['harness']['features']],
                         'harness': d['harness']['version'], 'timeout_min': d['timeout_min'],
                         'scene_inputs': d['scene_inputs']})
        print(json.dumps(rows, indent=1))
        return

    out.mkdir(parents=True)
    procs, state = {}, {t['name']: {**t, 'state': 'waiting'} for t in trials}
    status = out / 'status.json'

    def save():
        status.write_text(json.dumps({'updated': now(), 'harness': a.harness, 'barrier': str(barrier),
                                      'trials': list(state.values())}, indent=1))

    def stop_all(reason):
        for name, p in procs.items():
            if p.poll() is None:
                say(f'{name}: stopping ({reason})')
                state[name]['state'] = f'stopped: {reason}'
                p.send_signal(signal.SIGTERM)

    def on_signal(sig, frame):
        stop_all(f'launcher got signal {sig}')
        for p in procs.values():
            try:
                p.wait(timeout=120)
            except subprocess.TimeoutExpired:
                p.kill()
        save()
        sys.exit(128 + sig)

    def poll():
        """Records trials that ended (and marks them in the barrier); True if one failed early."""
        early = False
        for name, p in procs.items():
            rc = p.poll()
            if rc is not None and 'exit_code' not in state[name]:
                ran = time.time() - state[name]['t0']
                state[name].update(exit_code=rc, ended=now(), minutes=round(ran / 60, 1))
                if state[name]['state'] == 'running':
                    state[name]['state'] = 'failed early' if rc and ran < EARLY_S else 'ended'
                barrier.mkdir(parents=True, exist_ok=True)
                mark = barrier / f'{name}.agent_done'
                if not mark.exists():
                    mark.write_text(f'marked by the parallel launcher at its end ({now()})\n')
                say(f'{name}: ended, exit code {rc} ({state[name]["minutes"]} min)')
                save()
                early = early or state[name]['state'] == 'failed early'
        return early

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    failed = False
    for i, t in enumerate(trials):
        if i and not failed:
            end = time.time() + a.stagger_s
            while time.time() < end and not failed:
                time.sleep(min(5, max(0, end - time.time())))
                failed = poll()
        if failed:
            state[t['name']]['state'] = 'not started: another trial failed early'
            continue
        log = out / f'{t["name"]}.log'
        with open(log, 'w') as f:
            procs[t['name']] = subprocess.Popen(command(a, t, sib(t), barrier), stdout=f, stderr=subprocess.STDOUT,
                                                stdin=subprocess.DEVNULL, cwd='/tmp')
        state[t['name']].update(state='running', pid=procs[t['name']].pid, log=str(log), started=now(), t0=time.time())
        say(f'{t["name"]}: started {t["scene"]}{"".join("+" + w for w in t["with"])} on GPUs {t["gpus"]} (pid {procs[t["name"]].pid}, log {log})')
        save()
    for t in trials:  # a trial never started: nobody waits for it
        if state[t['name']]['state'].startswith('not started'):
            barrier.mkdir(parents=True, exist_ok=True)
            (barrier / f'{t["name"]}.agent_done').write_text('never started\n')
    while any(p.poll() is None for p in procs.values()):
        if poll() and not failed:
            failed = True
            stop_all('another trial failed early')
        time.sleep(5)
    poll()
    for name, s in state.items():
        rec = at.TRIALS / name / 'record.json'
        if rec.is_file():
            r = json.loads(rec.read_text())
            s.update(status=r.get('status'), checks=r.get('checks_summary') or r.get('checks'))
    save()
    codes = ', '.join(f'{n} {s.get("exit_code")}' for n, s in state.items())
    say(f'all ended: {codes}; status {status}')
    sys.exit(1 if failed or any(s.get('exit_code') for s in state.values()) else 0)


if __name__ == '__main__':
    main()
