"""Codex transcripts of one agent trial: find them, profile time and tokens.

    python harness/codex_transcripts.py --thread <root thread id> [--sessions ~/.codex/sessions]

A trial is one root thread plus everything it spawned: sub-agents and approval reviewers ("guardian"). They all carry the
root's id as `session_id` in their first line (session_meta). Tokens are each session's last `total_token_usage`,
summed over all the trial's sessions.
"""
import argparse
import collections
import datetime as dt
import glob
import json
import os
import re

SESSIONS = os.path.expanduser('~/.codex/sessions')
CALL_TYPES = ('function_call', 'custom_tool_call', 'local_shell_call')


def _ts(d):
    return dt.datetime.fromisoformat(d['timestamp'].replace('Z', '+00:00'))


def _meta(path):
    with open(path) as f:
        first = json.loads(f.readline())
    return first.get('payload', {}) if first.get('type') == 'session_meta' else {}


def _role(meta):
    src = meta.get('source')
    sub = src.get('subagent', {}) if isinstance(src, dict) else {}
    if sub.get('other') == 'guardian':
        return 'guardian'
    spawn = sub.get('thread_spawn')
    if spawn:
        return 'sub:' + str(spawn.get('agent_nickname') or spawn.get('agent_path') or '?')
    return 'root'


def find_sessions(thread_id, sessions_dir=SESSIONS, since=None):
    """All rollout files of one trial (root first). `since` (a datetime) skips older day folders quickly."""
    out = []
    for f in glob.glob(os.path.join(sessions_dir, '**', 'rollout-*.jsonl'), recursive=True):
        if since and os.path.getmtime(f) < since.timestamp() - 60:
            continue
        m = _meta(f)
        if thread_id in (m.get('session_id'), m.get('id')):
            out.append({'path': f, 'id': m.get('id'), 'role': _role(m), 'cwd': m.get('cwd')})
    return sorted(out, key=lambda s: (s['role'] != 'root', s['path']))


def call_text(p):
    """The text of one tool call: command, patch or arguments."""
    if p.get('type') == 'local_shell_call':
        return json.dumps(p.get('action', {}))
    return str(p.get('arguments') or p.get('input') or '')


NL = r'(?:\\n|\n)'  # a newline, real or escaped inside a JSON / JS string
PATCH = re.compile(r'\*\*\* Begin Patch(.*?)\*\*\* End Patch', re.S)
PATCH_FILE = re.compile(r'\*\*\* (?:Add|Update|Delete) File: [^\n\\]+|\*\*\* Move to: [^\n\\]+')
HEREDOC = re.compile(r"<<-?\s*\\?['\"]?(\w+)\\?['\"]?" + NL + r'(.*?)' + NL + r'\1\b', re.S)
CMD = re.compile(r'["\']?cmd["\']?\s*:\s*(?:"((?:[^"\\]|\\.)*)"|`((?:[^`\\]|\\.)*)`)')
JS_STRING = re.compile(r'\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\'|`((?:[^`\\]|\\.)*)`)')
ASTRA = re.compile(r'(?:^|&&|\|\||[;|(]|' + NL + r')\s*(?:[A-Za-z_]\w*=\S*\s+)*(?:\S*/)?astra\s+([\w-]+)')


def what_it_touches(text):
    """A tool call without the text the agent writes: patch bodies (only their file names are kept) and heredoc bodies."""
    text = PATCH.sub(lambda m: ' '.join(PATCH_FILE.findall(m.group(1))), text)
    return HEREDOC.sub(lambda m: f'<<{m.group(1)} [body]', text)


def _js_names(text):
    """String constants a code-mode call defines (`const base = "/…/bin/astra"`), with their own ${…} filled in."""
    names = {}
    for m in JS_STRING.finditer(text):
        names[m.group(1)] = _fill(next(g for g in m.groups()[1:] if g is not None), names)
    return names


def _fill(template, names):
    return re.sub(r'\$\{\s*([A-Za-z_$][\w$]*)\s*\}', lambda m: names.get(m.group(1), m.group(0)), template)


def shell_commands(p):
    """The shell command strings of one tool call (exec_command cmd values, or a local shell call's command). A
    template cmd (`${base} colors …`) gets the call's own string constants filled in."""
    if p.get('type') == 'local_shell_call':
        return [' '.join(map(str, p.get('action', {}).get('command', [])))]
    text = call_text(p)
    names = _js_names(text) if '`' in text else {}
    return [m.group(1) if m.group(1) is not None else _fill(m.group(2), names) for m in CMD.finditer(text)]


def guide_loaded(sessions, marker):
    """True if the root session's first messages contain the guide marker (Codex injects AGENTS.md as a user message)."""
    root = next((s for s in sessions if s['role'] == 'root'), None)
    if not root:
        return False
    for i, line in enumerate(open(root['path'])):
        if marker in line:
            d = json.loads(line)
            return d.get('type') == 'response_item' and d['payload'].get('type') == 'message'
        if i > 200:
            break
    return False


def commands(sessions):
    """Toolkit commands the agents ran, in order: [(time, session, command)]. Only `astra <cmd>` in command position of a
    shell command counts (start, or after && || ; | ( or a newline), not the word in text the agent writes."""
    out = []
    for s in sessions:
        for line in open(s['path']):
            d = json.loads(line)
            p = d.get('payload', {})
            if d.get('type') == 'response_item' and p.get('type') in CALL_TYPES:
                for c in shell_commands(p):
                    t = what_it_touches(c)
                    for m in ASTRA.finditer(t):
                        rest = re.split(r'&&|\|\||;|\||\n', t[m.end():], maxsplit=1)[0]
                        helped = re.search(r'(?:^|\s)(?:--help|-h)(?:\s|$)', rest)  # `astra build --help` reads usage only
                        out.append((d['timestamp'], s['role'], 'help' if helped else m.group(1)))
    return sorted(out)


def profile(sessions):
    """Per session and total: wall span, tokens, tool time vs model time (as the log-analysis skill's sessions.py)."""
    rows, total = [], collections.Counter()
    for s in sessions:
        first = last = last_out = tok = None
        calls, tool_s, model_s, n_calls = {}, 0.0, 0.0, 0
        ctx = {}
        for line in open(s['path']):
            d = json.loads(line)
            p = d.get('payload', {})
            t = _ts(d)
            first, last = first or t, t
            if d['type'] == 'turn_context' and not ctx:
                ctx = {'model': p.get('model'), 'effort': p.get('effort'), 'sandbox': (p.get('sandbox_policy') or {}).get('type'),
                       'approval': p.get('approval_policy')}
            if d['type'] == 'response_item' and p.get('type') in CALL_TYPES:
                n_calls += 1
                calls[p.get('call_id')] = (t, p.get('name'))
                if last_out:
                    model_s += (t - last_out).total_seconds()
            if d['type'] == 'response_item' and 'output' in p.get('type', '') and p.get('call_id') in calls:
                t0, name = calls.pop(p['call_id'])
                if name not in ('wait', 'wait_agent'):
                    tool_s += (t - t0).total_seconds()
                last_out = t
            if d['type'] == 'event_msg' and p.get('type') == 'token_count' and p.get('info'):
                tok = p['info']['total_token_usage']
        tok = tok or {}
        row = {'role': s['role'], 'id': s['id'], 'start': first.isoformat() if first else None,
               'minutes': round((last - first).total_seconds() / 60, 2) if first else 0, 'tool_calls': n_calls,
               'tool_min': round(tool_s / 60, 2), 'model_min': round(model_s / 60, 2), **ctx,
               'tokens': {k: tok.get(k, 0) for k in ('total_tokens', 'input_tokens', 'cached_input_tokens', 'output_tokens',
                                                     'reasoning_output_tokens')}}
        rows.append(row)
        group = 'guardian' if s['role'] == 'guardian' else ('root' if s['role'] == 'root' else 'sub')
        total[group] += row['tokens']['total_tokens']
    return {'sessions': rows, 'tokens_by_group': dict(total), 'tokens_total': sum(total.values()),
            'tool_calls': sum(r['tool_calls'] for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--thread', required=True, help='root thread id (codex exec prints it as thread.started)')
    ap.add_argument('--sessions', default=SESSIONS)
    a = ap.parse_args()
    ss = find_sessions(a.thread, a.sessions)
    pr = profile(ss)
    print(json.dumps({'sessions': len(ss), 'tokens_total': pr['tokens_total'], 'tokens_by_group': pr['tokens_by_group'],
                      'tool_calls': pr['tool_calls']}, indent=1))


if __name__ == '__main__':
    main()
