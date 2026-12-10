"""Runs inside headless Blender: the real entry script, then a hard exit with its exit code.

    blender --background --factory-startup BLEND --python toolkit/blender_run.py -- ENTRY [ARGS...]

ENTRY sees sys.argv as if it had been started directly (`--python ENTRY -- ARGS`). Blender's own exit sequence is
skipped: inside the agent's sandbox it hangs after the work is done (PulseAudio's mainloop thread cannot be woken:
"pa_write() failed ... Operation not permitted"; -noaudio does not avoid it). Files are written by then; stdout and
stderr are flushed here. An exception prints its traceback and exits 1, as --python-exit-code 1 would.
The toolkit's repo root goes on sys.path (Blender's own Python ignores PYTHONPATH), so agent scripts run with
`astra blender` can `from toolkit.runtime import RunLog` as the guide says.
"""
import os
import runpy
import sys
import traceback

i = sys.argv.index('--')
entry = sys.argv.pop(i + 1)
sys.path.insert(0, os.path.dirname(os.path.abspath(entry)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
code = 0
try:
    runpy.run_path(entry, run_name='__main__')
except SystemExit as e:
    if e.code is None or isinstance(e.code, int):
        code = e.code or 0
    else:
        print(e.code, file=sys.stderr)
        code = 1
except BaseException:
    traceback.print_exc()
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
