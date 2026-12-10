- **Waiting for a toolkit command.** A command call returns after at most 30 s, but one `sleep` call can wait minutes,
  and every call costs a full model request. So start a long command with `yield_time_ms` 30000; if it is still
  running, `sleep` once for the rest of its typical time, then read its result with one `write_stdin` (empty input).
  Never poll in short steps. Typical times: build about 1 min, audit 2 min, full render 4 min, videos 2 min,
  `sam3d-generate` several minutes per round of jobs.
