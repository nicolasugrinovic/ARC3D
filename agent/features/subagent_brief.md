   **Sub-agents.** Use sub-agents, if at all, only to write these three parts in parallel: one for buildings, one for
   vehicles and bicycles, one for street, ground and road. Give each one brief: its part, the files it writes, and what
   to report. A sub-agent sends no progress messages and messages you only when it is blocked; it ends with one report:
   the files it wrote, its key numbers and its open questions. While they work, wait for them with `wait_agent` and its
   longest timeout, not with sleeps or messages.
