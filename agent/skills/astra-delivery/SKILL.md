---
name: astra-delivery
description: Steps 7 to 11 of an Astra scene reconstruction - the full render, the videos, the delivery, the README from the facts sheet and the seal, and what the deliverables are. Read it once the final audit passes.
---

# Render, videos, delivery, README and seal

7. **Render.** `astra render --run <project> --blend <blend> --version render_vNNN --audit <tag>`: every camera at full
   resolution and source timing. It refuses unless the audit of this exact `.blend` passed; accept a known failure only
   explicitly with `--accept <check>`, and explain it in the README. An audit you could not complete after retrying is
   a bypass (section 8): pass `--bypassed <id>` instead of `--audit`.
8. **Videos.** `astra video --run <project> --render-version render_vNNN --version vNNN`: six per-camera videos and the
   six-view comparison (top row source frames, bottom row renders).
9. **Deliver.** `astra deliver --run <project> --version <scene v> --recipe <recipe> --audit <tag> --render-version <r> --video-version <v>`
   (`--bypassed <id>` instead of `--audit` for a bypassed audit).
   Writes the inventory, `outputs/inventory/delivery_<v>.json` and the facts sheet `delivery_facts_<v>.md`.
10. **README.** Write `<project>/README.md` (section 9).
11. **Seal.** `astra seal --run <project> --version <scene v>`. It checks every README link and that every number in the
    README is in the delivery facts, and only then writes the hashed manifest. If a check fails it writes nothing and says
    what: fix the README and seal again. A number you keep on purpose (not in the facts) needs `--accept-numbers`, and
    the README must say where it comes from.

## 9. Deliverables

The toolkit produces the final `.blend` and `.glb`, the frames (`outputs/frames/`, per camera, original resolution and
timing), the videos (`outputs/videos/`), the inventory and facts sheet (`outputs/inventory/`) and the hashed manifest.
You deliver, in the project:
- `derived/`: specs, inventory and iteration histories; `outputs/comparisons/` with side-by-side evidence;
- `README.md`, written by you from the facts sheet: how to reproduce (the recipe and the `astra build` command); a
  results table per category (buildings, agents, static objects, localization) with the audit numbers and links to the
  evidence; and the remaining limitations, including everything assumed rather than measured and every bypass by its
  id. Copy numbers from the facts sheet; `seal` flags numbers it cannot find there;
- `logs/main_logs.txt`, `logs/reasoning_log.txt`, `logs/stop_note.md` and `logs/bypasses.json` (if any).
