- **Review each stage before the build.** astra skyline (far context), astra bridge and astra sun write `flags` (their
  own values checked against the scene: e.g. a block whose LiDAR lies far behind it, a step in a bridge line's base, an
  assumed sun) and a compact review sheet (`*_review.jpg`: the photo with the result drawn, flagged items red). Read the
  flags, look at the sheet once, then either accept: `astra review --run <project> --file <json> --verdict accept
  --reason "<what you checked>"`, or correct with the tool's own options (`astra skyline --from <json> --drop <ids>
  [--near <ids>] --out <new>`, `astra bridge --from <json> --remeasure <ids> | --no-build <ids> --out <new>`, `astra sun --from <json>
  --assume-default --out <new>`), record `--verdict correct --corrected-by <new>` and review the new file. Never type
  values in by eye. The build refuses these files without an accepted review.
