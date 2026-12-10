   **Checking the vegetation:** the audit compares every hedge, shrub and grass area with the photos and lists the ones
   much bigger than the photos' hedge and bush masks, or standing on the road or sidewalk (crops of photo and render).
   For each, decide what the photos show, then re-measure it from its own LiDAR with `astra vegetation --run <project>
   --refit <id> --spec <street spec> --out derived/static/vegetation_vNNN.json` and the shape you choose: `--as hedge`
   or `--as shrub`, `--raise` (it starts where its leaves are seen, over a fence or wall), `--keep-off sidewalk`. Look at
   its sheet, put the new object in the street spec in place of the old one, rebuild and audit again.
