   4b. **Align the vehicles to the photos:** `astra align --run <project> --spec <step 4a's spec> --out <next version>`
      fits per vehicle a shift (at most 0.6 m), turn (8°) and footprint scale (±10 %) to its own masks in its photos,
      refused where it would move the vehicle off its LiDAR returns. Look at `<out>_align.jpg` and the vehicles at a
      bound; `--exclude NAME` keeps a vehicle as it was. Steps 5 and 6 take this spec, and the first build uses it.
