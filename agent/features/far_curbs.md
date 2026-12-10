   **Curbs beyond the LiDAR:** `astra curbs` continues a curb where the photos keep showing sidewalk beside it and road
   beyond (dashed on its review sheet; under each strip's `extensions`, with the photos that support it). Decide from the
   photos: keep it, or change it with `astra curbs --run <project> --from <curbs json> --out <new version>` and
   `--cut ID END METRES`, `--extend ID END METRES`, `--turn ID END DEGREES` or `--drop-extension ID END` (END: start or
   end); never type points by eye. The audit reports built sidewalks the photos do not show.
