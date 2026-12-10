   **Bridges:** where the street crosses a bridge, run `astra bridge --run <project> --out derived/static/bridge_vNNN.json`:
   its railings and barriers measured as LiDAR lines (following the bridge, with heights and spacing) and their
   balusters and posts from the photos. Name it in the recipe as `bridge` and set the street spec's `bridge.parapets`
   to false: the build makes the lines it marks `build`. Lamps and their pedestals stay street objects.
