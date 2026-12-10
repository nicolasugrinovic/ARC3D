   **Curbs:** after `astra sidewalks`, run `astra curbs --run <project> --out derived/static/curbs_vNNN.json` (GPU:
   escalate). It fits smooth curb lines to the photos' sidewalk masks and the LiDAR curb steps and writes them as
   `sidewalk_strips`, with a top view and a review sheet of the photos with the curbs drawn. Check the sheet; add or
   correct a curb from pixels on its foot: `astra curbs --run <project> --out <new version> --pick CAMERA FRAME u,v ...`.
