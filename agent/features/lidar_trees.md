   **Trees:** run `astra trees --run <project> --out derived/static/trees_vNNN.json`: every tree crown in the LiDAR along
   the drive (centre, top, base, radius by height, shape) checked against the photos' tree masks, as tree specs with
   `crown_xy` and `crown_profile`, with a review sheet. Copy its trees into the street spec (drop the ones the review
   shows wrong); place the trees it lists as seen in the photos without a LiDAR crown yourself.
