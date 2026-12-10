   **Hedges, shrubs and grass:** street objects of kinds `hedge`, `shrub` and `grass`, built with leaves and blades;
   never composites of spheres, cones or boxes. Run `astra segment --run <project> --prompts hedge bush grass` once
   (GPU), then `astra vegetation --run <project> --out derived/static/vegetation_vNNN.json`: the hedges, shrubs and grass
   areas the LiDAR and those masks show (outline, height, leaf colours from the photos), as street objects, with a review
   sheet. Copy the ones the review confirms into the street spec's objects; add the ones it misses yourself in the same
   format (spec reference).
