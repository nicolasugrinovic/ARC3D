- **Measuring the LiDAR: `astra lidar`**, in street coordinates (s along the street, t across it), instead of a fitting
  script: `profile --s s0 s1 --t t0 t1` gives heights across a section and its largest step (a curb), `ground --s … --t …
  [--exclude-vehicles <vehicle spec>] [--at s t …]` a robust ground plane over a region with its slope, RMSE and heights.
  Its JSON in `derived/lidar/` is `lidar` evidence for your specs.
