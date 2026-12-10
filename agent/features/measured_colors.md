- **Region colours: `astra colors --run <project> --regions road rail skyline --render preview_vNNN --gains <camera
  gains> --far-context <far context>`** compares the road, the railings and the far blocks with the photos (the
  camera's gain taken out). The road's photo colour (linear) is the street spec's road colour, and
  `exposure_offset_stops` goes in the recipe as `exposure_offset` (the render's exposure against the photos'); a
  railing's colour mixes with what is behind it, so judge railings by eye.
