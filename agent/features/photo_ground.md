   **Ground from the photos:** after a build, `astra ground-texture --run <project> --ground
   outputs/validation/ground_surface_<build version>.npz --sun <the recipe's sun> --out derived/materials/ground_texture_vNNN.json`
   colours the built road, sidewalks and median from every photo that sees them (cars, people and moving shadows left
   out, the light divided out); name it in the recipe as `ground_texture`. It belongs to that build's ground: after
   changing curbs, sidewalks or the ground, build, then make a new one (the build refuses it on another ground). Its
   review sheet shows the texture, its coverage and `edges`, where the photos' curbs lie off the built ones: fix the curb.
   With it, measure `exposure_offset` again (`astra colors --regions road`): an offset set for the plain asphalt darkens
   the photos' ground.
