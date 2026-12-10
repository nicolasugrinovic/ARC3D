   **Street objects count too.** The audit also measures every street object that is not a vehicle or a building
   (poles, signs, lights, bins, trees, cones...): one whose lowest point is more than 0.10 m above or below the surface
   under it fails contact. `astra support-fit --street <spec> --street-out <new>` (and `--composites`, `--composites-out`)
   sets each one's height so it rests on that surface. One with no surface under it, like a sign on a facade, is
   reported but does not fail.
