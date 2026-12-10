   **Contact has three parts, and all must pass:** vehicle-timestamp pairs more than 0.10 m off the surface, poses with no
   surface under them, and the strict lowest band (a vehicle's lowest vertices must rest on the surface, not float).
   Contact failures cannot be accepted: `render` and `deliver` refuse `--accept contact`. Fix them (step 5).
