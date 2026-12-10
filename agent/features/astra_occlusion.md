- **Checking what hides an object: `astra occlusion --blend <scene> --audit <tag>`** casts camera rays through the
  observed outline of each poorly matching object (or `--object <name> --camera <camera> --frame <i>`) and lists the
  objects they hit first: another vehicle in front means it hides this one in the render, or stands where the photo
  shows this one.
