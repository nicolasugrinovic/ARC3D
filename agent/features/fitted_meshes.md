   4a. **Mesh heights from the photos:** the annotated boxes are generous, so meshes stretched to them render too tall.
      `astra vehicle-fit --run <project> --spec <step 4's spec> --out <next version>` fits each mesh's height to its car's
      top edge in its photos (masks its LiDAR confirms), never under its LiDAR roof; the base stays on the ground.
