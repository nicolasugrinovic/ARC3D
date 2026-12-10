   **Buildings per building:** the audit also renders every building from the source cameras and compares it with the
   photos' building masks (`astra buildings` on any .blend): per building IoU and photo share, photo regions with no
   building built, and blocks standing where the photos show sky, road, or (far blocks) the street. Reported, not
   pass/fail: build the missing ones (near: as buildings; far: `astra skyline`), move back, lower or cut the flagged
   blocks. The masks leave out windows and some storefronts and landmarks, so a low photo share alone is not a fault;
   an IoU near 0 with a high photo share means the building stands inside a larger photo building that the scene
   builds only in part (its missing regions show the rest).
