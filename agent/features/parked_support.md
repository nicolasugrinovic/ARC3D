   **Vehicles that float only at their lowest points** (the strict band): `astra support-fit` tilts a parked vehicle that
   stands on one surface (pitch and roll fitted to the ground, as for moving ones). A parked vehicle across a curb is not
   tilted: the problem list gives the across-street shift that puts it on the road. If the images show its wheels on the
   road, write a new vehicle spec version with every pose moved by that shift and its `support_offset_m` removed, then
   build, audit and `support-fit` again; if they show it on the curb, check its asset's width.
