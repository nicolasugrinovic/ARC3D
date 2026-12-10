   `astra lidar radial` also writes `profile_smooth_m`: the profile without the points away from the body, smoothed and
   kept sharp at real steps (a cap, a ledge). Use it as the lathe's `profile_m`. `smooth.spikes` lists the heights where
   the raw medians stray (awnings, a sign, people, trees): look at them on the plot, and build a real ring or ledge as a
   part of its own, not as a bump in the body.
