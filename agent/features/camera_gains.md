- **Camera gains: `astra camera-gains --run <project> --out derived/light/camera_gains_vNNN.json`** measures each photo's
  exposure and white balance (the cameras differ by a stop and drift over the drive). Pass it as `--gains` to astra
  skyline, astra bridge and astra colors: their colours then compare across cameras.
