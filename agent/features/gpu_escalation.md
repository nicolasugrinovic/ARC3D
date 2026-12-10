- **Escalate GPU commands from the first call.** Your sandbox always hides the GPUs, so `astra gpus`, `astra audit`,
  `astra render` (previews too) and `astra sam3d-generate` fail inside it. Ask for escalated permissions on the first
  call of each of them, not after it fails; a sub-agent that runs them does the same.
