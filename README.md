# AR-LeWM core implementation

This repository contains the action representation model, latent CEM solver, and cross-environment training helpers. The solver depends on stable_worldmodel, and the model uses PyTorch. Full benchmark runners, upstream datasets and weights must be supplied separately.

## Reproducing the matched success analysis

See [the analysis instructions](reproduction/README.md) for the input schema and bootstrap script.

[Recorded results, task manifests and search populations](results/README.md) are available for offline analysis.
