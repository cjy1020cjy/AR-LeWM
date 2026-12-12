# Matched benchmark parameters

For each environment, am and ao files contain every float32 tensor of the corresponding AR8 or AO8 selected state dictionary (lambda 0.03, seeds 123, 456, 789). Original checkpoint metadata and machine paths are excluded. Use the matching architecture and strict loading.

    import numpy as np
    import torch
    with np.load(path, allow_pickle=False) as archive:
        model.load_state_dict({k: torch.from_numpy(archive[k]) for k in archive.files}, strict=True)
    model.eval()

PCA8 files contain center, basis, latent_scale and singular_values. The population archives include engineering calibration and processor arrays. Upstream predictors, datasets and native simulator dependencies are separate. The success analysis does not require these weights.
