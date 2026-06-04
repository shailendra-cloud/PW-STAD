# PW-STAD
Photons over Parameters: Training-Free Sparse-View CT Reconstruction
# PW-STAD: Photons over Parameters

Training-free sparse-view CT reconstruction.

## Paper
Submitted to IEEE DSAA 2026 - CIVIL Special Session (under review).

## Requirements
- MATLAB R2025a or later
- Image Processing Toolbox
- Deep Learning Toolbox
- NVIDIA GPU with CUDA support (recommended, 16GB+)

## Quick Start
\`\`\`matlab
% In MATLAB
addpath(genpath('src'));
[recon, time] = pw_stad(sinogram, A_matrix, params);
\`\`\`

## Reproducing Paper Results

### Table II (Ablation)
\`\`\`bash
matlab -batch "experiments/ablation"
\`\`\`

### Table IV (Crossover sweep)
\`\`\`bash
matlab -batch "experiments/crossover_sweep"
\`\`\`

### Figure 3 (Timing)
\`\`\`bash
matlab -batch "experiments/timing"
\`\`\`

## Data
Uses 2016 NIH-AAPM-Mayo Low-Dose CT Grand Challenge dataset.
See `data/README.md` for download instructions.

## License
MIT License (see LICENSE file)
