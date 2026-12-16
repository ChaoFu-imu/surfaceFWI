# SurfFWI: Data-Driven Surface-Wave Full-Waveform Inversion for Urban Underground Space

![](https://img.shields.io/badge/Dataset-v1.0-blue.svg) ![](https://img.shields.io/badge/PyTorch-1.x-green.svg) ![](https://img.shields.io/badge/Python-3.11-blue.svg)

**SurfFWI** is a data-driven full-waveform inversion method for shallow surface-wave exploration. It uses an end-to-end deep neural network to reconstruct a 2D shear-wave velocity (Vs) model directly from multi-shot surface-wave records. The method avoids the information loss and lack of lateral coupling in conventional 1D dispersion inversion, as well as the null-space and non-uniqueness issues of physics-based full-waveform inversion. The resulting inversion is fast, operating at second-level latency, while maintaining high accuracy.

*Abstract*: For urban underground space exploration, we summarize six types of typical adverse geological bodies. On this basis, we propose a deep-learning-based full-waveform inversion method for seismic data that incorporates the learning of surface-wave dispersion characteristics.

# :star: Overview

## Limitations of Existing Methods

- **1D dispersion inversion** (such as MASW and DispFormer): the entire shot gather is compressed into a single dispersion curve, which discards amplitude, lateral scattering, higher-mode, and other information. Each column is then inverted independently without lateral coupling.
- **Physics-based full-waveform inversion**: surface waves are sensitive to near-surface Vs, but the inversion suffers from null-space and multi-parameter coupling problems, leading to non-uniqueness and slow iterative optimization.

## SurfFWI Workflow

- **Step 1**: Prepare the shallow shear-wave velocity dataset for urban underground space, `shield_15000.npy`. Each sample has shape `100 × 150`, and the dataset contains eight geological families.
- **Step 2**: Generate multi-shot surface-wave gathers `D_patch` (`30 shots × 150 receivers × 500 time samples`) from each velocity model using elastic forward modeling with Deepwave.
- **Step 3**: Train the network to learn the mapping from surface-wave shot gathers to 2D Vs models.
- **Step 4**: Save the trained network parameters as `SurfFWI.pt` for fast inference.

---

- `data`: the dataset contains `shield_15000.npy` (velocity models) and `shield_15000_meta.csv` (metadata). It includes eight geological families: six typical adverse geological bodies and two normal geological structures.

| Category | Geological family | Description |
| :--- | :--- | :--- |
| Normal formation | Horizontal strata / Folded strata | Layered structures |
| Adverse geological body | Low-velocity interlayer / High-velocity interlayer | Interlayer structures |
| Adverse geological body | Filled cavity / Boulder cluster / Scattered boulders | Anomalous body structures |
| Adverse geological body | Undulating bedrock | Undulating interface structure |

# :rocket: File Description

- `forward.py`: forward-modeling script that converts a 2D Vs model into surface-wave shot gathers using Deepwave elastic modeling.
- `SurfaceFWI.pt`: SurfaceFWI network parameters (approximately 13.6M parameters).
- `shield_15000.npy`: shallow Vs dataset for urban underground space (15,000 models, each of shape `100 × 150`).
- `shield_15000_meta.csv`: dataset metadata (`index / family / global_index / n_layers`).
- `notebooks/`: reference notebooks for training and test evaluation.
- `fig/`: example figures used in this README.
- `generate_figures.py`: script that regenerates all figures referenced by this README.

> :boom: **Note**: This repository releases the network parameters (`SurfaceFWI.pt`) and dataset. The network architecture and training implementation are not publicly released.

# :hotsprings: Example

## Loading the dataset

Load the SurfFWI dataset and inspect its dimensions:

```python
import numpy as np

vel = np.load('shield_15000.npy', mmap_mode='r')
print('vel.shape', vel.shape)
print('Number of samples:', vel.shape[0])
print('Sample dimensions: %d x %d' % (vel.shape[1], vel.shape[2]))
print('Vs range: [%.1f, %.1f]' % (vel.min(), vel.max()))
```

Expected output:

> vel.shape (15000, 100, 150)

> Number of samples: 15000

> Sample dimensions: 100 x 150

> Vs range: [160.1, 1299.8]

## Inspecting dataset statistics

Inspect the dataset statistics:

```python
import csv
from collections import Counter

with open('shield_15000_meta.csv', encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))

families = Counter(row['family'] for row in rows)
for family, count in families.items():
    print('%s: %d samples' % (family, count))
```

Expected output:

> Horizontal strata: 2000 samples

> Folded strata: 2000 samples

> Low-velocity interlayer: 1500 samples

> High-velocity interlayer: 1500 samples

> Filled cavity: 2000 samples

> Boulder cluster: 2000 samples

> Scattered boulders: 2000 samples

> Undulating bedrock: 2000 samples

## Visualizing representative velocity models

Visualize representative velocity models:

```python
import numpy as np
import matplotlib.pyplot as plt

vel = np.load('shield_15000.npy', mmap_mode='r')
fig, axes = plt.subplots(2, 4, figsize=(13, 4.6))

for i, ax in enumerate(axes.ravel()):
    ax.imshow(vel[i], cmap='turbo', aspect='equal', vmin=150, vmax=1300)
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
plt.show()
```

### Model Family Examples

Each figure shows five representative samples of one family at each layer count (from two to five layers, or three to five layers for the low- and high-velocity interlayer families), arranged in rows by layer count.

<p align="center">
<a href="fig/model_family_horizontal_strata.png"><img src="fig/model_family_horizontal_strata.png" alt="Horizontal strata model family across two to five layers" width="900"/></a>
</p>

<p align="center">
<a href="fig/model_family_folded_strata.png"><img src="fig/model_family_folded_strata.png" alt="Folded strata model family across two to five layers" width="900"/></a>
</p>

<p align="center">
<a href="fig/model_family_low_velocity_interlayer.png"><img src="fig/model_family_low_velocity_interlayer.png" alt="Low-velocity interlayer model family across two to five layers" width="900"/></a>
</p>

<p align="center">
<a href="fig/model_family_high_velocity_interlayer.png"><img src="fig/model_family_high_velocity_interlayer.png" alt="High-velocity interlayer model family across two to five layers" width="900"/></a>
</p>

<p align="center">
<a href="fig/model_family_filled_cavity.png"><img src="fig/model_family_filled_cavity.png" alt="Filled cavity model family across two to five layers" width="900"/></a>
</p>

<p align="center">
<a href="fig/model_family_boulder_cluster.png"><img src="fig/model_family_boulder_cluster.png" alt="Boulder cluster model family across two to five layers" width="900"/></a>
</p>

<p align="center">
<a href="fig/model_family_scattered_boulders.png"><img src="fig/model_family_scattered_boulders.png" alt="Scattered boulders model family across two to five layers" width="900"/></a>
</p>

<p align="center">
<a href="fig/model_family_undulating_bedrock.png"><img src="fig/model_family_undulating_bedrock.png" alt="Undulating bedrock model family across two to five layers" width="900"/></a>
</p>

### Deepwave Forward Modeling

The following example shows the complete workflow for generating surface-wave shot gathers from a shear-wave velocity model. The encapsulated implementation is also available as `forward(vs)` in `forward.py`.

```python
import numpy as np
import torch
import deepwave
from deepwave import elastic
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# 1. Load a shear-wave velocity model.
vel = np.load('shield_15000.npy', mmap_mode='r')
vs = np.array(vel[0], dtype=np.float32)  # Shape: (100, 150)

# 2. Configure forward-modeling parameters.
DX, DT, NT, FREQ, PEAK = 1.0, 0.002, 500, 25.0, 0.03
VS_VP = 0.67
PML = 20
n_shots = 30

# 3. Derive Vp and density from Vs.
vp = vs / VS_VP
rho = 310.0 * vp ** 0.25
vp[0] = vs[0] = rho[0] = 0  # Free surface: zero the top row.

# 4. Define the acquisition geometry: 30 shots and 150 receivers.
src = torch.zeros(n_shots, 1, 2, dtype=torch.long)
src[:, 0, 1] = torch.linspace(5, 144, n_shots).round().long()

ry = torch.zeros(n_shots, 150, 2, dtype=torch.long)
ry[:, :, 1] = torch.arange(150).repeat(n_shots, 1)

amp = deepwave.wavelets.ricker(FREQ, NT, DT, PEAK).repeat(n_shots, 1, 1)

# 5. Run elastic forward modeling and output the vertical component.
vp_t, vs_t, rho_t = map(torch.tensor, (vp, vs, rho))
lamb, mu, buoyancy = deepwave.vpvsrho_to_lambmubuoyancy(vp_t, vs_t, rho_t)

out = elastic(
    lamb,
    mu,
    buoyancy,
    grid_spacing=DX,
    dt=DT,
    source_amplitudes_y=amp,
    source_locations_y=src,
    receiver_locations_y=ry,
    pml_width=[0, PML, PML, PML],
    pml_freq=FREQ,
)

shot = out.receiver_amplitudes_y.detach().numpy()  # Shape: (30, 150, 500)

# 6. Visualize the first shot gather.
shot_cmap = LinearSegmentedColormap.from_list(
    'brown_white_black',
    [
        (0.00, '#6B451D'),
        (0.25, '#B07A42'),
        (0.50, '#FFFFFF'),
        (0.75, '#8E8E8E'),
        (1.00, '#080808'),
    ],
)

fig, ax = plt.subplots(figsize=(10, 5))
image = ax.imshow(
    shot[0].T,
    cmap=shot_cmap,
    aspect='auto',
    vmin=-3.0e-7,
    vmax=3.0e-7,
    extent=[0, 150, 1.0, 0],
)

ax.set_xlabel('Offset (m)')
ax.set_ylabel('Time (s)')
ax.set_title('Surface-wave shot gather (vertical component, vy)')

colorbar = fig.colorbar(
    image,
    orientation='horizontal',
    fraction=0.05,
    pad=0.24,
    ticks=[-3.0e-7, 0, 3.0e-7],
)
colorbar.set_ticklabels(['-3', '0', '+3'])
colorbar.set_label(r'Amplitude ($\times10^{-7}$)')
plt.show()
```

<p align="center">
<img src="fig/model_shot_gathers_part1.png" alt="Velocity models and four representative shot gathers for the first four families" width="1100"/>
</p>

<p align="center">
<img src="fig/model_shot_gathers_part2.png" alt="Velocity models and four representative shot gathers for the last four families" width="1100"/>
</p>

The first figure covers horizontal strata, folded strata, low-velocity interlayers, and high-velocity interlayers; the second covers filled cavities, boulder clusters, scattered boulders, and undulating bedrock. Each column corresponds to one family. The first row shows the velocity model (labeled with its layer count), and the following four rows show representative Shot 1–4. Each gather contains 150 receivers and the vertical velocity component `vy` over `0–1.0 s`. The brown–white–black amplitude scale ranges from `−3 × 10⁻⁷` to `+3 × 10⁻⁷`.

### SurfFWI Inversion Results

Comparison between the true 2D Vs models and the corresponding SurfFWI predictions for representative models from all eight geological families. In each figure, the upper row shows the true model and the lower row shows the SurfFWI prediction, with the MAE annotated in the corner of each prediction. The first figure covers the first four families (horizontal strata, folded strata, low-velocity interlayers, and high-velocity interlayers), and the second covers the last four families (filled cavities, boulder clusters, scattered boulders, and undulating bedrock):

<p align="center">
<img src="fig/inversion_results_part1.png" alt="SurfFWI inversion results for the first four geological families" width="960"/>
</p>

<p align="center">
<img src="fig/inversion_results_part2.png" alt="SurfFWI inversion results for the last four geological families" width="960"/>
</p>

# :arrow_down: Download

The velocity dataset and pretrained SurfaceFWI network parameters are available from Zenodo:

- Zenodo repository: <https://zenodo.org/uploads/25028605>

This Zenodo record is used for files that exceed GitHub's file-size limit.
After downloading:
> **Note**: The Deepwave forward-modeled shot gathers (`shotgather_*_vy.npy`,
> approximately 135 GB in total) are too large to upload. Generate them from
> the velocity models using `forward.py`.

- Place `shield_15000.npy`, `shield_15000_meta.csv`, and `SurfFWI.pt` in the
  repository root.

# :desktop_computer: Requirements

Hardware requirements:A multi-core CPU with a CUDA-compatible GPU (recommended for training/inference with PyTorch).
Program language: Python 3.11

Software required: NumPy, SciPy, PyTorch (with CUDA), Matplotlib, Deepwave.

Program size: approximately 55 MB (network parameters).

# :wrench: Installation

```bash
git clone https://github.com/ChaoFu-imu/surfaceFWI.git
cd surfaceFWI
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note**: `forward.py` and the notebooks contain intentionally empty data paths.
> Before running them, set the paths to the downloaded velocity dataset, metadata
> file, shot-gather directory, and model checkpoint.

# :computer: Reproducing the README Figures

All figures referenced by this README can be regenerated from the velocity dataset, the 56 representative shot gathers, and the corresponding SurfaceFWI inversion results:

```bash
python generate_figures.py
```

The script searches for the data directory in `./data`, the repository root, and the adjacent `velocity_model` directory. To use another location, specify it explicitly:

```bash
python generate_figures.py --data-dir /path/to/data
```

Generated images are written to `./fig`.

# :white_check_mark: Verified Operating Systems

macOS, Linux, and Windows. Forward modeling with Deepwave supports both CUDA and CPU execution.

# :memo: Reference

If you use this dataset or the released network parameters, please cite:

<!-- TODO: Add the citation after publication. -->

```bibtex
@Article{surffwi,
  author  = {...},
  title   = {SurfFWI: ...},
  journal = {...},
  year    = {2026},
}
```

# :scroll: License

MIT License

# :sunrise_over_mountains: Maintainer

SurfFWI Development Team

For questions about the dataset, network parameters, or scripts, please open an issue in this repository.
