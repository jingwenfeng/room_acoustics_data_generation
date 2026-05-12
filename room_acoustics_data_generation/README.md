# Room Acoustics Data Generation

This repository contains a complete data-generation and data-preparation pipeline for reproducing the datasets used in *Room Acoustical Parameter Estimation From Room Impulse Responses Using Deep Neural Networks* by Wangyang Yu and W. Bastiaan Kleijn.

It creates data only. It does **not** include CNN models, MLP models, model-training loops, or experiment-training scripts.

## What this project generates

The notebooks and modules can create:

1. clean synthetic room impulse responses (RIRs) for baseline room-geometry estimation;
2. semi-blind synthetic RIRs with a fixed source-receiver relative relationship;
3. synthetic six-wall reflection-coefficient estimation data;
4. frequency-dependent/sub-band reflection data using Chebyshev Type I filters;
5. averaging-method data with 16 independent RIRs per room;
6. augmented synthetic transition data for transfer learning;
7. real BUT ReverbDB processed RIR data, only if the archive is supplied;
8. linked room-geometry and opposite-wall reflection-pair labels.

## Paper-derived defaults

The paper data-generation settings implemented by default are:

- speed of sound: `340 m/s`;
- sampling rate: `8000 Hz`;
- RIR length: `4096 samples` (`0.512 s`);
- room dimensions: `Lx ~ U(6, 10)`, `Ly ~ U(5, 8)`, `Lz ~ U(4, 6)`;
- six wall reflection coefficients: `beta_i ~ U(0, 1)`;
- sorted room-geometry labels for geometry regression;
- sorted reflection-coefficient labels for blind coefficient regression;
- full synthetic size in paper mode: `400000` samples;
- train/validation/test split: `7:2:1`;
- frequency bands: `0-1000 Hz`, `1000-2000 Hz`, and `2000-4000 Hz`;
- Chebyshev Type I filters: order `10`, ripple `1 dB`;
- averaging-method test default: `16` RIRs per room;
- noise augmentation SNR: uniformly sampled from `30` to `50 dB`;
- random pulse insertion/deletion: `10` to `100` pulses in the first `0.1 s`.

## Important configurable assumptions

The paper does not specify every engineering detail required for a runnable data generator. The following are configurable and documented in `outputs/dataset_reports/assumptions_report.md` whenever data are generated:

- image-source reflection order;
- source and receiver minimum distance from walls;
- minimum source-receiver distance;
- RIR normalization method;
- integer-sample or fractional-delay impulse placement;
- custom image-source backend or optional external `rir-generator` backend;
- random seed;
- HDF5/Zarr chunk size;
- maximum samples generated in a notebook run;
- approximate wall-hit counting in the custom image-source simulator;
- obstacle-blocking and ARD-like augmentations.

## Setup

Create an environment with either pip or conda.

```bash
pip install -e .
pip install -r requirements.txt
```

or:

```bash
conda env create -f environment.yml
conda activate room-acoustics-data-generation
pip install -e .
```

The prompt asked that executable workflows happen through notebooks. The commands above are only environment setup. Data generation itself is done in the notebooks.

## How to run quickly

Open:

```text
notebooks/12_one_click_data_generation.ipynb
```

Use:

```python
RUN_MODE = "debug"
```

Then run all notebook cells. Debug mode uses small CPU-friendly sample counts so you can verify the full pipeline quickly.

## How to run paper-full synthetic generation

Open:

```text
notebooks/12_one_click_data_generation.ipynb
```

Set:

```python
RUN_MODE = "paper_full"
```

Then run all cells. Paper-full mode writes chunked HDF5 files and does not store 400000 RIRs as individual files.

## Real BUT ReverbDB data

Real data are not faked. To prepare real RIR data, place the archive here:

```text
data/external/uploads/BUT_ReverbDB_rel_19_06_RIR-Only.tgz
```

Then open and run:

```text
notebooks/08_prepare_real_but_reverbdb_dataset.ipynb
```

or enable:

```python
PREPARE_REAL_BUT_REVERBDB = True
```

inside `notebooks/12_one_click_data_generation.ipynb`.

If the archive is absent, the notebook prints:

> Real BUT ReverbDB archive not found. Synthetic data generation can still be completed, but real-world transfer-learning reproduction cannot be run.

## Dataset outputs

Generated data are saved as HDF5 files:

| Dataset | Debug output | Paper-full output |
|---|---|---|
| clean synthetic | `data/generated/synthetic_clean/synthetic_clean_debug.h5` | `data/generated/synthetic_clean/synthetic_clean_paper_full.h5` |
| semi-blind | `data/generated/synthetic_semiblind/synthetic_semiblind_debug.h5` | `data/generated/synthetic_semiblind/synthetic_semiblind_paper_full.h5` |
| reflection | `data/generated/synthetic_reflection/synthetic_reflection_debug.h5` | `data/generated/synthetic_reflection/synthetic_reflection_paper_full.h5` |
| frequency-dependent | `data/generated/synthetic_frequency_dependent/synthetic_frequency_dependent_debug.h5` | `data/generated/synthetic_frequency_dependent/synthetic_frequency_dependent_paper_full.h5` |
| averaging | `data/generated/synthetic_averaging/synthetic_averaging_debug.h5` | `data/generated/synthetic_averaging/synthetic_averaging_paper_full.h5` |
| augmented transfer | `data/generated/synthetic_augmented_transfer/synthetic_augmented_transfer_debug.h5` | `data/generated/synthetic_augmented_transfer/synthetic_augmented_transfer_paper_full.h5` |
| linking | `data/generated/synthetic_linking/synthetic_linking_debug.h5` | `data/generated/synthetic_linking/synthetic_linking_paper_full.h5` |
| real BUT ReverbDB | `data/processed/real_but_reverbdb/real_but_reverbdb_debug.h5` | `data/processed/real_but_reverbdb/real_but_reverbdb_paper_full.h5` |

Every generated dataset also creates a JSON manifest in:

```text
outputs/dataset_manifests/
```

and a Markdown validation report in:

```text
outputs/dataset_reports/
```

## Notebook list

- `00_project_and_paper_data_overview.ipynb`: summarizes paper settings and dataset purposes.
- `01_test_rir_generator_on_one_room.ipynb`: generates one example RIR and checks direct-path timing.
- `02_generate_synthetic_clean_dataset.ipynb`: clean image-source geometry dataset.
- `03_generate_synthetic_semiblind_dataset.ipynb`: semi-blind geometry dataset.
- `04_generate_reflection_coefficient_dataset.ipynb`: six-wall coefficient dataset.
- `05_generate_frequency_dependent_dataset.ipynb`: Chebyshev-filtered sub-band data.
- `06_generate_averaging_test_dataset.ipynb`: 16-RIR-per-room averaging data.
- `07_generate_augmented_transfer_dataset.ipynb`: augmented transition data.
- `08_prepare_real_but_reverbdb_dataset.ipynb`: real BUT ReverbDB preparation if archive exists.
- `09_generate_linking_dataset.ipynb`: linked geometry/coefficient-pair labels.
- `10_validate_all_datasets.ipynb`: combined validation report.
- `11_visualize_all_datasets.ipynb`: example RIR and histogram plots.
- `12_one_click_data_generation.ipynb`: main full workflow.

## Storage needs and runtime

Approximate uncompressed storage for one full `400000 x 4096` float32 RIR array is about `6.55 GB` before HDF5 compression and labels. Datasets that store multiple RIR arrays, such as frequency-dependent and augmented-transfer datasets, require more storage. Compression effectiveness depends on data and may be limited for noisy/augmented arrays.

Runtime depends on reflection order, CPU speed, and augmentation settings. Debug mode is intended to run quickly. Paper-full generation can take many hours on CPU, especially with higher image-source reflection order and multiple datasets.

## Validation

Run:

```text
notebooks/10_validate_all_datasets.ipynb
```

It checks:

- RIR length;
- finite values;
- nonzero RIR energy;
- geometry label shapes;
- reflection coefficient label shapes;
- room-dimension ranges;
- reflection coefficient ranges;
- train/validation/test split ratios;
- real data resampling/crop/pad shape when real data exist.

## Using the generated data later for model training

A later training project can load the HDF5 files directly. The most common arrays are:

- `/rirs`: RIR input tensor, shape `(N, 4096)` for most synthetic datasets;
- `/geometry_sorted`: geometry label, shape `(N, 3)`;
- `/reflection_coefficients_sorted`: blind coefficient label, shape `(N, 6)`;
- `/reflection_coefficients_unsorted`: six-wall coefficients in `[x_min, x_max, y_min, y_max, z_min, z_max]` order;
- `/split`: train/validation/test string label;
- `/rir_fullband`, `/rir_lowpass_0_1000`, `/rir_bandpass_1000_2000`, `/rir_highpass_2000_4000`: frequency-dependent data;
- `/linked_label`: linked geometry/coefficient-pair label, shape `(N, 3, 3)`.

## Known limitations

- The custom image-source method uses a documented approximate wall-hit counting rule.
- The optional external `rir-generator` package may not support six independent wall coefficients; the code falls back to the custom backend when needed.
- Obstacle-blocking augmentation is approximate.
- ARD-like augmentation is explicitly not exact ARD.
- BUT ReverbDB metadata formats can vary; parsing is robust but may leave some geometry labels as NaN if metadata are missing.
- This repository does not train or evaluate neural networks.
