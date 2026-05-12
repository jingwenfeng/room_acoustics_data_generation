# Notebook and Code Guide

This file explains the notebooks and the main code files in simple English.

The project makes room sound data. This data is used later to train a machine learning model.

A **room impulse response** is often called an **RIR**. In simple words, an RIR is a short sound signal that shows how sound echoes inside a room. If a room is big, small, empty, or has soft walls, the RIR changes.

The project has two main parts:

1. **Notebooks** in the `notebooks/` folder. These are the files you open and run.
2. **Python code** in the `src/` folder. These files do the real work behind the notebooks.

You do not need to understand all code before using the project. Start with debug mode.

---

## Very short guide

For most users, use only this notebook:

```text
notebooks/12_one_click_data_generation.ipynb
```

Set this inside the notebook:

```python
RUN_MODE = "debug"
```

Then run all cells.

Do not start with:

```python
RUN_MODE = "paper_full"
```

Paper full mode makes a very large dataset. It can take many hours.

---

## Simple words used in this project

| Word | Simple meaning |
|---|---|
| RIR | A short signal that shows the echoes in a room. |
| Synthetic data | Fake but controlled data made by code. |
| Real data | Real recorded room sound data. |
| Room geometry | The room size: length, width, and height. |
| Reflection coefficient | A number that says how much a wall reflects sound. |
| Source | The place where the sound starts. |
| Receiver | The place where the microphone/listener is. |
| Image source method | A math method to create room echoes in a box-shaped room. |
| HDF5 / `.h5` file | A big data file that stores many arrays together. |
| Manifest | A small JSON file that says what was generated. |
| Validation | Checks that the data is correct. |
| Augmentation | Small changes added to data, like noise or missing sound pulses. |

---

# Part 1: What each notebook does

## `00_project_and_paper_data_overview.ipynb`

### What it does

This notebook explains the full project. It tells you what data the paper uses and what this project can create.

It explains:

- clean synthetic data,
- semi-blind data,
- reflection coefficient data,
- frequency band data,
- averaging data,
- augmented data,
- real BUT ReverbDB data,
- linking data.

### Main code files used

- `src/room_acoustics_data_generation/paper_specs.py`
- `src/room_acoustics_data_generation/config.py`
- `src/room_acoustics_data_generation/paths.py`

### Output

This notebook mostly explains things. It may show tables, but it does not need to create a large dataset.

---

## `01_test_rir_generator_on_one_room.ipynb`

### What it does

This notebook tests if the RIR generator works.

It creates one example room, one sound source, and one receiver. Then it creates one RIR and plots it.

This is the first real test of the project.

### Why it is important

If this notebook works, the basic sound simulation is working.

### Main code files used

- `src/room_acoustics_data_generation/rir/backend.py`
- `src/room_acoustics_data_generation/rir/image_source.py`
- `src/room_acoustics_data_generation/rir/fractional_delay.py`
- `src/room_acoustics_data_generation/rir/validation.py`
- `src/room_acoustics_data_generation/visualization/plot_rirs.py`

### Output

It shows:

- one RIR plot,
- the RIR shape,
- the direct sound arrival time,
- simple information about the room.

---

## `02_generate_synthetic_clean_dataset.ipynb`

### What it does

This notebook creates the main clean synthetic dataset.

It makes many RIRs from random rooms. Each room has random wall reflection values and random source and receiver positions.

### What this data is used for

This is the main dataset for room geometry estimation. Later, a model can learn to guess room size from the RIR.

### Main code files used

- `src/room_acoustics_data_generation/generation/clean_geometry.py`
- `src/room_acoustics_data_generation/sampling/rooms.py`
- `src/room_acoustics_data_generation/sampling/positions.py`
- `src/room_acoustics_data_generation/sampling/coefficients.py`
- `src/room_acoustics_data_generation/rir/backend.py`
- `src/room_acoustics_data_generation/storage/hdf5_store.py`
- `src/room_acoustics_data_generation/storage/manifests.py`
- `src/room_acoustics_data_generation/validation/dataset_report.py`

### Output

The data is saved here:

```text
data/generated/synthetic_clean/
```

The main file is like:

```text
synthetic_clean_debug.h5
```

or:

```text
synthetic_clean_paper_full.h5
```

---

## `03_generate_synthetic_semiblind_dataset.ipynb`

### What it does

This notebook creates semi-blind synthetic data.

Semi-blind means the source and receiver keep the same relative distance rule. Their exact place can still change, but the relation between them is fixed.

### What this data is used for

This data is used to test if room size estimation becomes easier when one unknown thing is removed.

### Main code files used

- `src/room_acoustics_data_generation/generation/semiblind_geometry.py`
- `src/room_acoustics_data_generation/sampling/semiblind.py`
- `src/room_acoustics_data_generation/sampling/positions.py`
- `src/room_acoustics_data_generation/rir/backend.py`
- `src/room_acoustics_data_generation/storage/hdf5_store.py`
- `src/room_acoustics_data_generation/storage/manifests.py`

### Output

The data is saved here:

```text
data/generated/synthetic_semiblind/
```

---

## `04_generate_reflection_coefficient_dataset.ipynb`

### What it does

This notebook creates data for wall reflection estimation.

Each room has six wall reflection values. These six values say how much each wall reflects sound.

### What this data is used for

Later, a model can learn to guess the six wall reflection values from one RIR.

### Main code files used

- `src/room_acoustics_data_generation/generation/reflection_dataset.py`
- `src/room_acoustics_data_generation/generation/clean_geometry.py`
- `src/room_acoustics_data_generation/sampling/coefficients.py`
- `src/room_acoustics_data_generation/rir/reflection_coefficients.py`
- `src/room_acoustics_data_generation/storage/hdf5_store.py`

### Output

The data is saved here:

```text
data/generated/synthetic_reflection/
```

The file stores both:

- unsorted reflection values,
- sorted reflection values.

---

## `05_generate_frequency_dependent_dataset.ipynb`

### What it does

This notebook creates frequency-band data.

Sound can be split into low, middle, and high frequency parts. This notebook filters the RIR into these parts.

The bands are:

- 0 to 1000 Hz,
- 1000 to 2000 Hz,
- 2000 to 4000 Hz.

### What this data is used for

This data is used when wall reflection may change with frequency.

### Main code files used

- `src/room_acoustics_data_generation/generation/frequency_dependent.py`
- `src/room_acoustics_data_generation/generation/clean_geometry.py`
- `src/room_acoustics_data_generation/storage/hdf5_store.py`
- `src/room_acoustics_data_generation/visualization/plot_rirs.py`

### Output

The data is saved here:

```text
data/generated/synthetic_frequency_dependent/
```

It stores:

- full-band RIR,
- low-band RIR,
- middle-band RIR,
- high-band RIR.

---

## `06_generate_averaging_test_dataset.ipynb`

### What it does

This notebook creates several RIRs for the same room.

By default, it creates 16 RIRs per room. The room size stays the same, but the source and receiver positions change.

### What this data is used for

Later, a model can make several guesses for the same room. The guesses can be averaged to get a better final answer.

### Main code files used

- `src/room_acoustics_data_generation/generation/averaging_dataset.py`
- `src/room_acoustics_data_generation/sampling/rooms.py`
- `src/room_acoustics_data_generation/sampling/positions.py`
- `src/room_acoustics_data_generation/sampling/coefficients.py`
- `src/room_acoustics_data_generation/rir/backend.py`
- `src/room_acoustics_data_generation/storage/hdf5_store.py`

### Output

The data is saved here:

```text
data/generated/synthetic_averaging/
```

---

## `07_generate_augmented_transfer_dataset.ipynb`

### What it does

This notebook creates data that is less clean and more like real data.

It first makes clean synthetic RIRs. Then it changes them using augmentation.

Examples:

- add background noise,
- add random sound pulses,
- delete random sound pulses,
- make a simple obstacle blocking effect,
- add an ARD-like effect.

### What this data is used for

This helps later when moving from synthetic data to real room data.

### Main code files used

- `src/room_acoustics_data_generation/generation/augmented_transfer.py`
- `src/room_acoustics_data_generation/augmentation/pipeline.py`
- `src/room_acoustics_data_generation/augmentation/noise.py`
- `src/room_acoustics_data_generation/augmentation/random_pulses.py`
- `src/room_acoustics_data_generation/augmentation/obstacle_blocking.py`
- `src/room_acoustics_data_generation/augmentation/ard_like.py`
- `src/room_acoustics_data_generation/storage/hdf5_store.py`

### Output

The data is saved here:

```text
data/generated/synthetic_augmented_transfer/
```

It also stores the augmentation type for each RIR.

---

## `08_prepare_real_but_reverbdb_dataset.ipynb`

### What it does

This notebook prepares real recorded RIR data from BUT ReverbDB.

It only works if you have the real data archive.

Put the archive here:

```text
data/external/uploads/BUT_ReverbDB_rel_19_06_RIR-Only.tgz
```

Then run the notebook.

### What it does step by step

It:

1. finds the archive,
2. extracts it,
3. finds the audio files,
4. reads room information,
5. resamples audio to 8000 Hz,
6. cuts or pads each RIR to 4096 samples,
7. saves the processed real data.

### Main code files used

- `src/room_acoustics_data_generation/real_data/but_reverbdb_extract.py`
- `src/room_acoustics_data_generation/real_data/but_reverbdb_index.py`
- `src/room_acoustics_data_generation/real_data/but_reverbdb_metadata.py`
- `src/room_acoustics_data_generation/real_data/but_reverbdb_preprocess.py`
- `src/room_acoustics_data_generation/storage/hdf5_store.py`

### Output

The data is saved here:

```text
data/processed/real_but_reverbdb/
```

If the archive is missing, the notebook will say that real data was not found.

---

## `09_generate_linking_dataset.ipynb`

### What it does

This notebook creates data that links room size with wall reflection values.

A room has three main size values:

- one for length,
- one for width,
- one for height.

Each size value has two opposite walls. This notebook pairs each room size with its two wall reflection values.

### What this data is used for

Later, a model can learn not only the reflection values, but also which wall pair they belong to.

### Main code files used

- `src/room_acoustics_data_generation/generation/linking_dataset.py`
- `src/room_acoustics_data_generation/rir/reflection_coefficients.py`
- `src/room_acoustics_data_generation/sampling/rooms.py`
- `src/room_acoustics_data_generation/sampling/coefficients.py`
- `src/room_acoustics_data_generation/rir/backend.py`
- `src/room_acoustics_data_generation/storage/hdf5_store.py`

### Output

The data is saved here:

```text
data/generated/synthetic_linking/
```

---

## `10_validate_all_datasets.ipynb`

### What it does

This notebook checks the generated data.

It checks things like:

- every RIR has the right length,
- values are not NaN,
- values are not infinite,
- room sizes are in the correct range,
- reflection values are between 0 and 1,
- train, validation, and test split is correct.

### Main code files used

- `src/room_acoustics_data_generation/validation/shape_checks.py`
- `src/room_acoustics_data_generation/validation/finite_checks.py`
- `src/room_acoustics_data_generation/validation/range_checks.py`
- `src/room_acoustics_data_generation/validation/split_checks.py`
- `src/room_acoustics_data_generation/validation/dataset_report.py`
- `src/room_acoustics_data_generation/storage/hdf5_store.py`

### Output

Reports are saved here:

```text
outputs/dataset_reports/
```

---

## `11_visualize_all_datasets.ipynb`

### What it does

This notebook makes plots.

It shows examples of:

- clean RIRs,
- augmented RIRs,
- frequency-band RIRs,
- room size histograms,
- reflection value histograms,
- source and receiver distances.

### Main code files used

- `src/room_acoustics_data_generation/visualization/plot_rirs.py`
- `src/room_acoustics_data_generation/visualization/plot_histograms.py`
- `src/room_acoustics_data_generation/visualization/plot_room_geometry.py`
- `src/room_acoustics_data_generation/visualization/plot_reflection_coefficients.py`
- `src/room_acoustics_data_generation/visualization/plot_augmented_examples.py`
- `src/room_acoustics_data_generation/storage/hdf5_store.py`

### Output

Figures are shown in the notebook and may be saved here:

```text
outputs/figures/
```

---

## `12_one_click_data_generation.ipynb`

### What it does

This is the main notebook.

It can run the whole data pipeline from one place.

You can turn parts on or off with these switches:

```python
GENERATE_CLEAN_SYNTHETIC = True
GENERATE_SEMIBLIND = True
GENERATE_REFLECTION = True
GENERATE_FREQUENCY_DEPENDENT = True
GENERATE_AVERAGING = True
GENERATE_AUGMENTED_TRANSFER = True
PREPARE_REAL_BUT_REVERBDB = False
GENERATE_LINKING = True
VALIDATE_ALL = True
VISUALIZE_EXAMPLES = True
```

### Best way to use it

First use:

```python
RUN_MODE = "debug"
```

After everything works, use:

```python
RUN_MODE = "paper_full"
```

### Main code files used

This notebook uses almost all generator files:

- `src/room_acoustics_data_generation/generation/clean_geometry.py`
- `src/room_acoustics_data_generation/generation/semiblind_geometry.py`
- `src/room_acoustics_data_generation/generation/reflection_dataset.py`
- `src/room_acoustics_data_generation/generation/frequency_dependent.py`
- `src/room_acoustics_data_generation/generation/averaging_dataset.py`
- `src/room_acoustics_data_generation/generation/augmented_transfer.py`
- `src/room_acoustics_data_generation/generation/linking_dataset.py`
- `src/room_acoustics_data_generation/real_data/but_reverbdb_extract.py`
- `src/room_acoustics_data_generation/real_data/but_reverbdb_index.py`
- `src/room_acoustics_data_generation/real_data/but_reverbdb_preprocess.py`
- `src/room_acoustics_data_generation/validation/dataset_report.py`
- `src/room_acoustics_data_generation/visualization/plot_rirs.py`

### Output

It can create all generated datasets, reports, manifests, and figures.

---

# Part 2: What the main code files do

The notebooks are easy to run. The code files in `src/` do the work.

This section explains the main code files.

---

## Project setup files

### `src/room_acoustics_data_generation/config.py`

Loads YAML config files.

A config file tells the project things like:

- how many samples to create,
- sample rate,
- RIR length,
- room size range,
- where to save the data.

Main functions:

- `load_config()`
- `load_run_config()`
- `load_merged_config()`
- `validate_config()`

---

### `src/room_acoustics_data_generation/constants.py`

Stores fixed values used many times.

Examples:

- speed of sound,
- sample rate,
- RIR length,
- dataset names.

---

### `src/room_acoustics_data_generation/paper_specs.py`

Stores values taken from the paper.

Examples:

- 400000 synthetic RIRs,
- 8000 Hz sample rate,
- 4096 samples per RIR,
- room size ranges,
- train/validation/test split.

This file does not generate data. It only stores information.

---

### `src/room_acoustics_data_generation/paths.py`

Finds project folders and file paths.

It helps notebooks work even if you open them from another folder.

Main functions:

- `find_project_root()`
- `config_path()`
- `dataset_output_path()`
- `add_src_to_path()`

---

### `src/room_acoustics_data_generation/seed.py`

Sets the random seed.

This helps make the same random data again.

Main functions:

- `seed_everything()`
- `rng_from_config()`

---

### `src/room_acoustics_data_generation/logging_utils.py`

Creates logs.

Logs are text records that say what happened when the code ran.

Logs are saved here:

```text
outputs/logs/
```

---

# RIR generation code

These files create the room echo signal.

---

### `src/room_acoustics_data_generation/rir/backend.py`

This is the main RIR entry point.

The notebooks usually call this file when they need to create an RIR.

Main function:

```python
generate_rir()
```

It can use:

- the custom RIR generator, or
- an external package if available.

---

### `src/room_acoustics_data_generation/rir/image_source.py`

This is the custom image source method.

It creates echoes for a box-shaped room.

It uses:

- room size,
- source position,
- receiver position,
- wall reflection values,
- sample rate,
- RIR length.

Main function:

```python
generate_rir_custom()
```

---

### `src/room_acoustics_data_generation/rir/rir_generator_wrapper.py`

This tries to use the external `rir-generator` package.

If it cannot use it correctly, it falls back to the custom code.

Main function:

```python
generate_rir_external_or_fallback()
```

---

### `src/room_acoustics_data_generation/rir/fractional_delay.py`

This places sound pulses at the right time sample.

Sometimes an echo arrives between two samples. This file handles that.

Main functions:

- `add_integer_impulse()`
- `add_linear_fractional_impulse()`
- `add_sinc_fractional_impulse()`
- `add_fractional_impulse()`

---

### `src/room_acoustics_data_generation/rir/reflection_coefficients.py`

This works with wall reflection values.

Main functions:

- `sort_coefficients()`
- `reflection_to_absorption()`
- `group_opposite_wall_pairs()`

---

### `src/room_acoustics_data_generation/rir/validation.py`

This checks one RIR.

It checks:

- correct length,
- no NaN values,
- no infinite values,
- not all zeros.

Main functions:

- `validate_rir()`
- `assert_valid_rir()`

---

# Sampling code

These files choose random rooms, positions, and wall values.

---

### `src/room_acoustics_data_generation/sampling/rooms.py`

Chooses random room sizes.

Main functions:

- `sample_room_dimensions()`
- `sort_geometry()`
- `sample_room_batch()`

---

### `src/room_acoustics_data_generation/sampling/positions.py`

Chooses source and receiver positions inside the room.

It also checks that they are not too close to walls or to each other.

Main functions:

- `sample_position()`
- `sample_source_receiver()`
- `sample_source_receiver_with_fixed_relative()`
- `positions_inside_room()`

---

### `src/room_acoustics_data_generation/sampling/coefficients.py`

Chooses random wall reflection values.

Main functions:

- `sample_reflection_coefficients()`
- `sort_reflection_coefficients()`
- `sample_reflection_batch()`

---

### `src/room_acoustics_data_generation/sampling/semiblind.py`

Chooses source and receiver positions for the semi-blind dataset.

Main function:

```python
sample_semiblind_source_receiver()
```

---

# Dataset generation code

These files create full datasets and save them.

---

### `src/room_acoustics_data_generation/generation/clean_geometry.py`

Creates the main clean synthetic dataset.

Main function:

```python
generate_clean_geometry_dataset()
```

It saves:

- RIRs,
- room sizes,
- reflection values,
- source positions,
- receiver positions,
- train/validation/test split labels.

---

### `src/room_acoustics_data_generation/generation/semiblind_geometry.py`

Creates the semi-blind dataset.

Main function:

```python
generate_semiblind_geometry_dataset()
```

---

### `src/room_acoustics_data_generation/generation/reflection_dataset.py`

Creates the reflection coefficient dataset.

Main function:

```python
generate_reflection_dataset()
```

---

### `src/room_acoustics_data_generation/generation/frequency_dependent.py`

Creates the frequency-band dataset.

Main functions:

- `design_subband_filters()`
- `filter_rir_subbands()`
- `filter_frequency_responses()`
- `generate_frequency_dependent_dataset()`

---

### `src/room_acoustics_data_generation/generation/averaging_dataset.py`

Creates many RIRs for the same room.

Main function:

```python
generate_averaging_dataset()
```

---

### `src/room_acoustics_data_generation/generation/augmented_transfer.py`

Creates augmented synthetic data.

Main function:

```python
generate_augmented_transfer_dataset()
```

---

### `src/room_acoustics_data_generation/generation/linking_dataset.py`

Creates the linking dataset.

Main functions:

- `linked_label_from_geometry_and_coefficients()`
- `generate_linking_dataset()`

---

# Augmentation code

These files make clean RIRs look more like real RIRs.

---

### `src/room_acoustics_data_generation/augmentation/noise.py`

Adds Gaussian noise.

Main functions:

- `add_gaussian_noise()`
- `add_random_gaussian_noise()`

---

### `src/room_acoustics_data_generation/augmentation/random_pulses.py`

Adds or deletes small sound pulses.

Main function:

```python
apply_random_pulses()
```

---

### `src/room_acoustics_data_generation/augmentation/obstacle_blocking.py`

Creates a simple obstacle effect.

Main function:

```python
approximate_obstacle_blocking()
```

This is an approximation. It is not a perfect real obstacle simulation.

---

### `src/room_acoustics_data_generation/augmentation/ard_like.py`

Creates an ARD-like effect.

Main function:

```python
apply_ard_like_augmentation()
```

This is an approximation to the paper's ARD augmentation, not an exact implementation.

---

### `src/room_acoustics_data_generation/augmentation/pipeline.py`

Chooses and applies one augmentation.

Main functions:

- `available_augmentations()`
- `apply_augmentation()`
- `metadata_to_json()`

---

# Real data code

These files prepare BUT ReverbDB if you have the archive.

---

### `src/room_acoustics_data_generation/real_data/but_reverbdb_extract.py`

Finds and extracts the BUT ReverbDB archive.

Main functions:

- `find_but_reverbdb_archive()`
- `extract_but_reverbdb()`

---

### `src/room_acoustics_data_generation/real_data/but_reverbdb_index.py`

Finds real RIR files after extraction.

Main function:

```python
index_but_reverbdb()
```

It creates a table of files and room information.

---

### `src/room_acoustics_data_generation/real_data/but_reverbdb_metadata.py`

Tries to read room names, room types, and room sizes from file and folder names or metadata.

Main functions:

- `infer_room_name()`
- `infer_room_type()`
- `parse_geometry_from_text()`
- `find_metadata_file()`
- `parse_metadata_for_file()`

---

### `src/room_acoustics_data_generation/real_data/but_reverbdb_preprocess.py`

Prepares real RIRs for this project.

It:

- loads audio,
- makes it mono if needed,
- changes sample rate to 8000 Hz,
- cuts or pads to 4096 samples,
- normalizes the signal,
- saves the processed data.

Main function:

```python
preprocess_but_reverbdb()
```

---

# Storage code

These files save and load data.

---

### `src/room_acoustics_data_generation/storage/hdf5_store.py`

Saves and loads HDF5 `.h5` files.

Main items:

- `HDF5DatasetWriter`
- `write_hdf5_from_dict()`
- `read_hdf5_summary()`
- `load_hdf5_arrays()`

This is the main storage file.

---

### `src/room_acoustics_data_generation/storage/zarr_store.py`

Optional Zarr storage.

Main functions:

- `write_zarr_from_dict()`
- `read_zarr_summary()`

---

### `src/room_acoustics_data_generation/storage/numpy_store.py`

Simple NumPy storage for small debug use.

Main functions:

- `save_npz()`
- `load_npz()`

---

### `src/room_acoustics_data_generation/storage/manifests.py`

Writes manifest files and the assumptions report.

A manifest is a small JSON file that records what was created.

Main functions:

- `collect_assumptions()`
- `write_assumptions_report()`
- `write_manifest()`

Manifest files are saved here:

```text
outputs/dataset_manifests/
```

---

# Validation code

These files check if the generated data is good.

---

### `src/room_acoustics_data_generation/validation/shape_checks.py`

Checks array shapes.

Main function:

```python
check_shapes()
```

---

### `src/room_acoustics_data_generation/validation/finite_checks.py`

Checks that values are valid numbers.

Main function:

```python
check_finite_and_energy()
```

---

### `src/room_acoustics_data_generation/validation/range_checks.py`

Checks that values are in expected ranges.

Main function:

```python
check_ranges()
```

---

### `src/room_acoustics_data_generation/validation/split_checks.py`

Checks train, validation, and test split counts.

Main function:

```python
check_splits()
```

---

### `src/room_acoustics_data_generation/validation/dataset_report.py`

Creates a full dataset report.

Main function:

```python
generate_dataset_report()
```

Reports are saved here:

```text
outputs/dataset_reports/
```

---

# Visualization code

These files make plots.

---

### `src/room_acoustics_data_generation/visualization/plot_rirs.py`

Plots RIR signals.

Main functions:

- `plot_rir()`
- `plot_first_100ms()`
- `plot_clean_vs_augmented()`
- `plot_subband_comparison()`

---

### `src/room_acoustics_data_generation/visualization/plot_histograms.py`

Plots histograms.

A histogram shows the spread of values.

Main functions:

- `plot_room_dimension_histograms()`
- `plot_reflection_histograms()`
- `plot_source_receiver_distance_histogram()`
- `plot_rir_energy_histogram()`

---

### `src/room_acoustics_data_generation/visualization/plot_room_geometry.py`

Plots a simple room view with source and receiver positions.

Main function:

```python
plot_room_topdown()
```

---

### `src/room_acoustics_data_generation/visualization/plot_reflection_coefficients.py`

Plots wall reflection values.

Main function:

```python
plot_reflection_coefficients()
```

---

### `src/room_acoustics_data_generation/visualization/plot_augmented_examples.py`

Plots clean and augmented RIR examples.

Main function:

```python
plot_augmented_example()
```

---

# Config files

Config files are in:

```text
configs/
```

They tell the project what to generate.

| Config file | What it controls |
|---|---|
| `data_debug.yaml` | Small, fast settings for testing. |
| `data_paper_full.yaml` | Large paper-scale settings. |
| `synthetic_clean.yaml` | Clean synthetic dataset settings. |
| `synthetic_semiblind.yaml` | Semi-blind dataset settings. |
| `synthetic_reflection.yaml` | Reflection coefficient dataset settings. |
| `synthetic_frequency_dependent.yaml` | Frequency-band dataset settings. |
| `synthetic_averaging.yaml` | Averaging dataset settings. |
| `synthetic_augmented_transfer.yaml` | Augmented data settings. |
| `synthetic_linking.yaml` | Linking dataset settings. |
| `real_but_reverbdb.yaml` | Real BUT ReverbDB settings. |

---

# Tests

Tests are in:

```text
tests/
```

They check that important code parts work.

| Test file | What it checks |
|---|---|
| `test_config_loading.py` | Config files load correctly. |
| `test_room_sampling.py` | Room sizes are sampled correctly. |
| `test_position_sampling.py` | Source and receiver positions are valid. |
| `test_reflection_sampling.py` | Wall reflection values are valid. |
| `test_rir_shapes.py` | RIR generator returns the right shape. |
| `test_hdf5_storage.py` | HDF5 save and load works. |
| `test_augmentation.py` | Augmentation keeps the RIR valid. |
| `test_real_data_indexing.py` | Real data indexing works on a small test folder. |

---

# Best running order

## First time

Run only these:

```text
00_project_and_paper_data_overview.ipynb
01_test_rir_generator_on_one_room.ipynb
02_generate_synthetic_clean_dataset.ipynb
10_validate_all_datasets.ipynb
11_visualize_all_datasets.ipynb
```

Use debug mode.

## After the first test works

Run:

```text
12_one_click_data_generation.ipynb
```

Use:

```python
RUN_MODE = "debug"
```

## For full paper-scale data

Run:

```text
12_one_click_data_generation.ipynb
```

Use:

```python
RUN_MODE = "paper_full"
```

Only do this after debug mode works.

---

# Where data is saved

| Dataset | Save folder |
|---|---|
| Clean synthetic | `data/generated/synthetic_clean/` |
| Semi-blind | `data/generated/synthetic_semiblind/` |
| Reflection coefficients | `data/generated/synthetic_reflection/` |
| Frequency-dependent | `data/generated/synthetic_frequency_dependent/` |
| Averaging | `data/generated/synthetic_averaging/` |
| Augmented transfer | `data/generated/synthetic_augmented_transfer/` |
| Linking | `data/generated/synthetic_linking/` |
| Real BUT ReverbDB | `data/processed/real_but_reverbdb/` |
| Manifests | `outputs/dataset_manifests/` |
| Reports | `outputs/dataset_reports/` |
| Figures | `outputs/figures/` |
| Logs | `outputs/logs/` |

---

# Simple mental picture

Think of the project like this:

```text
configs/        = settings
notebooks/      = buttons you run
src/            = tools behind the buttons
data/           = generated datasets
outputs/        = reports, logs, and figures
```

The notebooks are the user interface.

The `src/` files are the engine.

The `.h5` files are the final data.

The reports tell you if the data is okay.
