# Pyroomacoustics Playground

This is a small project for playing with room acoustics using `pyroomacoustics`.

It is **not** a full paper reproduction project. It is a simple project for learning and testing.

You can use it to:

- create one simple room,
- generate a room impulse response, also called an RIR,
- compare small and large rooms,
- simulate a sound playing inside a room,
- save a small dataset of RIRs,
- view a few examples from the saved dataset.

## What is an RIR?

An RIR means **room impulse response**.

It shows how sound travels from a source to a microphone in a room.

A short sound goes out. The microphone hears:

1. the direct sound,
2. early echoes from walls,
3. later reverberation.

This signal is useful for audio machine learning and room acoustics.

## Main library

This project uses:

```text
pyroomacoustics
```

The main functions/classes used are:

- `pra.ShoeBox(...)` to create a rectangular room,
- `pra.inverse_sabine(...)` to choose wall absorption from a target RT60,
- `room.compute_rir()` to create RIRs,
- `room.simulate()` to create microphone audio.

## Install

Open a terminal in this folder and run:

```bash
python -m venv .venv
```

On Windows Git Bash:

```bash
source .venv/Scripts/activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Then install:

```bash
pip install -r requirements.txt
pip install -e .
```

Then start Jupyter:

```bash
jupyter notebook
```

Open the `notebooks/` folder.

## Notebook order

Run the notebooks in this order:

```text
00_get_started.ipynb
01_generate_one_room_rir.ipynb
02_compare_room_settings.ipynb
03_simulate_audio_in_room.ipynb
04_generate_small_dataset.ipynb
05_view_generated_dataset.ipynb
```

## What each notebook does

### 00_get_started.ipynb

Checks that the project and `pyroomacoustics` work.

### 01_generate_one_room_rir.ipynb

Creates one room, one source, and one microphone.

It generates and plots one RIR.

### 02_compare_room_settings.ipynb

Creates several rooms with different room sizes and RT60 values.

It shows how the RIR changes.

### 03_simulate_audio_in_room.ipynb

Creates a short dry sound.

Then it plays that sound inside a simulated room.

It saves the reverberant microphone signal.

### 04_generate_small_dataset.ipynb

Generates a small `.h5` dataset of random rooms and RIRs.

This is useful if you want small data for testing later ML code.

### 05_view_generated_dataset.ipynb

Opens the `.h5` dataset.

It shows shapes, metadata, example RIRs, and simple histograms.

## Important folders

```text
configs/       Small YAML settings files
notebooks/     Jupyter notebooks
src/           Python helper code
data/generated/ Saved RIR datasets and audio examples
outputs/       Figures and reports
```

## Generated files

Notebook 04 saves something like:

```text
data/generated/small_rir_dataset.h5
```

Notebook 03 saves:

```text
data/generated/dry_test_signal.wav
data/generated/reverb_mic_signal.wav
```

## This project is small on purpose

The earlier paper project was large and strict.

This project is more like a sandbox. It is for trying ideas before building a bigger dataset.
