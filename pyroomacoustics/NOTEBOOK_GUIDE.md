# Notebook Guide

This file explains the notebooks in simple English.

## 00_get_started.ipynb

Use this first.

It checks that Python can import `pyroomacoustics` and this project package.

## 01_generate_one_room_rir.ipynb

This is the first real example.

It creates:

- one rectangular room,
- one source,
- one microphone,
- one RIR.

It plots the RIR and the room layout.

## 02_compare_room_settings.ipynb

This notebook makes different rooms.

You can see how room size and RT60 change the RIR.

A longer RT60 usually means the room has more reverberation.

## 03_simulate_audio_in_room.ipynb

This notebook creates a simple dry sound.

Then it simulates how this sound is heard by a microphone in the room.

It saves two `.wav` files:

- dry sound,
- reverberant microphone sound.

## 04_generate_small_dataset.ipynb

This notebook creates a small dataset.

It saves an `.h5` file with many random rooms and RIRs.

Use this if you want a small dataset for later testing.

## 05_view_generated_dataset.ipynb

This notebook opens the `.h5` dataset.

It shows:

- dataset keys,
- shapes,
- example room data,
- example RIR plots.
