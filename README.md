# Multimodal Emotion Recognition from EEG and Eye Movements on SEED-VII

This repository implements a **Multi-View Adaptive Emotion Transformer (MAET)** for 7-class emotion recognition from **EEG** and **eye-tracking** features on the **SEED-VII** dataset.

## Overview

Facial expressions and voice tone can be consciously masked, whereas brain signals and involuntary eye movements directly reflect emotional arousal and cognitive state. This project classifies **7 emotions** (`Neutral`, `Sad`, `Fear`, `Happy`, `Disgust`, `Surprise`, `Anger`) using pre-computed EEG Differential Entropy (DE) features and eye-movement features on **unseen video clips**.

### Key Features

- **Multi-View Adaptive Emotion Transformer (MAET)**: Projects EEG (`310-D`) and eye-movement (`33-D`) features through $K=5$ sigmoid-gated linear views into `32-D` tokens, processed by a shared 3-layer Transformer encoder (`4` attention heads, `105,813` parameters).
- **Flexible Modality Support**: Supports `eeg`, `eye`, and `multimodal` (`EEG + eye`) training and evaluation.
- **Strict Clip-Wise Evaluation**: Splits by video clip (`66` training clips / `56,222` windows vs. `14` validation clips / `13,520` windows) across all `20` subjects so no windows from a validation video leak into training.
- **Clip-Level Majority Voting & Signal Visualization**: Aggregates window-level predictions across each clip and visualizes predicted emotion trajectories alongside normalized EEG and eye signals.

## Repository Structure

```text
emotion-recognisation/
├── run.py                         # Train MAET (eeg, eye, or multimodal)
├── evaluate.py                    # Evaluate checkpoint on unseen validation clips
├── demo.py                        # Interactive clip-by-clip prediction & majority vote demo
├── plot_clip_signal.py            # Window-level emotion trajectory & signal timeline per clip
├── plot_all_clips_overview.py     # All 14 validation clips comparison & signal summary
├── checkpoints/                   # Saved model weights (.pth, excluded from git)
├── requirements.txt               # Python dependencies
└── README.md
