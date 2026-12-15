<div align="center">

# Real-Time Driver Drowsiness Detection
### Hybrid Swin Transformer–LSTM with a Fuzzy Mamdani Expert System

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.56-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceMesh-0097A7?logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Daffa%20Nayottama-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/daffanayottama/)

A webcam-based system that watches the driver's eyes, learns what drowsiness looks like over time,
and raises a **NORMAL / WARNING / DANGER** alert in real time — built end-to-end from data collection
to a working web application.

</div>

## Demo

<!-- DEMO_GIF: replaced by assets/demo.gif once the screen recording is ready -->
> 🎬 **Demo video coming soon.** It will show the live app: a 3-second calibration, normal driving (NORMAL),
> talking and laughing without false alarms, slow blinking and yawning (WARNING), and eyes closed for several
> seconds (DANGER + alarm).

<div align="center">
<img src="assets/social_preview.png" alt="Project overview" width="85%">
</div>

---

## Highlights

- **End-to-end ML system** — data collection tool → preprocessing → 4 CNN/Transformer backbones → LSTM
  temporal model → fuzzy expert system → real-time Streamlit app.
- **Own dataset**: built a recording tool and collected **6 participants × 8 videos** in the NTHU-DDD
  format, adding **~62k labelled frames** to the 66k public frames.
- **97.6 % eye-state accuracy** (Swin-T, mean of 3 seeds) on the MRL Eye test set.
- **Fuzzy Mamdani alert logic** that combines the model's probability with the Eye Aspect Ratio:
  improved F1 for **all 4 backbones** and cut the Swin-LSTM false-alarm rate from **35 % to 13 %** of
  normal frames.
- **Real-time evaluation on a held-out person**: **10 / 10** drowsiness events detected,
  **62 % fewer false alarms** than the previous threshold-based prototype, **~27 ms / frame (~37 FPS)**.
- **Rigorous evaluation**: subject-wise splits, 3 random seeds, hyperparameters tuned with Optuna on
  validation only, test set opened **once** and locked with SHA-256 hashes, trivial baseline and
  McNemar tests reported.
- **Software engineering**: shared `src/` package used by notebooks *and* app (no train/serve skew),
  pytest suite, pinned environments, runs on NVIDIA CUDA, Apple Silicon (MPS) and CPU.

## Table of Contents

1. [Problem](#1-problem)
2. [Solution Overview](#2-solution-overview)
3. [Data](#3-data)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Key Findings & Limitations](#6-key-findings--limitations)
7. [The Application](#7-the-application)
8. [Project Structure](#8-project-structure)
9. [How to Run](#9-how-to-run)
10. [Tech Stack](#10-tech-stack)
11. [Author](#11-author)

---

## 1. Problem

Drowsy driving is a major cause of road accidents, and a drowsy driver often does not notice it in time.
A **Driver Monitoring System (DMS)** can warn the driver early, but it has to balance two risks:

| Risk | Consequence |
|---|---|
| **Missed drowsiness** (false negative) | No warning when it is needed — safety risk. |
| **False alarm** (false positive) | Annoying alerts while talking, laughing or looking around → the driver turns the system off. |

**Goal:** detect drowsiness from a regular webcam in real time, using **temporal patterns** (not a single
frame) and **interpretable alert rules**, while keeping false alarms low.

## 2. Solution Overview

<div align="center">
<img src="assets/pipeline.png" alt="System pipeline" width="100%">
</div>

1. **MediaPipe FaceMesh** finds 478 facial landmarks, crops both eyes (224 × 224, grayscale) and computes the
   **Eye Aspect Ratio (EAR)** — how open the eyes are.
2. **Swin Transformer (Swin-T)**, trained to classify open/closed eyes on the MRL Eye dataset, is used as a
   frozen feature extractor (512-d vector per frame, averaged over both eyes).
3. An **LSTM with additive attention** reads a sliding window of **30 frames (~1 s)** and outputs the
   probability of drowsiness.
4. A **Fuzzy Mamdani expert system** combines *P(drowsy)* and *EAR relative to the driver's own baseline*
   (3-second calibration) through 9 human-readable IF–THEN rules into an **alertness score (0–100)** and a
   level: **NORMAL / WARNING / DANGER**.

<details>
<summary><b>Fuzzy rule base (9 rules)</b></summary>

| P(drowsy) \ EAR | OPEN | DROOPY | CLOSED |
|---|---|---|---|
| **LOW** | NORMAL | NORMAL | WARNING* |
| **MEDIUM** | NORMAL | WARNING | DANGER |
| **HIGH** | WARNING | DANGER | DANGER |

When the model and the eyes disagree, the system chooses the cautious middle (WARNING).
\*In the app this rule is set to NORMAL so that squinting (e.g. laughing) without any drowsiness signal from
the model does not trigger an alarm — a decision made on validation data.

Inference: fuzzification → AND = min → aggregation = max → centroid defuzzification. Membership functions
were calibrated on validation data with an 840-combination grid search
([`notebooks/11_Fuzzy_Mamdani.ipynb`](notebooks/11_Fuzzy_Mamdani.ipynb)).

<img src="results/figures/11_membership_functions.png" alt="Fuzzy membership functions" width="100%">
</details>

## 3. Data

| Dataset | Content | Used for |
|---|---|---|
| [MRL Eye Dataset](http://mrl.cs.vsb.cz/eyedataset) | 84,898 infrared eye images (open / closed), 37 people | Training the eye-state backbones |
| [NTHU-DDD](http://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/) | 66,521 video frames, 4 subjects, 4 scenarios | Training the temporal (LSTM) model |
| **Self-recorded** (this project) | 62,232 webcam frames, **6 participants**, 8 videos each (with/without glasses × 4 scenarios) | Training + real-time evaluation |

The self-recorded data was collected with [`tools/perekam/rekam_data.py`](tools/perekam/rekam_data.py),
a recording tool that guides each participant through the NTHU-DDD scenarios (non-sleepy, yawning,
slow blink with nodding, sleepy combination), performs automatic quality checks, and exports frames and
labels in the same format as NTHU-DDD ([recording protocol](docs/Panduan_Perekaman_Data.md), in Indonesian).

> **Privacy:** none of the datasets are included in this repository. The self-recorded videos contain the
> faces of real participants and **will not be shared**. Images showing faces were removed from the notebook
> outputs; the code that produced them is unchanged.

**Subject-wise split** (no person appears in more than one split):

| Split | NTHU-DDD | Self-recorded | Frames | 30-frame sequences |
|---|---|---|---|---|
| Train | 001, 005 | 101, 102, 103, 105 | 82,003 | 15,658 |
| Validation | 002 | 104 | 29,424 | 2,791 |
| Test | 006 | 106 | 17,326 | 1,644 |

## 4. Methodology

| Stage | What was done | Notebooks |
|---|---|---|
| **1. Eye-state backbone** | 4 backbones (custom CNN, MobileNetV3-Small, VGG19-BN, Swin-T) trained on MRL Eye with CLAHE + augmentation, **3 seeds each**, fully deterministic training | `01`–`03` |
| **2. Frame features** | MediaPipe eye crops (verified pixel-identical to the app), 512-d features per frame for all 4 backbones | `04`–`07` |
| **3. Sequences** | 30-frame sliding windows, cut wherever the face is lost, labels never mixed across segments | `08` |
| **4. Temporal model** | LSTM + attention; LR range test + **Optuna** (8 studies × 30 trials); Experiment **A** (NTHU only) vs **B** (NTHU + self-recorded); final models trained with 3 seeds | `09_A`, `09_B` |
| **5. Test evaluation** | Test set opened once, locked with SHA-256 of all 24 models; "always drowsy" baseline; McNemar tests; per-video analysis | `10` |
| **6. Fuzzy expert system** | Mamdani FIS calibrated on validation, compared with LSTM-only and the old threshold logic, for all 4 backbones | `11`, `11_..._Ujimodel` |
| **7. Real-time evaluation** | Raw test videos **replayed frame-by-frame through the real app pipeline**; events detected, time-to-alarm, false alarms per minute per activity, latency | `12` |

The full list of notebooks is in [`notebooks/README.md`](notebooks/README.md).

## 5. Results

### 5.1 Eye-state classification — MRL Eye test set (mean ± std, 3 seeds)

| Backbone | Accuracy | F1 | Params | GPU latency |
|---|---|---|---|---|
| **Swin-T** | **97.59 ± 0.10 %** | **97.46 ± 0.10 %** | 27.9 M | 17.9 ms |
| MobileNetV3-Small | 97.20 ± 0.21 % | 97.05 ± 0.22 % | 1.2 M | 7.9 ms |
| VGG19-BN | 96.78 ± 0.42 % | 96.62 ± 0.43 % | 32.9 M | 6.6 ms |
| Custom CNN | 91.91 ± 1.50 % | 91.48 ± 1.49 % | 0.16 M | 0.8 ms |

Swin-T had the highest accuracy in every seed and the lowest variance.

<img src="results/figures/03_model_comparison.png" alt="Backbone comparison on MRL" width="80%">

### 5.2 Drowsiness detection (30-frame LSTM) — test set, Experiment B, mean of 3 seeds

| Backbone + LSTM | F1-macro (all) | F1 NTHU (IR camera) | F1 webcam | ROC-AUC |
|---|---|---|---|---|
| VGG19-BN | **0.756** | **0.701** | **0.774** | **0.856** |
| **Swin-T** (used in app) | 0.675 | 0.553 | 0.750 | 0.759 |
| Custom CNN | 0.640 | 0.677 | 0.613 | 0.726 |
| MobileNetV3-Small | 0.619 | 0.490 | 0.655 | 0.673 |
| *Baseline: always "drowsy"* | *0.343* | | | *0.500* |

All models clearly beat the trivial baseline, and adding self-recorded data (Experiment B) helped most models.
Swin-T was chosen for the app **before** the test set was opened (it is the focus of the research); on the
test set VGG19 turned out stronger — see [Key Findings](#6-key-findings--limitations).

### 5.3 Fuzzy expert system vs. LSTM alone — test set, per frame, mean of 3 seeds

| Backbone | F1 LSTM only | F1 LSTM + Fuzzy | Δ F1 | False-alarm rate (LSTM → Fuzzy) |
|---|---|---|---|---|
| Custom CNN | 0.639 | 0.726 | +0.088 | 0.187 → 0.126 |
| MobileNetV3-Small | 0.635 | 0.706 | +0.071 | 0.250 → 0.205 |
| VGG19-BN | 0.771 | **0.783** | +0.012 | 0.257 → 0.154 |
| **Swin-T** | 0.702 | 0.755 | +0.052 | **0.351 → 0.133** |

The fuzzy layer improved F1 and reduced false alarms **for every backbone**; the largest drop in false alarms
was for Swin-T, whose main weakness was false alarms on the infrared NTHU videos.

### 5.4 Real-time evaluation — unseen person (subject 106), 8 videos, 10 drowsiness events

The recorded test videos were replayed through the **actual application code** (`streamlit_app/inference.py`).

| System | Events detected | Median / max time to alarm | False alarms per minute | Precision (drowsy) |
|---|---|---|---|---|
| LSTM only | 10 / 10 | 1.7 s / 4.5 s | 9.7 | 0.85 |
| Old threshold logic (prototype) | 10 / 10 | 1.9 s / 4.2 s | 7.7 | 0.87 |
| Fuzzy (notebook calibration) | 10 / 10 | 1.7 s / 4.2 s | 12.1 | 0.85 |
| **Fuzzy (final app setting)** | **10 / 10** | 4.2 s / 9.6 s | **2.9** | **0.97** |

- The final app setting gives **62 % fewer false alarms** than the prototype and **zero false alarms while
  talking, turning the head or laughing**; eyes closed for 5 s always triggered the alarm (≤ 2.6 s).
- **Trade-off:** mild drowsiness (droopy eyes, yawning) is detected later (up to 9.6 s). The app exposes a
  *sensitivity* setting (High / Medium / Low) to move along this trade-off.
- **Latency:** 26.9 ms per frame (p95 30.6 ms) ≈ **37 FPS** on an RTX 3060.

<img src="results/figures/12_test_timeline_laporan.png" alt="Real-time timeline on test videos" width="100%">

## 6. Key Findings & Limitations

What I learned — reported honestly, including results that did not favour my initial hypothesis:

1. **Fuzzy logic is a cheap, explainable way to cut false alarms.** Combining a learned probability with a
   simple geometric signal (EAR) helped all four backbones.
2. **The best image classifier is not automatically the best temporal feature extractor.** Swin-T won on
   MRL, but VGG19 features gave the best LSTM on the test set. Swin-T was consistently in the top 2 and was
   the most stable across seeds, but weaker on infrared videos of people wearing glasses (lens reflections).
3. **Validation with one person per source is unstable.** The model ranking changed between validation and
   test; more subjects and subject-wise cross-validation are the next step.
4. **Train/serve consistency matters.** Auditing the original prototype revealed different eye crops,
   colour vs. grayscale input, and a model-loading bug between training and the app. Moving all shared code
   into `src/drowsiness/` and verifying the app against the notebooks (probability difference ≤ 4e-6)
   fixed this.

**Limitations:** drowsiness in both datasets is *acted*; the model only sees the eyes (yawning with open eyes
and head nodding are hard); 10 subjects in total; tested on a desktop GPU, not an in-car embedded device.

## 7. The Application

A Streamlit web app (UI in Indonesian) with:

- **Live demo** — webcam via WebRTC, camera picker, mirror / face-mesh overlay, 3-second EAR calibration,
  live alertness score, EAR and P(drowsy) panels, audible alarm, adjustable alarm sensitivity, FPS monitor
  and optional CSV logging.
- **Training page** — upload a dataset ZIP and train a custom LSTM with the same pipeline, then use it in
  the demo.
- **Robustness** — keeps the last level when the face is briefly lost, warns when the face is too close,
  frees GPU memory when stopped.
- **Cross-platform** — NVIDIA CUDA, Apple Silicon GPU (MPS) via [`streamlit_app/macbook/`](streamlit_app/macbook/), or CPU.

## 8. Project Structure

```
├── src/drowsiness/          Shared package used by the notebooks AND the app
│   ├── config.py            All paths and settings
│   ├── preprocessing.py     Eye crop, EAR, normalisation (identical in training and app)
│   ├── models.py            CNN / MobileNet / VGG19 / Swin backbones, LSTM + attention
│   └── fuzzy.py             Mamdani fuzzy inference system, EAR baseline
├── notebooks/               01–12: data analysis → training → evaluation (see notebooks/README.md)
├── streamlit_app/           Real-time web application
│   ├── app.py               UI (Streamlit + WebRTC)
│   ├── inference.py         Real-time pipeline: MediaPipe → Swin → LSTM → Fuzzy
│   ├── training_pipeline.py Custom LSTM training from the app
│   └── macbook/             Launcher for Apple Silicon (MPS)
├── tools/perekam/           Data recording tool (NTHU-DDD format, automatic QC)
├── tests/                   pytest: fuzzy rules, preprocessing, models, inference
├── results/
│   ├── figures/             All plots produced by the notebooks
│   └── tables/              All metrics as CSV (per seed, per video, per activity)
├── assets/                  README images and demo
├── docs/                    Data recording protocol
├── environment.yml          Conda environment (pinned)
├── requirements.txt         pip equivalent
└── pyproject.toml           Makes `drowsiness` importable (pip install -e .)
```

## 9. How to Run

**1. Environment** (Python 3.10, NVIDIA GPU recommended)

```bash
git clone https://github.com/ddapppa/Sistem_Keamanan_Pada_Mobil.git
cd Sistem_Keamanan_Pada_Mobil
conda env create -f environment.yml
conda activate skripsi_env
python -m drowsiness.config     # checks all paths
```

**2. Model weights** — the trained weights are **not distributed** with this repository. To run the app,
train the models with the notebooks (see *Reproducing the training* below) so that these files exist:

```
models/mrl/SWIN/seed_0/SWIN_BEST.pth        # notebook 03
models/lstm/B/SWIN/seed_42/SWIN_LSTM.pth    # notebook 09_B
models/fuzzy/fuzzy_params.json              # notebook 11
models/fuzzy/fuzzy_params_app.json          # notebook 12
```

Paths can also be overridden with the environment variables `LSTM_MODEL_PATH`, `FUZZY_PARAMS_PATH` and
`FUZZY_APP_PARAMS_PATH`. For a live demo, feel free to [contact me](#11-author).

**3. Run the app**

```bash
cd streamlit_app
streamlit run app.py                 # Windows / Linux (CUDA or CPU)
streamlit run macbook/app_mac.py     # macOS Apple Silicon (uses MPS)
```

Open the **Demo** page, press **START**, and look at the camera normally for 3 seconds to calibrate.
Good, even lighting and a camera slightly below eye level (like an in-car DMS camera) work best.

**4. Tests**

```bash
pytest
```

75 tests pass with the trained models and data present; without them, the tests that need model weights or
dataset files are skipped automatically (58 pass, 17 skipped).

**Reproducing the training:** download MRL Eye and NTHU-DDD into `data/raw/` (paths in
`src/drowsiness/config.py`) and run the notebooks in order. Results are deterministic on the same hardware
and library versions.

## 10. Tech Stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch, timm (Swin-T), torchvision (MobileNetV3, VGG19-BN) |
| Computer vision | MediaPipe FaceMesh, OpenCV, Albumentations |
| Temporal model & tuning | LSTM + additive attention, Optuna, LR range test, OneCycle |
| Expert system | scikit-fuzzy (Mamdani, custom min–max / centroid implementation) |
| Evaluation | scikit-learn, McNemar test, per-video and per-activity analysis |
| Application | Streamlit, streamlit-webrtc |
| Engineering | pytest, conda / pip pinned environments, CUDA / Apple MPS / CPU support |

## 11. Author

**Daffa Nayottama**
Undergraduate thesis project, 2026.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/daffanayottama/)
[![Email](https://img.shields.io/badge/Email-daffanayotama17%40gmail.com-D14836?logo=gmail&logoColor=white)](mailto:daffanayotama17@gmail.com)

If you have questions about the project or opportunities to discuss, feel free to reach out.
