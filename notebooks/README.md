# Notebooks

Run them in order. Each notebook saves its figures to `results/figures/` and its metrics to
`results/tables/`, so the results can be inspected without re-running anything.
Notebook text and comments are written in **Indonesian**; code identifiers are in English.

> Images that showed faces or eyes of dataset subjects were removed from the saved outputs for privacy
> (a short note marks each spot). The code is unchanged.

| # | Notebook | What it does |
|---|---|---|
| 01 | [`01_Analisis_Data_MRL`](01_Analisis_Data_MRL.ipynb) | EDA of the MRL Eye dataset: subjects, class balance, pixel intensity; subject-wise rebalanced split |
| 02 | [`02_A_Preprocessing_Dataset_MRL`](02_A_Preprocessing_Dataset_MRL.ipynb) | Train / val / test split of MRL images, corrupt-file and duplicate checks, dataset mean / std for normalisation |
| 02 | [`02_B_Preprocessing_Pipeline_Check__Dataset_MRL`](02_B_Preprocessing_Pipeline_Check__Dataset_MRL.ipynb) | Visual check of resize, CLAHE and augmentation |
| 03 | [`03_Model_MRL_V2`](03_Model_MRL_V2.ipynb) | Trains 4 eye-state backbones (CNN, MobileNetV3, VGG19-BN, Swin-T) × 3 seeds, deterministic; accuracy, F1, McNemar, latency |
| 04 | [`04_Analisis_Data_NTHUD`](04_Analisis_Data_NTHUD.ipynb) | EDA of NTHU-DDD and the self-recorded data: frames per subject, EAR per subject, brightness, segment lengths |
| 05 | [`05_Preprocessing_Dataset_NTHUD`](05_Preprocessing_Dataset_NTHUD.ipynb) | Merges both sources, applies the exclusion rule, subject-wise split, leakage / duplicate checks |
| 06 | [`06_Mediapipeline_Dataset_NTHUD`](06_Mediapipeline_Dataset_NTHUD.ipynb) | MediaPipe FaceMesh eye crops (254k crops) and EAR per frame; face-detection failure analysis |
| 07 | [`07_A_ Prepare_Feature_Extractors_NTHU`](07_A_%20Prepare_Feature_Extractors_NTHU.ipynb) | Loads the selected backbones and checks domain gap (MRL → NTHU / webcam) |
| 07 | [`07_B_Extract_Frame_Features_NTHU`](07_B_Extract_Frame_Features_NTHU.ipynb) | 512-d features per frame for all 4 backbones (TF32 disabled for batch-size-independent features) |
| 08 | [`08_Build_Sequences_30Frames_NTHU`](08_Build_Sequences_30Frames_NTHU.ipynb) | 30-frame sliding-window sequences, split at face-loss gaps |
| 09 | [`09_A_Tuning_LSTM_Optuna`](09_A_Tuning_LSTM_Optuna.ipynb) | LR range test + Optuna (8 studies × 30 trials), validation data only |
| 09 | [`09_B_Train_LSTM_Final`](09_B_Train_LSTM_Final.ipynb) | Trains the best configurations × 3 seeds (24 models), model selection on validation |
| 10 | [`10_Evaluasi_performa_model_pake`](10_Evaluasi_performa_model_pake.ipynb) | One-time test evaluation (SHA-256 locked), baseline, ROC, confusion matrices, McNemar, per-video heatmap |
| 11 | [`11_Fuzzy_Mamdani`](11_Fuzzy_Mamdani.ipynb) | Calibrates the Mamdani FIS on validation (840-combination grid) and evaluates it on test |
| 11 | [`11_Fuzzy_Mamdani_Ujimodel`](11_Fuzzy_Mamdani_Ujimodel.ipynb) | Same fuzzy evaluation for all 4 backbones × 3 seeds |
| 12 | [`12_Evaluasi_Realtime`](12_Evaluasi_Realtime.ipynb) | Replays raw test videos through the app pipeline: events detected, time-to-alarm, false alarms per minute per activity, latency |
| – | [`Gambar_Arsitektur_Model`](Gambar_Arsitektur_Model.ipynb) | Draws the backbone architecture diagrams |
