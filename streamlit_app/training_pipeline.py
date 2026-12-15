# ============================================================
# training_pipeline.py — Backend Pelatihan Manual (v2, 9 Okt 2026)
# Drowsiness Detection System (Swin Transformer + LSTM)
# ============================================================
# Fitur halaman "Pelatihan" TIDAK berubah (7 langkah: upload ZIP → statistik → preprocessing
# + preview crop → ekstraksi fitur Swin → training LSTM → evaluasi → ekspor + "Gunakan di Demo").
# Yang berubah adalah ISI-nya, agar sama dengan pipeline skripsi (notebook 05–09, src/drowsiness/):
#   - Frame diubah ke grayscale, crop mata PERSEGI (margin default 12%), resize 224 LANCZOS,
#     JPEG kualitas 95 seperti crop training (preprocessing.py, notebook 06)       [temuan 6, 7]
#   - Swin dimuat dengan load_backbone (bobot MRL, strict=True) + extract_features   [temuan 26]
#   - Fitur frame = rata-rata mata yang tersedia; sekuens hanya di dalam segmen frame berurutan
#   - Data dibagi per SUBJEK jika nama file memuat kode subjek (mis. 101_...), selain itu per klip
#   - DrowsinessLSTM dari models.py (normalisasi z-score di dalam model), seed tetap, TF32 mati
#   - Epoch terbaik dipilih dengan aturan skripsi: F1 macro − max(0; 0,70 − recall kantuk) (val)
#   - Model disimpan dengan save_lstm → bisa dimuat aplikasi (load_lstm) di halaman Demo
# Versi lama ada di riwayat Git (commit 0f365ed).
# ============================================================
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset as TorchDataset

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _PLT_AVAILABLE = True
except ImportError:
    _PLT_AVAILABLE = False

try:
    import drowsiness  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drowsiness.models import (DROWSY_INDEX, FEATURE_DIM, DrowsinessLSTM, checkpoint_path,
                               extract_features, load_backbone, save_lstm)
from drowsiness.preprocessing import (LEFT_EYE_IDX, RIGHT_EYE_IDX, CROP_MARGIN, create_face_mesh,
                                      eye_bbox, normalize_eye, to_gray_3ch)
from inference import DEVICE, USE_CUDA, _jpeg_roundtrip   # presisi fp32 & TF32 mati diatur di inference.py

USE_AMP = False                                   # fp32 seperti notebook (dipertahankan untuk kompatibilitas)
SWIN_MODEL_PATH = str(checkpoint_path("swin"))    # bobot MRL seed terpilih (models/mrl/SWIN/seed_0)
SWIN_INPUT_SIZE = 224                             # swin_tiny_patch4_window7_224 hanya menerima 224×224

# ============================================================
# KONSTANTA
# ============================================================
SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm"}
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
_INTERP = {"LANCZOS": Image.Resampling.LANCZOS, "BILINEAR": Image.Resampling.BILINEAR,
           "BICUBIC": Image.Resampling.BICUBIC}

# KONVENSI: drowsy=0 (kelas positif), notdrowsy=1 (sama dengan notebook 07_B/08 dan inference.py)
_LABEL_MAP = {
    "drowsy": 0, "mengantuk": 0, "closed": 0,
    "notdrowsy": 1, "not_drowsy": 1, "not drowsy": 1, "normal": 1, "open": 1,
    "tidakmengantuk": 1, "tidak_mengantuk": 1,
}

# Augmentasi sekuens + aturan pemilihan (notebook 09_A; probabilitas = konfigurasi Optuna terbaik Swin B)
SEQ_AUG = dict(p_speed=0.45, p_drop=0.10, p_noise=0.45, noise_std=0.047)
RECALL_MIN = 0.70
SEED = 42

# Nama frame hasil ekstraksi: "<video>_<nomor frame>[_<label>].jpg" (contoh: 104_glasses_yawning_120_drowsy.jpg)
_FRAME_NAME = re.compile(r"^(?P<video>.+?)_(?P<frame>\d+)(?:_(?:drowsy|notdrowsy|not_drowsy|normal))?$", re.IGNORECASE)
_SUBJECT = re.compile(r"^(\d{3})_")

LAST_SPLIT_INFO: Dict[str, Any] = {}              # ringkasan pembagian data terakhir (ditampilkan/dicatat)


# ============================================================
# DATACLASSES — Konfigurasi & Hasil
# ============================================================
@dataclass
class DatasetInfo:
    """Informasi dataset setelah validasi."""
    path: str = ""
    mode: str = "video"  # "video" / "frame" / "frame_flat"
    class_folders: Dict[str, int] = field(default_factory=dict)
    clips_per_class: Dict[int, int] = field(default_factory=dict)
    total_clips: int = 0
    sample_paths: Dict[int, List[str]] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    is_valid: bool = False


@dataclass
class PreprocessConfig:
    """Konfigurasi preprocessing (default = pipeline skripsi)."""
    resize: int = SWIN_INPUT_SIZE
    interpolation: str = "LANCZOS"     # LANCZOS (= training) / BILINEAR / BICUBIC
    eye_crop_margin: float = CROP_MARGIN   # 0,12 = training (notebook 06)
    norm_mode: str = "mrl"             # mean/std MRL (satu-satunya yang sesuai bobot backbone)
    is_pre_cropped: bool = False
    # Augmentasi crop mata (fitur tambahan khusus data TRAIN)
    aug_hflip: bool = True
    aug_rotation: bool = False
    aug_rotation_deg: int = 15
    aug_brightness: bool = False
    aug_brightness_val: float = 0.2
    aug_blur: bool = False
    # Ekstraksi video
    extract_fps: int = 30


@dataclass
class TrainingConfig:
    """Konfigurasi hyperparameter LSTM (default = konfigurasi Optuna terbaik Swin Eksperimen B, notebook 09_A)."""
    hidden_dim: int = 512
    num_layers: int = 2
    bidirectional: bool = False
    use_attention: bool = True
    fc_activation: str = "relu"
    lstm_dropout: float = 0.3
    fc_dropout: float = 0.1
    learning_rate: float = 5e-4
    batch_size: int = 128
    epochs: int = 40
    optimizer: str = "AdamW"          # Adam / AdamW / SGD
    scheduler: str = "OneCycleLR"     # OneCycleLR / StepLR / CosineAnnealing / None
    seq_len: int = 30
    stride: int = 15                  # jarak geser sliding window; overlap = seq_len - stride
    split_train: float = 0.70
    split_val: float = 0.10
    split_test: float = 0.20
    early_stop_patience: int = 8
    weight_decay: float = 3e-6
    label_smoothing: float = 0.02
    use_seq_aug: bool = True          # augmentasi sekuens (ubah kecepatan, drop frame, noise) — notebook 09
    seed: int = SEED


@dataclass
class HPValidationMsg:
    level: str = "tip"  # "error" / "warning" / "tip"
    message: str = ""


@dataclass
class TrainingHistory:
    """Riwayat per-epoch selama training."""
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    val_f2: List[float] = field(default_factory=list)
    val_f1: List[float] = field(default_factory=list)       # F1 macro
    val_recall: List[float] = field(default_factory=list)   # recall kantuk
    val_score: List[float] = field(default_factory=list)    # skor pemilihan (aturan skripsi)
    best_epoch: int = 0
    best_val_f2: float = 0.0
    best_val_score: float = 0.0


@dataclass
class EvalMetrics:
    """Hasil evaluasi model (kelas positif = kantuk)."""
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    f2: float = 0.0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    confusion_matrix: List[List[int]] = field(default_factory=lambda: [[0, 0], [0, 0]])
    f1_macro: float = 0.0
    n_sequences: int = 0


class FeatureList(list):
    """Daftar fitur per frame satu klip (None = frame tanpa crop mata → memutus segmen).
    frame_ids: nomor frame (untuk mendeteksi loncatan), aug: fitur versi augmentasi (khusus train)."""
    def __init__(self, items=(), frame_ids=None, aug=None, subject=None):
        super().__init__(items)
        self.frame_ids = list(frame_ids) if frame_ids is not None else list(range(len(self)))
        self.aug = aug
        self.subject = subject


# ============================================================
# SECTION 0: PREPROCESSING DATASET OTOMATIS
# ============================================================
def preprocess_dataset_zip(
    zip_bytes: bytes,
    output_dir: str,
    target_size: int = SWIN_INPUT_SIZE,
    target_quality: int = 95,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
) -> Dict[str, Any]:
    """
    Preprocessing dataset ZIP (Drowsy/ & NotDrowsy/ berisi gambar frame):
      1. Ekstrak ZIP; 2. validasi struktur folder;
      3. per gambar: cek corrupt (dibuang), cek duplikat PERSIS (MD5 isi file, seperti notebook 05) dibuang,
         simpan sebagai JPG.
    Frame TIDAK diperkecil ke 224: MediaPipe butuh resolusi asli wajah (training memakai 640×480);
    resize 224 dilakukan pada crop mata (langkah 3). `target_size` dipertahankan untuk kompatibilitas.
    """
    import tempfile

    errors: List[str] = []
    stats = {"output_dir": output_dir, "total_input": 0, "total_output": 0, "removed_corrupt": 0,
             "removed_duplicate": 0, "class_counts": {}, "errors": errors}

    tmp_extract = tempfile.mkdtemp(prefix="ds_raw_")
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            zf.extractall(tmp_extract)
    except Exception as e:
        errors.append(f"Gagal ekstrak ZIP: {e}")
        shutil.rmtree(tmp_extract, ignore_errors=True)
        return stats

    root = tmp_extract
    sub_items = [d for d in os.listdir(root) if not d.startswith(".") and d != "__MACOSX"]
    if len(sub_items) == 1 and os.path.isdir(os.path.join(root, sub_items[0])):
        root = os.path.join(root, sub_items[0])
    class_dirs = [d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d)) and not d.startswith(".") and d != "__MACOSX"]
    if len(class_dirs) < 2:
        errors.append("ZIP harus berisi minimal 2 folder kelas (Drowsy/ dan NotDrowsy/).")
        shutil.rmtree(tmp_extract, ignore_errors=True)
        return stats

    os.makedirs(output_dir, exist_ok=True)
    all_files = []
    for cls_dir in class_dirs:
        cls_path = os.path.join(root, cls_dir)
        for f in sorted(os.listdir(cls_path)):
            if os.path.isfile(os.path.join(cls_path, f)) and os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTS:
                all_files.append((cls_dir, os.path.join(cls_path, f)))
    stats["total_input"] = len(all_files)

    seen = set()
    for idx, (cls_dir, src_path) in enumerate(all_files):
        if progress_cb and idx % 20 == 0:
            progress_cb(f"Preprocessing: {cls_dir}/{os.path.basename(src_path)}", idx, len(all_files))
        with open(src_path, "rb") as fh:
            raw = fh.read()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            stats["removed_corrupt"] += 1
            continue
        # Frame identik di dalam satu video wajar (kamera diam) dan DIPERTAHANKAN agar urutan tidak berlubang
        # (notebook 05 hanya membuang duplikat antar-split dan file "- Copy"). Yang dibuang: file dengan isi
        # sama persis yang namanya bukan frame berurutan (contoh "xxx - Copy.jpg").
        digest = hashlib.md5(raw).hexdigest()
        is_seq_frame = _FRAME_NAME.match(os.path.splitext(os.path.basename(src_path))[0]) is not None
        if digest in seen and not is_seq_frame:
            stats["removed_duplicate"] += 1
            continue
        seen.add(digest)

        out_cls = os.path.join(output_dir, cls_dir)
        os.makedirs(out_cls, exist_ok=True)
        base, ext = os.path.splitext(os.path.basename(src_path))
        out_path = os.path.join(out_cls, f"{base}.jpg")
        if ext.lower() in (".jpg", ".jpeg"):
            with open(out_path, "wb") as fh:          # JPG disalin apa adanya (tanpa kompresi ulang)
                fh.write(raw)
        else:
            cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, target_quality])
        stats["total_output"] += 1
        stats["class_counts"][cls_dir] = stats["class_counts"].get(cls_dir, 0) + 1

    shutil.rmtree(tmp_extract, ignore_errors=True)
    if progress_cb:
        progress_cb("Preprocessing selesai", len(all_files), max(len(all_files), 1))
    return stats


# ============================================================
# SECTION 1: DATASET LOADING & VALIDASI
# ============================================================
def validate_dataset_folder(path: str) -> DatasetInfo:
    """
    Struktur yang diterima:  path/Drowsy/ dan path/NotDrowsy/ berisi video, sub-folder frame, atau gambar frame.
    """
    info = DatasetInfo(path=path)
    if not path or not os.path.isdir(path):
        info.errors.append(f"Folder tidak ditemukan: {path}")
        return info

    sub_dirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)) and not d.startswith(".")]
    if len(sub_dirs) < 2:
        info.errors.append("Dataset harus memiliki minimal 2 sub-folder kelas (contoh: Drowsy/ dan NotDrowsy/)")
        return info

    for folder_name in sub_dirs:
        key = folder_name.lower().replace(" ", "").replace("-", "").replace("_", "")
        label = _LABEL_MAP.get(key)
        if label is None:
            for known, lbl in sorted(_LABEL_MAP.items(), key=lambda kv: -len(kv[0])):
                if known in key or key in known:
                    label = lbl
                    break
        if label is None:
            info.errors.append(f"Folder '{folder_name}' tidak dikenali. Gunakan nama: Drowsy, NotDrowsy, Open, Closed, dst.")
            continue
        info.class_folders[folder_name] = label

    if len(set(info.class_folders.values())) < 2:
        info.errors.append("Minimal 2 kelas (kantuk dan tidak kantuk) harus terdeteksi.")
        return info

    for folder_name, label in info.class_folders.items():
        folder_path = os.path.join(path, folder_name)
        contents = sorted(os.listdir(folder_path))
        videos = [f for f in contents if os.path.isfile(os.path.join(folder_path, f))
                  and os.path.splitext(f)[1].lower() in SUPPORTED_VIDEO_EXTS]
        clip_dirs = [d for d in contents if os.path.isdir(os.path.join(folder_path, d))]
        if videos:
            info.mode, clip_count = "video", len(videos)
            samples = [os.path.join(folder_path, v) for v in videos[:5]]
        elif clip_dirs:
            info.mode, clip_count, samples = "frame", len(clip_dirs), []
            for cd in clip_dirs[:5]:
                frames = sorted(f for f in os.listdir(os.path.join(folder_path, cd))
                                if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTS)
                if frames:
                    samples.append(os.path.join(folder_path, cd, frames[0]))
        else:
            images = [f for f in contents if os.path.isfile(os.path.join(folder_path, f))
                      and os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTS]
            if not images:
                info.errors.append(f"Folder '{folder_name}' kosong — tidak ada video atau gambar.")
                continue
            info.mode, clip_count = "frame_flat", len(images)
            samples = [os.path.join(folder_path, img) for img in images[:5]]

        info.clips_per_class[label] = info.clips_per_class.get(label, 0) + clip_count
        info.total_clips += clip_count
        info.sample_paths[label] = info.sample_paths.get(label, []) + samples

    if info.mode == "frame_flat":
        for label, count in info.clips_per_class.items():
            if count < 30:
                info.errors.append(f"Folder {'Drowsy' if label == 0 else 'NotDrowsy'} hanya memiliki {count} gambar. "
                                   "Minimal 30 gambar per kelas diperlukan untuk membangun 1 sequence.")
    elif info.total_clips < 4:
        info.errors.append(f"Dataset terlalu kecil ({info.total_clips} clips terdeteksi). Minimal 4 clips "
                           "(2 per kelas): setiap subfolder kelas berisi minimal 2 video atau 2 subfolder frame.")

    info.is_valid = not info.errors
    return info


# ============================================================
# SECTION 2: FRAME EXTRACTION DARI VIDEO
# ============================================================
def extract_video_frames(video_path: str, target_fps: int = 30, max_frames: int = 0) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / target_fps))
    frames, idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            frames.append(frame)
            if 0 < max_frames <= len(frames):
                break
        idx += 1
    cap.release()
    return frames


def load_clip_frames(clip_path: str, mode: str, target_fps: int = 30) -> List[np.ndarray]:
    if mode == "video":
        return extract_video_frames(clip_path, target_fps)
    if os.path.isdir(clip_path):
        files = sorted(f for f in os.listdir(clip_path) if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTS)
        return [img for img in (cv2.imread(os.path.join(clip_path, f)) for f in files) if img is not None]
    if os.path.isfile(clip_path):
        img = cv2.imread(clip_path)
        return [img] if img is not None else []
    return []


# ============================================================
# SECTION 3: MEDIAPIPE EYE CROPPING (sama dengan notebook 06 / aplikasi)
# ============================================================
def _crop_one(gray_bgr: np.ndarray, points: np.ndarray, eye_idx, margin: float, interp: str) -> Optional[np.ndarray]:
    """Crop persegi satu mata → RGB uint8 224×224 (JPEG q95 seperti crop training)."""
    h, w = gray_bgr.shape[:2]
    bbox = eye_bbox(points, eye_idx, w, h, margin)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    crop = cv2.cvtColor(gray_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    if crop.size == 0:
        return None
    pil = Image.fromarray(crop).resize((SWIN_INPUT_SIZE, SWIN_INPUT_SIZE), _INTERP.get(interp, Image.Resampling.LANCZOS))
    return _jpeg_roundtrip(np.asarray(pil))


def process_frames_to_eye_crops(
    frames: List[np.ndarray],
    margin: float = CROP_MARGIN,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    interpolation: str = "LANCZOS",
    face_mesh=None,
) -> List[Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]]]:
    """
    Frame → grayscale → MediaPipe FaceMesh (refine_landmarks=True) → crop mata kiri & kanan (RGB 224×224).
    Return per frame: (kiri, kanan) — salah satu boleh None — atau None jika wajah/crop tidak ada.
    """
    own = face_mesh is None
    if own:
        face_mesh = create_face_mesh(static_image_mode=True)      # sama dengan notebook 06
    results = []
    for i, frame in enumerate(frames):
        if progress_cb and i % 10 == 0:
            progress_cb(i, len(frames))
        gray = to_gray_3ch(frame)
        h, w = gray.shape[:2]
        res = face_mesh.process(cv2.cvtColor(gray, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            results.append(None)
            continue
        pts = np.array([[p.x * w, p.y * h] for p in res.multi_face_landmarks[0].landmark], dtype=np.float32)
        left = _crop_one(gray, pts, LEFT_EYE_IDX, margin, interpolation)
        right = _crop_one(gray, pts, RIGHT_EYE_IDX, margin, interpolation)
        results.append(None if left is None and right is None else (left, right))
    if own:
        face_mesh.close()
    return results


def preview_eye_crops(dataset_info: DatasetInfo, margin: float = CROP_MARGIN, max_previews: int = 5) -> List[Dict[str, Any]]:
    """Beberapa contoh crop mata per kelas untuk preview di UI (BGR, grayscale seperti training)."""
    results = []
    face_mesh = create_face_mesh(static_image_mode=True)
    for folder_name, label in dataset_info.class_folders.items():
        folder_path = os.path.join(dataset_info.path, folder_name)
        candidates = []
        if dataset_info.mode == "video":
            for clip in sorted(f for f in os.listdir(folder_path) if os.path.splitext(f)[1].lower() in SUPPORTED_VIDEO_EXTS)[:3]:
                candidates += [(fr, clip) for fr in extract_video_frames(os.path.join(folder_path, clip), 5, 10)]
        elif dataset_info.mode == "frame":
            for cd in sorted(d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d)))[:3]:
                for f in sorted(os.listdir(os.path.join(folder_path, cd)))[:5]:
                    img = cv2.imread(os.path.join(folder_path, cd, f))
                    if img is not None:
                        candidates.append((img, f"{cd}/{f}"))
        else:
            files = sorted(f for f in os.listdir(folder_path) if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTS)
            step = max(1, len(files) // (max_previews * 3))
            for f in files[::step][:max_previews * 3]:
                img = cv2.imread(os.path.join(folder_path, f))
                if img is not None:
                    candidates.append((img, f))
        found = 0
        for frame, source in candidates:
            if found >= max_previews:
                break
            crops = process_frames_to_eye_crops([frame], margin=margin, face_mesh=face_mesh)[0]
            if crops is None or crops[0] is None or crops[1] is None:
                continue
            results.append({"label": folder_name, "label_int": label,
                            "left_bgr": cv2.cvtColor(crops[0], cv2.COLOR_RGB2BGR),
                            "right_bgr": cv2.cvtColor(crops[1], cv2.COLOR_RGB2BGR), "source": source})
            found += 1
    face_mesh.close()
    return results


# ============================================================
# SECTION 4: SWIN FEATURE EXTRACTION (models.py: load_backbone + extract_features)
# ============================================================
def load_swin_model(model_path: str = None) -> nn.Module:
    """Swin dengan bobot MRL (strict=True), mode eval, dibekukan — sama dengan notebook 07_B dan aplikasi."""
    return load_backbone("swin", checkpoint=model_path, device=DEVICE)


def _augment_crop(rgb: np.ndarray, cfg: PreprocessConfig, rng: random.Random) -> np.ndarray:
    """Augmentasi crop mata (hanya untuk fitur versi augmentasi data train)."""
    img = rgb
    if cfg.aug_hflip:
        img = img[:, ::-1]
    if cfg.aug_rotation:
        ang = rng.uniform(-cfg.aug_rotation_deg, cfg.aug_rotation_deg)
        m = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), ang, 1.0)
        img = cv2.warpAffine(np.ascontiguousarray(img), m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
    if cfg.aug_brightness:
        img = np.clip(img.astype(np.float32) * (1 + rng.uniform(-cfg.aug_brightness_val, cfg.aug_brightness_val)), 0, 255).astype(np.uint8)
    if cfg.aug_blur:
        img = cv2.GaussianBlur(np.ascontiguousarray(img), (3, 3), 0)
    return np.ascontiguousarray(img)


def _has_aug(cfg: PreprocessConfig) -> bool:
    return any([cfg.aug_hflip, cfg.aug_rotation, cfg.aug_brightness, cfg.aug_blur])


@torch.no_grad()
def _features_of_crop_pairs(swin_model, pairs, batch: int = 64) -> List[Optional[torch.Tensor]]:
    """pairs: list (kiri, kanan) atau None → fitur 512 per frame (rata-rata mata tersedia, seperti notebook 08)."""
    flat, owner = [], []
    for i, p in enumerate(pairs):
        if p is None:
            continue
        for c in p:
            if c is not None:
                flat.append(normalize_eye(c)); owner.append(i)
    feats = []
    for k in range(0, len(flat), batch):
        x = torch.from_numpy(np.stack(flat[k:k + batch])).to(DEVICE)
        feats.append(extract_features(swin_model, x).float().cpu())
    feats = torch.cat(feats) if feats else torch.empty(0, FEATURE_DIM)
    out: List[Optional[torch.Tensor]] = [None] * len(pairs)
    owner = np.array(owner)
    for i in np.unique(owner):
        out[i] = feats[owner == i].mean(dim=0)
    return out


def extract_features_from_crops(
    swin_model: nn.Module,
    eye_crops: List[Optional[Tuple[np.ndarray, np.ndarray]]],
    preproc_cfg: PreprocessConfig,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[Optional[torch.Tensor]]:
    """Fitur Swin per frame dari crop mata (rata-rata mata kiri + kanan yang tersedia)."""
    if progress_cb:
        progress_cb(0, len(eye_crops))
    return _features_of_crop_pairs(swin_model, eye_crops)


def extract_features_direct(
    swin_model: nn.Module,
    frames: List[np.ndarray],
    preproc_cfg: PreprocessConfig,
    progress_cb=None,
) -> List[Optional[torch.Tensor]]:
    """Bypass MediaPipe: gambar sudah berupa crop SATU mata (mis. MRL) → grayscale → 224 → fitur."""
    crops = []
    for frame in frames:
        rgb = cv2.cvtColor(to_gray_3ch(frame), cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((SWIN_INPUT_SIZE, SWIN_INPUT_SIZE), _INTERP.get(preproc_cfg.interpolation))
        crops.append((np.asarray(pil), None))
    return _features_of_crop_pairs(swin_model, crops)


# ============================================================
# SECTION 5: FULL PIPELINE — Dataset → Features (per klip / per video)
# ============================================================
def _group_flat_images(files: List[str]):
    """Kelompokkan gambar frame per video: nama '<video>_<nomor>[_label]' → urut nomor frame.
    Jika nama tidak bisa dibaca, semua gambar dianggap satu urutan (urut nama file)."""
    groups: Dict[str, List[Tuple[int, str]]] = OrderedDict()
    parsed = [(_FRAME_NAME.match(os.path.splitext(f)[0]), f) for f in files]
    if parsed and all(m is not None for m, _ in parsed):
        for m, f in parsed:
            groups.setdefault(m.group("video"), []).append((int(m.group("frame")), f))
        for k in groups:
            groups[k].sort()
        return groups, True
    return OrderedDict({"all": [(i, f) for i, f in enumerate(sorted(files))]}), False


def process_full_dataset(
    dataset_info: DatasetInfo,
    preproc_cfg: PreprocessConfig,
    swin_model: nn.Module,
    progress_cb=None,
    seq_len: int = 30,
) -> Dict[str, Any]:
    """
    Dataset folder → fitur per frame per klip.
    Mode frame_flat: gambar dikelompokkan per video berdasarkan nama file (contoh '104_glasses_yawning_120_drowsy.jpg');
    frame tanpa wajah/crop disimpan sebagai None agar sekuens tidak melompati celah (notebook 08).
    Returns: {"clip_features", "clip_labels", "total_frames", "valid_frames", "skipped_frames"}
    """
    clip_features: Dict[str, FeatureList] = OrderedDict()
    clip_labels: Dict[str, int] = {}
    total_frames = valid_frames = 0
    rng = random.Random(SEED)
    use_aug = _has_aug(preproc_cfg) and not preproc_cfg.is_pre_cropped
    face_mesh = create_face_mesh(static_image_mode=True) if not preproc_cfg.is_pre_cropped else None

    jobs = []   # (nama klip, label, sumber, frame_ids)
    for folder_name, label in dataset_info.class_folders.items():
        folder_path = os.path.join(dataset_info.path, folder_name)
        if dataset_info.mode == "video":
            for c in sorted(f for f in os.listdir(folder_path) if os.path.splitext(f)[1].lower() in SUPPORTED_VIDEO_EXTS):
                jobs.append((f"{folder_name}/{os.path.splitext(c)[0]}", label, ("video", os.path.join(folder_path, c)), None))
        elif dataset_info.mode == "frame":
            for c in sorted(d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))):
                jobs.append((f"{folder_name}/{c}", label, ("frame", os.path.join(folder_path, c)), None))
        else:
            files = [f for f in os.listdir(folder_path) if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTS]
            groups, _ = _group_flat_images(files)
            for video, items in groups.items():
                jobs.append((f"{folder_name}/{video}", label,
                             ("files", [os.path.join(folder_path, f) for _, f in items]), [n for n, _ in items]))

    for j, (clip_name, label, (kind, src), frame_ids) in enumerate(jobs, 1):
        if progress_cb:
            progress_cb(f"Memproses clip {j}/{len(jobs)}: {clip_name}", j, len(jobs))
        if kind == "video":
            frames = extract_video_frames(src, target_fps=preproc_cfg.extract_fps)
        elif kind == "frame":
            frames = load_clip_frames(src, "frame")
        else:
            frames = [cv2.imread(p) for p in src]
            keep = [i for i, fr in enumerate(frames) if fr is not None]
            frames, frame_ids = [frames[i] for i in keep], [frame_ids[i] for i in keep]
        if not frames:
            continue
        if frame_ids is None:
            frame_ids = list(range(len(frames)))
        total_frames += len(frames)

        if preproc_cfg.is_pre_cropped:
            feats, aug_feats = extract_features_direct(swin_model, frames, preproc_cfg), None
        else:
            crops = process_frames_to_eye_crops(frames, margin=preproc_cfg.eye_crop_margin,
                                                interpolation=preproc_cfg.interpolation, face_mesh=face_mesh)
            feats = extract_features_from_crops(swin_model, crops, preproc_cfg)
            aug_feats = None
            if use_aug:
                aug_pairs = [None if p is None else tuple(None if c is None else _augment_crop(c, preproc_cfg, rng) for c in p)
                             for p in crops]
                aug_feats = _features_of_crop_pairs(swin_model, aug_pairs)

        valid = sum(f is not None for f in feats)
        valid_frames += valid
        if valid:
            subj = _SUBJECT.match(clip_name.split("/", 1)[1])
            clip_features[clip_name] = FeatureList(feats, frame_ids=frame_ids, aug=aug_feats,
                                                   subject=subj.group(1) if subj else None)
            clip_labels[clip_name] = label

    if face_mesh is not None:
        face_mesh.close()
    return {"clip_features": clip_features, "clip_labels": clip_labels, "total_frames": total_frames,
            "valid_frames": valid_frames, "skipped_frames": total_frames - valid_frames}


# ============================================================
# SECTION 6: SPLIT (PER SUBJEK / PER KLIP) → SEQUENCE BUILDING
# ============================================================
def split_clips(
    clip_features: Dict[str, List[torch.Tensor]],
    clip_labels: Dict[str, int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    seed: int = SEED,
) -> Dict[str, Dict[str, Any]]:
    """
    Split di level SUBJEK jika semua klip punya kode subjek dan jumlah subjek ≥ 3 (seperti skripsi:
    satu orang hanya di satu kelompok); selain itu di level klip, berstrata label. Sequence dibangun
    SETELAH split, sehingga tidak ada kebocoran frame antar kelompok.
    """
    rnd = random.Random(seed)
    subjects = {cn: getattr(f, "subject", None) for cn, f in clip_features.items()}
    uniq = sorted({s for s in subjects.values() if s is not None})
    splits = {k: {"clip_features": {}, "clip_labels": {}} for k in ("train", "val", "test")}

    if None not in subjects.values() and len(uniq) >= 3:
        rnd.shuffle(uniq)
        n = len(uniq)
        n_val = max(1, round(n * val_ratio))
        n_test = max(1, round(n * (1 - train_ratio - val_ratio)))
        n_train = max(1, n - n_val - n_test)
        groups = {"train": uniq[:n_train], "val": uniq[n_train:n_train + n_val], "test": uniq[n_train + n_val:]}
        assign = {s: k for k, ss in groups.items() for s in ss}
        for cn in clip_features:
            k = assign[subjects[cn]]
            splits[k]["clip_features"][cn] = clip_features[cn]
            splits[k]["clip_labels"][cn] = clip_labels[cn]
        LAST_SPLIT_INFO.clear()
        LAST_SPLIT_INFO.update({"level": "subjek", **{k: sorted(v) for k, v in groups.items()}})
        return splits

    by_label: Dict[int, List[str]] = {}
    for cn, lbl in clip_labels.items():
        by_label.setdefault(lbl, []).append(cn)
    for lbl, names in by_label.items():
        names = sorted(names)
        rnd.shuffle(names)
        n = len(names)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
        tr, va, te = names[:n_train], names[n_train:n_train + n_val], names[n_train + n_val:]
        if not te and len(va) > 1:
            te = [va.pop()]
        for k, lst in (("train", tr), ("val", va), ("test", te)):
            for cn in lst:
                splits[k]["clip_features"][cn] = clip_features[cn]
                splits[k]["clip_labels"][cn] = clip_labels[cn]
    LAST_SPLIT_INFO.clear()
    LAST_SPLIT_INFO.update({"level": "klip", **{k: sorted(v["clip_labels"]) for k, v in splits.items()}})
    return splits


def _segments(feats: List[Optional[torch.Tensor]], frame_ids: List[int]) -> List[List[torch.Tensor]]:
    """Potong menjadi segmen frame berurutan yang valid (putus di None dan di loncatan nomor frame)."""
    segs, cur, prev = [], [], None
    for f, fid in zip(feats, frame_ids):
        if f is None or (prev is not None and fid != prev + 1):
            if cur:
                segs.append(cur)
            cur = []
        if f is not None:
            cur.append(f)
        prev = fid
    if cur:
        segs.append(cur)
    return segs


def build_sequences(
    clip_features: Dict[str, List[torch.Tensor]],
    clip_labels: Dict[str, int],
    seq_len: int = 30,
    stride: int = 15,
    use_aug: bool = False,
) -> Tuple[List[torch.Tensor], List[int]]:
    """Sliding window di dalam segmen (seperti notebook 08). use_aug: tambah sekuens dari fitur augmentasi (train)."""
    sequences, labels = [], []
    for cn, feats in clip_features.items():
        label = clip_labels[cn]
        ids = getattr(feats, "frame_ids", list(range(len(feats))))
        sources = [list(feats)]
        if use_aug and getattr(feats, "aug", None) is not None:
            sources.append(list(feats.aug))
        for src in sources:
            for seg in _segments(src, ids):
                for start in range(0, len(seg) - seq_len + 1, stride):
                    sequences.append(torch.stack(seg[start:start + seq_len], dim=0))
                    labels.append(label)
    return sequences, labels


def build_splits_with_sequences(
    clip_features: Dict[str, List[torch.Tensor]],
    clip_labels: Dict[str, int],
    seq_len: int = 30,
    stride: int = 15,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    seed: int = SEED,
) -> Dict[str, Tuple[List[torch.Tensor], List[int]]]:
    """Split dulu (subjek/klip), lalu bangun sequences per split. Augmentasi crop hanya untuk train.
    Jika ada kelompok (train/val/test) yang tidak berisi sekuens kedua kelas, pembagian diacak ulang dengan
    seed berikutnya (maks. 50 kali) — tetap deterministik; seed yang dipakai dicatat di LAST_SPLIT_INFO."""
    out = None
    for attempt in range(50):
        clip_splits = split_clips(clip_features, clip_labels, train_ratio=train_ratio, val_ratio=val_ratio,
                                  seed=seed + attempt)
        out = {k: build_sequences(v["clip_features"], v["clip_labels"], seq_len=seq_len, stride=stride,
                                  use_aug=(k == "train"))
               for k, v in clip_splits.items()}
        if all(len(set(out[k][1])) == 2 for k in out):
            break
    LAST_SPLIT_INFO["seed"] = seed + attempt
    LAST_SPLIT_INFO["sequences"] = {k: {"total": len(v[1]), "drowsy": int(sum(1 for y in v[1] if y == 0))}
                                    for k, v in out.items()}
    return out


def compute_norm_stats(sequences: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean dan std dari sequences TRAINING saja (z-score; disimpan di dalam model)."""
    all_feats = torch.cat([s.reshape(-1, s.shape[-1]) for s in sequences], dim=0)
    return all_feats.mean(dim=0), all_feats.std(dim=0).clamp(min=1e-8)


def split_sequences(sequences, labels, train_ratio=0.70, val_ratio=0.10, seed=SEED):
    """[DEPRECATED] split di level sequence (bocor). Dipertahankan untuk kompatibilitas; gunakan build_splits_with_sequences."""
    rnd = random.Random(seed)
    by_label: Dict[int, List[torch.Tensor]] = {}
    for seq, lbl in zip(sequences, labels):
        by_label.setdefault(lbl, []).append(seq)
    splits = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for lbl, seqs in by_label.items():
        rnd.shuffle(seqs)
        n = len(seqs)
        n_train, n_val = max(1, int(n * train_ratio)), max(1, int(n * val_ratio))
        for k, part in (("train", seqs[:n_train]), ("val", seqs[n_train:n_train + n_val]), ("test", seqs[n_train + n_val:])):
            splits[k][0].extend(part)
            splits[k][1].extend([lbl] * len(part))
    return splits


# ============================================================
# SECTION 7: PYTORCH DATASET
# ============================================================
class SequenceDataset(TorchDataset):
    """Dataset sequences + labels. Normalisasi kini di dalam model (norm_mean/std hanya untuk kompatibilitas)."""
    def __init__(self, sequences, labels, norm_mean=None, norm_std=None, augment: bool = False):
        self.sequences, self.labels, self.augment = sequences, labels, augment

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], torch.tensor(self.labels[idx], dtype=torch.long)


# ============================================================
# SECTION 8: HYPERPARAMETER VALIDATION
# ============================================================
def validate_hyperparameters(config: TrainingConfig, dataset_size: int = 100) -> List[HPValidationMsg]:
    msgs = []
    if config.learning_rate > 0.1:
        msgs.append(HPValidationMsg("error", "Learning rate > 0.1 terlalu besar, training akan diverge."))
    if config.learning_rate <= 0:
        msgs.append(HPValidationMsg("error", "Learning rate harus positif."))
    if config.epochs < 1:
        msgs.append(HPValidationMsg("error", "Jumlah epoch harus minimal 1."))
    if config.batch_size < 1:
        msgs.append(HPValidationMsg("error", "Batch size harus minimal 1."))
    if config.seq_len < 5:
        msgs.append(HPValidationMsg("error", "Sequence length terlalu pendek (minimal 5)."))
    if config.split_train + config.split_val + config.split_test > 1.01:
        msgs.append(HPValidationMsg("error", "Total split ratio melebihi 1.0."))
    if config.lstm_dropout > 0.5:
        msgs.append(HPValidationMsg("warning", f"LSTM Dropout={config.lstm_dropout:.2f} terlalu tinggi, model mungkin underfitting."))
    if config.fc_dropout > 0.5:
        msgs.append(HPValidationMsg("warning", f"FC Dropout={config.fc_dropout:.2f} terlalu tinggi."))
    if config.epochs > 100:
        msgs.append(HPValidationMsg("warning", f"Epochs={config.epochs} — training akan memakan waktu lama."))
    if config.batch_size > dataset_size // 2:
        msgs.append(HPValidationMsg("warning", f"Batch size ({config.batch_size}) > setengah dataset ({dataset_size}). Gradient mungkin tidak stabil."))
    if config.hidden_dim >= 512 and config.bidirectional and config.num_layers >= 3:
        msgs.append(HPValidationMsg("warning", "Kombinasi hidden_dim ≥ 512 + bidirectional + 3 layers membutuhkan VRAM besar."))
    if dataset_size < 500 and config.hidden_dim > 256:
        msgs.append(HPValidationMsg("tip", f"Dataset kecil ({dataset_size} sample). Coba hidden_dim=128 atau 256 untuk menghindari overfitting."))
    if config.bidirectional:
        msgs.append(HPValidationMsg("tip", "Bidirectional ~2x lebih lambat. Model skripsi memakai LSTM satu arah (keputusan 7 Okt)."))
    if not config.use_attention:
        msgs.append(HPValidationMsg("tip", "Attention biasanya meningkatkan performa. Model skripsi memakai Additive Attention."))
    msgs.append(HPValidationMsg("tip", "Epoch terbaik dipilih dengan aturan skripsi: F1 macro − max(0; 0,70 − recall kantuk) pada data val."))
    return msgs


# ============================================================
# SECTION 9: TRAINING LOOP (aturan dan augmentasi notebook 09)
# ============================================================
def _compute_f2(y_true, y_pred) -> float:
    """F2-score, kelas positif = 0 (kantuk)."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    denom = 4 * precision + recall
    return 5 * precision * recall / denom if denom > 0 else 0.0


def _binary_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    f1s = []
    for c in (0, 1):
        tp = int(((yp == c) & (yt == c)).sum()); fp = int(((yp == c) & (yt != c)).sum()); fn = int(((yp != c) & (yt == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        if c == DROWSY_INDEX:
            out.update(precision=p, recall=r, f1=f1s[-1])
    out["f1_macro"] = float(np.mean(f1s))
    out["f2"] = _compute_f2(y_true, y_pred)
    out["accuracy"] = float((yt == yp).mean()) if len(yt) else 0.0
    return out


def _set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def _augment_batch(x: torch.Tensor, feat_std: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Augmentasi sekuens notebook 09: ubah kecepatan, drop 1–3 frame, noise × std fitur."""
    B, T, D = x.shape
    dev, a = x.device, SEQ_AUG
    x = x.clone()
    apply = torch.rand(B, generator=gen, device=dev) < a["p_speed"]
    length = (T * (0.75 + 0.25 * torch.rand(B, generator=gen, device=dev))).round()
    start = ((T - length) * torch.rand(B, generator=gen, device=dev)).floor()
    pos = start[:, None] + (length - 1)[:, None] * torch.linspace(0, 1, T, device=dev)[None, :]
    lo = pos.floor().long().clamp(0, T - 1); hi = (lo + 1).clamp(max=T - 1); w = (pos - lo.float()).unsqueeze(-1)
    stretched = x.gather(1, lo.unsqueeze(-1).expand(-1, -1, D)) * (1 - w) + x.gather(1, hi.unsqueeze(-1).expand(-1, -1, D)) * w
    x = torch.where(apply[:, None, None], stretched, x)
    apply = torch.rand(B, generator=gen, device=dev) < a["p_drop"]
    n_drop = torch.randint(1, 4, (B,), generator=gen, device=dev)
    frames = torch.randint(0, T, (B, 3), generator=gen, device=dev)
    rows = torch.arange(B, device=dev)
    for j in range(3):
        sel = apply & (j < n_drop)
        t = frames[:, j]; src = torch.where(t > 0, t - 1, t + 1)
        x[rows[sel], t[sel]] = x[rows[sel], src[sel]]
    apply = torch.rand(B, generator=gen, device=dev) < a["p_noise"]
    x = x + torch.randn(x.shape, generator=gen, device=dev) * a["noise_std"] * feat_std * apply[:, None, None]
    return x


@torch.no_grad()
def _predict(model, X: torch.Tensor, batch: int = 512) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits = torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)]) if len(X) else torch.empty(0, 2, device=DEVICE)
    return logits, torch.softmax(logits, dim=1)[:, DROWSY_INDEX] if len(X) else torch.empty(0, device=DEVICE)


def build_model(config: TrainingConfig) -> DrowsinessLSTM:
    return DrowsinessLSTM(hidden_dim=config.hidden_dim, num_layers=config.num_layers, use_attention=config.use_attention,
                          lstm_dropout=config.lstm_dropout, fc_dropout=config.fc_dropout,
                          fc_activation=config.fc_activation, bidirectional=config.bidirectional)


def train_lstm_model(
    config: TrainingConfig,
    splits: Dict[str, Tuple[List[torch.Tensor], List[int]]],
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    progress_cb: Optional[Callable[[int, int, Dict], None]] = None,
) -> Tuple[nn.Module, TrainingHistory, Dict]:
    """Training seperti notebook 09: seed tetap, normalisasi di dalam model, augmentasi sekuens,
    epoch terbaik = skor F1 macro − max(0; 0,70 − recall kantuk) di val, early stopping pada skor."""
    _set_seed(config.seed)
    gen = torch.Generator(device=DEVICE).manual_seed(config.seed)
    Xtr = torch.stack(splits["train"][0]).to(DEVICE); ytr = torch.tensor(splits["train"][1], device=DEVICE)
    has_val = len(splits["val"][0]) > 0 and len(set(splits["val"][1])) == 2
    val_key = "val" if has_val else "train"            # cadangan jika val kosong / satu kelas
    Xva = torch.stack(splits[val_key][0]).to(DEVICE); yva = torch.tensor(splits[val_key][1], device=DEVICE)

    model = build_model(config).to(DEVICE)
    model.set_normalization(norm_mean, norm_std)
    counts = torch.bincount(ytr, minlength=2).float()
    weight = (counts.sum() / (2 * counts.clamp(min=1))).to(DEVICE) if (counts > 0).all() else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=config.label_smoothing)

    if config.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    elif config.optimizer == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    steps = max(1, math.ceil(len(Xtr) / config.batch_size))
    if config.scheduler == "OneCycleLR":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config.learning_rate, epochs=config.epochs, steps_per_epoch=steps)
    elif config.scheduler == "CosineAnnealing":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-6)
    elif config.scheduler == "StepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, config.epochs // 3), gamma=0.1)
    else:
        scheduler = None
    feat_std = norm_std.to(DEVICE)

    history = TrainingHistory()
    best_state, best_score, patience = None, -float("inf"), 0
    for epoch in range(config.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen, device=DEVICE)
        loss_sum, correct = 0.0, 0
        for i in range(0, len(Xtr), config.batch_size):
            idx = perm[i:i + config.batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            if config.use_seq_aug:
                xb = _augment_batch(xb, feat_std, gen)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if scheduler is not None and config.scheduler == "OneCycleLR":
                scheduler.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
        if scheduler is not None and config.scheduler != "OneCycleLR":
            scheduler.step()

        logits_va, _ = _predict(model, Xva)
        val_loss = F.cross_entropy(logits_va, yva).item()
        m = _binary_metrics(yva.tolist(), logits_va.argmax(1).tolist())
        score = m["f1_macro"] - max(0.0, RECALL_MIN - m["recall"])
        history.train_loss.append(loss_sum / len(Xtr)); history.train_acc.append(correct / len(Xtr))
        history.val_loss.append(val_loss); history.val_acc.append(m["accuracy"]); history.val_f2.append(m["f2"])
        history.val_f1.append(m["f1_macro"]); history.val_recall.append(m["recall"]); history.val_score.append(score)

        if score > best_score + 1e-4:
            best_score, patience = score, 0
            history.best_epoch, history.best_val_f2, history.best_val_score = epoch, m["f2"], score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if progress_cb:
            progress_cb(epoch, config.epochs, {
                "train_loss": history.train_loss[-1], "val_loss": val_loss, "train_acc": history.train_acc[-1],
                "val_acc": m["accuracy"], "val_f2": m["f2"], "best_f2": history.best_val_f2,
                "best_epoch": history.best_epoch, "lr": optimizer.param_groups[0]["lr"],
                "val_f1": m["f1_macro"], "val_recall": m["recall"], "score": score, "val_source": val_key})
        if patience >= config.early_stop_patience:
            break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    if USE_CUDA:
        torch.cuda.empty_cache()
    return model, history, best_state


# ============================================================
# SECTION 10: EVALUASI MODEL (data test)
# ============================================================
def evaluate_model(model, sequences, labels, norm_mean=None, norm_std=None, batch_size: int = 512) -> EvalMetrics:
    """Evaluasi pada test set (ambang 0,5, kelas positif = kantuk). Normalisasi sudah di dalam model."""
    if not sequences:
        return EvalMetrics()
    X = torch.stack(sequences).to(DEVICE)
    logits, _ = _predict(model, X, batch_size)
    pred = logits.argmax(1).tolist()
    yt = list(labels)
    tp = sum(1 for t, p in zip(yt, pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(yt, pred) if t == 1 and p == 0)
    fn = sum(1 for t, p in zip(yt, pred) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(yt, pred) if t == 1 and p == 1)
    m = _binary_metrics(yt, pred)
    # Confusion matrix:          Prediksi Drowsy(0)  NotDrowsy(1)
    #   Aktual Drowsy(0)       [       TP               FN      ]
    #   Aktual NotDrowsy(1)    [       FP               TN      ]
    return EvalMetrics(accuracy=m["accuracy"], precision=m["precision"], recall=m["recall"], f1=m["f1"], f2=m["f2"],
                       tp=tp, fp=fp, fn=fn, tn=tn, confusion_matrix=[[tp, fn], [fp, tn]],
                       f1_macro=m["f1_macro"], n_sequences=len(yt))


def plot_confusion_matrix(metrics: EvalMetrics):
    if not _PLT_AVAILABLE:
        return None
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = np.array(metrics.confusion_matrix)
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Drowsy (0)", "Not Drowsy (1)"], fontsize=10)
    ax.set_yticklabels(["Drowsy (0)", "Not Drowsy (1)"], fontsize=10)
    ax.set_xlabel("Prediksi", fontsize=11, fontweight="bold"); ax.set_ylabel("Aktual", fontsize=11, fontweight="bold")
    ax.set_title(f"Confusion Matrix (test, F1 macro {metrics.f1_macro:.3f})", fontsize=12, fontweight="bold", pad=12)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_training_curves(history: TrainingHistory):
    if not _PLT_AVAILABLE:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ep = range(1, len(history.train_loss) + 1)
    ax1.plot(ep, history.train_loss, "o-", color="#0284C7", label="Train Loss", markersize=3, linewidth=1.5)
    ax1.plot(ep, history.val_loss, "s-", color="#EF4444", label="Val Loss", markersize=3, linewidth=1.5)
    ax1.axvline(history.best_epoch + 1, color="#10B981", linestyle="--", alpha=0.6, label=f"Best Epoch ({history.best_epoch + 1})")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Training & Validation Loss", fontweight="bold")
    ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)
    ax2.plot(ep, history.train_acc, "o-", color="#0284C7", label="Train Acc", markersize=3, linewidth=1.5)
    ax2.plot(ep, history.val_acc, "s-", color="#F59E0B", label="Val Acc", markersize=3, linewidth=1.5)
    ax2.plot(ep, history.val_f2, "D-", color="#10B981", label="Val F2", markersize=3, linewidth=1.5)
    if history.val_score:
        ax2.plot(ep, history.val_score, "^-", color="#7C3AED", label="Val skor pemilihan", markersize=3, linewidth=1.5)
    ax2.axvline(history.best_epoch + 1, color="#10B981", linestyle="--", alpha=0.6, label=f"Best Epoch ({history.best_epoch + 1})")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Score"); ax2.set_title("Accuracy, F2 & Skor Pemilihan", fontweight="bold")
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ============================================================
# SECTION 11: EXPORT MODEL (format save_lstm → dimuat aplikasi dengan load_lstm)
# ============================================================
def export_model(model_state: Dict, config: TrainingConfig, norm_mean: torch.Tensor, norm_std: torch.Tensor,
                 eval_metrics: EvalMetrics, history: TrainingHistory, save_dir: str) -> Dict[str, str]:
    os.makedirs(save_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model = build_model(config)
    model.load_state_dict(model_state, strict=True)        # mean/std normalisasi ikut di state
    metrics = {"accuracy": round(eval_metrics.accuracy, 4), "precision": round(eval_metrics.precision, 4),
               "recall": round(eval_metrics.recall, 4), "f1_score": round(eval_metrics.f1, 4),
               "f1_macro": round(eval_metrics.f1_macro, 4), "f2_score": round(eval_metrics.f2, 4),
               "confusion_matrix": eval_metrics.confusion_matrix}
    pth_path = os.path.join(save_dir, f"lstm_custom_{ts}.pth")
    save_lstm(model, pth_path, backbone="SWIN", experiment="custom", seed=int(config.seed), source="pelatihan aplikasi",
              timestamp=ts, f1_macro=float(eval_metrics.f1_macro), recall_drowsy=float(eval_metrics.recall))

    npz_path = os.path.join(save_dir, f"norm_stats_{ts}.npz")
    np.savez(npz_path, mean=norm_mean.cpu().numpy(), std=norm_std.cpu().numpy())

    json_path = os.path.join(save_dir, f"training_report_{ts}.json")
    report = {
        "timestamp": ts,
        "pipeline": "skripsi v2 (grayscale, crop persegi, Swin MRL strict, split subjek/klip, aturan F1 macro + recall ≥ 0,70)",
        "split": dict(LAST_SPLIT_INFO),
        "hyperparameters": {k: getattr(config, k) for k in (
            "hidden_dim", "num_layers", "bidirectional", "use_attention", "fc_activation", "lstm_dropout", "fc_dropout",
            "learning_rate", "batch_size", "epochs", "optimizer", "scheduler", "seq_len", "stride", "weight_decay",
            "label_smoothing", "use_seq_aug", "seed")},
        "metrics": metrics,
        "training": {"best_epoch": history.best_epoch + 1, "best_val_f2": round(history.best_val_f2, 4),
                     "best_val_score": round(history.best_val_score, 4), "total_epochs_run": len(history.train_loss)},
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return {"pth": pth_path, "npz": npz_path, "json": json_path}


def create_zip_bundle(file_paths: Dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fpath in file_paths.values():
            if os.path.isfile(fpath):
                zf.write(fpath, os.path.basename(fpath))
    return buf.getvalue()
