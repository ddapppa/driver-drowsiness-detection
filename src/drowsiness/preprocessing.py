"""
Preprocessing mata yang WAJIB sama antara notebook (training) dan aplikasi (real-time).

Alur satu frame:
    frame BGR -> grayscale 3 channel -> MediaPipe FaceMesh -> landmark (piksel)
              -> EAR 16 titik (kiri, kanan)
              -> crop mata persegi padding 12% -> resize 224 (LANCZOS) -> normalisasi mean/std MRL

Sumber logika: notebook arsip 06 (crop persegi 12%, FaceMesh refine_landmarks=True)
dan streamlit_app/inference.py (indeks 16 landmark dan rumus EAR).
Perbedaan dengan prototipe aplikasi (temuan 6, 7, 18b):
    - crop persegi 12% (aplikasi lama: persegi panjang 18%)
    - frame diubah ke grayscale dulu (aplikasi lama: berwarna)
    - pengaturan FaceMesh dikunci di satu tempat (refine_landmarks=True)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

# ── Indeks 16 landmark kontur mata (MediaPipe FaceMesh) ─────────
LEFT_EYE_IDX = [33, 7, 163, 144, 145, 153, 154, 155,
                133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_IDX = [362, 382, 381, 380, 374, 373, 390, 249,
                 263, 466, 388, 387, 386, 385, 384, 398]

# ── EAR 16 titik: posisi di dalam daftar indeks di atas ─────────
EAR_H_OUTER = 0                                    # sudut luar mata
EAR_H_INNER = 8                                    # sudut dalam mata
EAR_V_PAIRS = [(13, 3), (12, 4), (11, 5), (10, 6)]  # 4 pasang kelopak atas-bawah

# ── Crop dan normalisasi (sama dengan training) ─────────────────
CROP_MARGIN = 0.12          # padding 12% per sisi
MIN_CROP_SIZE = 20          # crop < 20 piksel dianggap gagal (sama dengan notebook 06)
TARGET_SIZE = (224, 224)
MRL_MEAN = (0.3772, 0.3772, 0.3772)
MRL_STD = (0.1544, 0.1544, 0.1544)

# ── Pengaturan FaceMesh (temuan 18b: refine_landmarks memengaruhi EAR) ──
FACE_MESH_CONFIG = {
    "max_num_faces": 1,
    "refine_landmarks": True,
    "min_detection_confidence": 0.5,
}
MIN_TRACKING_CONFIDENCE = 0.5  # hanya dipakai pada mode video


def create_face_mesh(static_image_mode: bool):
    """
    Membuat MediaPipe FaceMesh dengan pengaturan yang dikunci.
    static_image_mode=True  : gambar lepas (notebook 06, dataset frame)
    static_image_mode=False : video berurutan (aplikasi webcam, putar ulang video)
    """
    import mediapipe as mp  # diimpor di sini agar fungsi lain bisa dipakai tanpa MediaPipe

    kwargs = dict(FACE_MESH_CONFIG, static_image_mode=static_image_mode)
    if not static_image_mode:
        kwargs["min_tracking_confidence"] = MIN_TRACKING_CONFIDENCE
    return mp.solutions.face_mesh.FaceMesh(**kwargs)


def to_gray_3ch(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Ubah frame ke grayscale lalu tiru ke 3 channel (temuan 7).
    Frame NTHU dan rekaman yang sudah grayscale tidak berubah.
    """
    if frame_bgr.ndim == 2:
        gray = frame_bgr
    else:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def detect_landmarks(face_mesh, frame_bgr: np.ndarray) -> np.ndarray | None:
    """
    Jalankan FaceMesh pada frame BGR. Return array (N, 2) koordinat piksel (x, y),
    atau None jika wajah tidak terdeteksi.
    """
    h, w = frame_bgr.shape[:2]
    results = face_mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None
    lm = results.multi_face_landmarks[0].landmark
    return np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)


def compute_ear(points: np.ndarray, eye_idx: list[int]) -> float:
    """
    EAR 16 titik = rata-rata 4 jarak vertikal / jarak horizontal.
    Return NaN jika jarak horizontal ~0 (landmark rusak), BUKAN 0,
    karena 0 berarti "mata tertutup" dan bisa memicu alarm palsu.
    """
    p_outer = points[eye_idx[EAR_H_OUTER]]
    p_inner = points[eye_idx[EAR_H_INNER]]
    horizontal = float(np.linalg.norm(p_outer - p_inner))
    if horizontal < 1e-6:
        return float("nan")
    verticals = [float(np.linalg.norm(points[eye_idx[u]] - points[eye_idx[l]]))
                 for u, l in EAR_V_PAIRS]
    return float(np.mean(verticals)) / horizontal


def eye_bbox(points: np.ndarray, eye_idx: list[int], img_w: int, img_h: int,
             margin: float = CROP_MARGIN) -> tuple[int, int, int, int] | None:
    """
    Kotak persegi untuk satu mata (sama dengan get_single_eye_bbox di notebook 06).
    Sisi = sisi terpanjang kontur mata, ditambah padding `margin` per sisi.
    Return (x1, y1, x2, y2) piksel, atau None jika terlalu kecil.
    """
    xs = points[eye_idx, 0]
    ys = points[eye_idx, 1]
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())

    side = max(x_max - x_min, y_max - y_min)
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    half = side / 2 + side * margin

    x1 = max(0, int(cx - half))
    y1 = max(0, int(cy - half))
    x2 = min(img_w, int(cx + half))
    y2 = min(img_h, int(cy + half))

    if (x2 - x1) < MIN_CROP_SIZE or (y2 - y1) < MIN_CROP_SIZE:
        return None
    return x1, y1, x2, y2


def crop_eye(frame_bgr: np.ndarray, points: np.ndarray, eye_idx: list[int],
             margin: float = CROP_MARGIN, target_size: tuple[int, int] = TARGET_SIZE) -> np.ndarray | None:
    """
    Crop satu mata, resize ke 224x224 dengan LANCZOS (sama dengan notebook 06).
    Return array RGB uint8 (224, 224, 3), atau None jika gagal.
    """
    h, w = frame_bgr.shape[:2]
    bbox = eye_bbox(points, eye_idx, w, h, margin)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    crop_rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    if crop_rgb.size == 0:
        return None
    pil_img = Image.fromarray(crop_rgb).resize(target_size, Image.Resampling.LANCZOS)
    return np.asarray(pil_img)


def normalize_eye(crop_rgb: np.ndarray) -> np.ndarray:
    """
    Sama dengan ToTensor + Normalize(mean/std MRL): skala [0,1], normalisasi,
    lalu susunan channel (C, H, W). Return float32 (3, 224, 224).
    """
    img = crop_rgb.astype(np.float32) / 255.0
    img = (img - np.array(MRL_MEAN, dtype=np.float32)) / np.array(MRL_STD, dtype=np.float32)
    return np.transpose(img, (2, 0, 1)).copy()


@dataclass
class EyeData:
    left_crop: np.ndarray | None     # RGB uint8 224x224, atau None
    right_crop: np.ndarray | None
    left_ear: float                  # NaN jika gagal
    right_ear: float

    @property
    def min_ear(self) -> float:
        """EAR mata yang lebih tertutup (sama dengan analisis temuan 18)."""
        values = [e for e in (self.left_ear, self.right_ear) if np.isfinite(e)]
        return min(values) if values else float("nan")

    @property
    def mean_ear(self) -> float:
        values = [e for e in (self.left_ear, self.right_ear) if np.isfinite(e)]
        return float(np.mean(values)) if values else float("nan")


def extract_eyes(face_mesh, frame_bgr: np.ndarray, margin: float = CROP_MARGIN) -> EyeData | None:
    """
    Proses lengkap satu frame: grayscale -> landmark -> EAR kiri/kanan -> crop kiri/kanan.
    Return None jika wajah tidak terdeteksi.
    """
    gray = to_gray_3ch(frame_bgr)
    points = detect_landmarks(face_mesh, gray)
    if points is None:
        return None
    return EyeData(
        left_crop=crop_eye(gray, points, LEFT_EYE_IDX, margin),
        right_crop=crop_eye(gray, points, RIGHT_EYE_IDX, margin),
        left_ear=compute_ear(points, LEFT_EYE_IDX),
        right_ear=compute_ear(points, RIGHT_EYE_IDX),
    )
