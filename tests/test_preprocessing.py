"""Tes otomatis untuk preprocessing mata (src/drowsiness/preprocessing.py). Jalankan: pytest -v"""
import cv2
import numpy as np
import pytest

from drowsiness.config import NTHU_RAW_DIR, SELF_RECORDED_RAW_DIR
from drowsiness.preprocessing import (
    CROP_MARGIN,
    FACE_MESH_CONFIG,
    LEFT_EYE_IDX,
    MRL_MEAN,
    RIGHT_EYE_IDX,
    TARGET_SIZE,
    EyeData,
    compute_ear,
    create_face_mesh,
    crop_eye,
    extract_eyes,
    eye_bbox,
    normalize_eye,
    to_gray_3ch,
)


def make_eye_points(width=100.0, height=30.0, cx=320.0, cy=240.0, idx=LEFT_EYE_IDX):
    """
    Landmark buatan untuk satu mata: sudut luar/dalam berjarak `width`,
    4 pasang kelopak atas-bawah berjarak `height`. Titik lain di (0, 0) tidak dipakai.
    """
    pts = np.zeros((478, 2), dtype=np.float32)
    pts[idx[0]] = (cx - width / 2, cy)          # sudut luar
    pts[idx[8]] = (cx + width / 2, cy)          # sudut dalam
    for k, (u, l) in enumerate([(13, 3), (12, 4), (11, 5), (10, 6)]):
        x = cx - width / 4 + k * width / 6
        pts[idx[u]] = (x, cy - height / 2)      # kelopak atas
        pts[idx[l]] = (x, cy + height / 2)      # kelopak bawah
    # Titik sisa kontur mata: taruh di garis tengah agar ikut membentuk kotak
    for i in (1, 2, 7, 9, 14, 15):
        pts[idx[i]] = (cx, cy)
    return pts


# ── Pengaturan yang wajib sama dengan training ────────────────

def test_settings_match_training():
    """Temuan 6 dan 18b: crop 12% dan refine_landmarks=True tidak boleh berubah diam-diam."""
    assert CROP_MARGIN == 0.12
    assert FACE_MESH_CONFIG["refine_landmarks"] is True
    assert FACE_MESH_CONFIG["max_num_faces"] == 1
    assert TARGET_SIZE == (224, 224)
    assert len(LEFT_EYE_IDX) == len(RIGHT_EYE_IDX) == 16


# ── EAR ───────────────────────────────────────────────────────

def test_ear_formula():
    """Lebar 100, tinggi 30 -> EAR = 30/100 = 0,30."""
    pts = make_eye_points(width=100, height=30)
    assert compute_ear(pts, LEFT_EYE_IDX) == pytest.approx(0.30)


def test_ear_smaller_when_eye_closes():
    open_eye = compute_ear(make_eye_points(height=30), LEFT_EYE_IDX)
    closed_eye = compute_ear(make_eye_points(height=5), LEFT_EYE_IDX)
    assert closed_eye < open_eye


def test_ear_does_not_depend_on_face_size():
    """Wajah dekat/jauh dari kamera (skala 2x) -> EAR sama."""
    near = compute_ear(make_eye_points(width=200, height=60), LEFT_EYE_IDX)
    far = compute_ear(make_eye_points(width=100, height=30), LEFT_EYE_IDX)
    assert near == pytest.approx(far)


def test_ear_broken_landmark_returns_nan_not_zero():
    """Landmark rusak (lebar 0) -> NaN. Nilai 0 akan dianggap mata tertutup dan memicu alarm palsu."""
    pts = make_eye_points(width=0)
    assert np.isnan(compute_ear(pts, LEFT_EYE_IDX))


# ── Kotak crop ────────────────────────────────────────────────

def test_bbox_is_square_with_12_percent_padding():
    """Lebar mata 100 -> sisi kotak = 100 + 2 x 12 = 124 piksel, persegi (temuan 6)."""
    pts = make_eye_points(width=100, height=30)
    x1, y1, x2, y2 = eye_bbox(pts, LEFT_EYE_IDX, 640, 480)
    assert (x2 - x1) == pytest.approx(124, abs=1)
    assert (y2 - y1) == pytest.approx(124, abs=1)


def test_bbox_clamped_to_image_border():
    pts = make_eye_points(cx=10, cy=10)
    x1, y1, x2, y2 = eye_bbox(pts, LEFT_EYE_IDX, 640, 480)
    assert x1 == 0 and y1 == 0
    assert x2 <= 640 and y2 <= 480


def test_bbox_too_small_returns_none():
    pts = make_eye_points(width=10, height=3)
    assert eye_bbox(pts, LEFT_EYE_IDX, 640, 480) is None


# ── Crop, grayscale, normalisasi ──────────────────────────────

def test_crop_shape_and_type():
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    crop = crop_eye(frame, make_eye_points(), LEFT_EYE_IDX)
    assert crop.shape == (224, 224, 3)
    assert crop.dtype == np.uint8


def test_gray_3ch_from_color():
    """Frame berwarna -> 3 channel identik (temuan 7)."""
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    frame[..., 2] = 200  # merah saja
    gray = to_gray_3ch(frame)
    assert gray.shape == (10, 10, 3)
    assert np.array_equal(gray[..., 0], gray[..., 1]) and np.array_equal(gray[..., 1], gray[..., 2])


def test_gray_3ch_keeps_grayscale_frame_unchanged():
    """Frame NTHU/rekaman yang sudah grayscale tidak berubah."""
    gray = np.random.default_rng(1).integers(0, 255, (20, 20), dtype=np.uint8)
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    assert np.array_equal(to_gray_3ch(frame), frame)


def test_normalize_matches_mrl_stats():
    """Piksel bernilai mean MRL -> 0 setelah normalisasi; susunan (C, H, W)."""
    value = round(MRL_MEAN[0] * 255)
    crop = np.full((224, 224, 3), value, dtype=np.uint8)
    out = normalize_eye(crop)
    assert out.shape == (3, 224, 224)
    assert out.dtype == np.float32
    assert np.abs(out).max() < 0.02


def test_eye_data_min_and_mean_ignore_nan():
    data = EyeData(None, None, left_ear=0.20, right_ear=float("nan"))
    assert data.min_ear == pytest.approx(0.20)
    assert data.mean_ear == pytest.approx(0.20)
    assert np.isnan(EyeData(None, None, float("nan"), float("nan")).min_ear)


# ── Uji dengan frame asli (dilewati jika data tidak ada) ──────

REAL_FRAMES = [
    NTHU_RAW_DIR / "notdrowsy" / "001_noglasses_nonsleepyCombination_10_notdrowsy.jpg",
    SELF_RECORDED_RAW_DIR / "frames" / "notdrowsy" / "101_noglasses_nonsleepyCombination_10_notdrowsy.jpg",
]


@pytest.mark.parametrize("path", REAL_FRAMES, ids=["nthu_001", "self_101"])
def test_extract_eyes_on_real_frame(path):
    if not path.exists():
        pytest.skip(f"Data tidak ada: {path}")
    frame = cv2.imread(str(path))
    with create_face_mesh(static_image_mode=True) as face_mesh:
        data = extract_eyes(face_mesh, frame)
    assert data is not None, "Wajah tidak terdeteksi"
    assert data.left_crop.shape == (224, 224, 3)
    assert data.right_crop.shape == (224, 224, 3)
    # Mata terbuka normal: EAR wajar (lihat tabel EAR Rencana 3.3)
    assert 0.08 < data.left_ear < 0.45
    assert 0.08 < data.right_ear < 0.45


def test_no_face_returns_none():
    blank = np.full((480, 640, 3), 128, dtype=np.uint8)
    with create_face_mesh(static_image_mode=True) as face_mesh:
        assert extract_eyes(face_mesh, blank) is None
