"""
Tes streamlit_app/inference.py (pipeline aplikasi v5: Swin-LSTM + fuzzy Mamdani).

Jalankan dari folder SKRIPSI:  pytest tests/test_inference.py -v
Tes otomatis dilewati (skip) jika model (models/) atau data val (data/processed/) tidak ada.
Inti tes: aplikasi harus menghasilkan probabilitas dan EAR yang sama dengan pipeline training
(fitur 07_B → sekuens 30 frame → LSTM), seperti dipakai notebook 11.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "streamlit_app"))

from drowsiness.config import EAR_DIR, FEATURES_DIR, MODELS_DIR  # noqa: E402

LSTM_PATH = MODELS_DIR / "lstm" / "B" / "SWIN" / "seed_42" / "SWIN_LSTM.pth"
FUZZY_PATH = MODELS_DIR / "fuzzy" / "fuzzy_params.json"
FEAT_PATH = FEATURES_DIR / "SWIN" / "SWIN_features_val.pt"
MANIFEST = EAR_DIR / "eye_manifest.csv"
VIDEO = "104_glasses_slowBlinkWithNodding"   # video val rekaman, tanpa celah frame di awal
N_FRAMES = 150

needs_files = pytest.mark.skipif(
    not all(p.exists() for p in (LSTM_PATH, FUZZY_PATH, FEAT_PATH, MANIFEST)),
    reason="model atau data val tidak tersedia")


@pytest.fixture(scope="module")
def detector_cls():
    from inference import DrowsinessDetector
    return DrowsinessDetector


@pytest.fixture(scope="module")
def frames():
    man = pd.read_csv(MANIFEST, dtype={"subject": str})
    fr = man[(man.split == "val") & (man.video == VIDEO)].sort_values("frame").head(N_FRAMES)
    assert (np.diff(fr.frame.to_numpy()) == 1).all(), "video uji harus tanpa celah frame"
    return fr


@needs_files
def test_matches_training_pipeline(detector_cls, frames):
    """Probabilitas LSTM dan EAR aplikasi = hasil dari fitur 07_B (training) untuk frame yang sama."""
    import cv2
    from drowsiness.models import load_lstm

    det = detector_cls(static_image_mode=True)          # sama dengan notebook 06
    app_p, app_ear = {}, {}
    for _, r in frames.iterrows():
        _, res = det.process_frame(cv2.imread(r.frame_path), draw_mesh=False)
        if np.isfinite(res.p_raw):
            app_p[r.frame], app_ear[r.frame] = res.p_raw, res.min_ear

    d = torch.load(FEAT_PATH, map_location="cpu", weights_only=False)
    idx = [i for i, v in enumerate(d["video"]) if v == VIDEO][:N_FRAMES]
    feat = torch.nanmean(torch.stack([d["left"][idx], d["right"][idx]]), dim=0)
    assert torch.isfinite(feat).all()
    lstm = load_lstm(LSTM_PATH, device=det.device)
    ear = frames.ear_mean.to_numpy()
    for end in range(29, N_FRAMES):
        frame = int(d["frame"][idx[end]])
        p_ref = float(lstm.predict_proba(feat[end - 29:end + 1][None].to(det.device))[0])
        assert app_p[frame] == pytest.approx(p_ref, abs=1e-4)
        assert app_ear[frame] == pytest.approx(np.nanmean(ear[end - 29:end + 1]), abs=1e-9)
    assert len(app_p) == N_FRAMES - 29


@needs_files
def test_calibration_then_decisions(detector_cls, frames):
    """90 frame pertama = KALIBRASI (NORMAL, tanpa keputusan fuzzy); setelah itu PROSES."""
    import cv2
    det = detector_cls(static_image_mode=True)
    results = [det.process_frame(cv2.imread(p), draw_mesh=False)[1] for p in frames.frame_path[:100]]
    calib = [r for r in results if r.run_state == "KALIBRASI"]
    assert len(calib) == 89 and all(r.status_level == "NORMAL" and not r.decision for r in calib)
    assert results[-1].run_state == "PROSES" and results[-1].decision
    assert np.isfinite(results[-1].ear_relative) and 0 <= results[-1].alert_score <= 100


@needs_files
def test_face_loss_holds_then_downgrades(detector_cls, frames):
    """Wajah hilang: buffer direset, level ditahan; > 60 frame saat DANGER → WARNING."""
    import cv2
    det = detector_cls(static_image_mode=True)
    for p in frames.frame_path[:40]:
        det.process_frame(cv2.imread(p), draw_mesh=False)
    det.level, det.alarm_level, det._alarm_on = "DANGER", "DANGER", True
    blank = np.zeros_like(cv2.imread(frames.frame_path.iloc[0]))
    res = [det.process_frame(blank, draw_mesh=False)[1] for _ in range(61)]
    assert all(r.run_state == "MATI" and r.buffer_fill == 0 for r in res)
    assert all(r.status_level == "DANGER" for r in res[:59])
    assert res[-1].status_level == "WARNING" and res[-1].fuzzy_level == "WARNING"


@needs_files
def test_recalibration_request(detector_cls, frames):
    """Permintaan kalibrasi ulang mengosongkan baseline dan kembali ke KALIBRASI."""
    import cv2
    det = detector_cls(static_image_mode=True)
    for p in frames.frame_path[:95]:
        det.process_frame(cv2.imread(p), draw_mesh=False)
    assert det.baseline.is_ready
    det.request_recalibration()
    _, res = det.process_frame(cv2.imread(frames.frame_path.iloc[95]), draw_mesh=False)
    assert res.run_state == "KALIBRASI" and res.status_level == "NORMAL" and not det.baseline.is_ready


@needs_files
def test_alarm_hold(detector_cls):
    """Alarm menyala setelah ALARM_HOLD_FRAMES keputusan berturut-turut ≥ WARNING; padam saat NORMAL."""
    from inference import ALARM_HOLD_FRAMES, NOMINAL_FPS
    det = detector_cls(static_image_mode=True)

    def step(lv, fps=NOMINAL_FPS):                                         # satu keputusan = satu frame berikutnya
        det._t += 1.0 / fps
        return det._update_alarm(lv)

    seq = ["WARNING"] * (ALARM_HOLD_FRAMES - 1)
    assert all(step(lv) == "NORMAL" for lv in seq)                         # belum cukup lama
    assert step("NORMAL") == "NORMAL"                                      # hitungan putus
    assert all(step("WARNING") == "NORMAL" for _ in range(ALARM_HOLD_FRAMES - 1))
    assert step("WARNING") == "WARNING"                                    # ke-N berturut-turut (30 FPS) → menyala
    assert step("DANGER") == "DANGER"                                      # selama menyala, ikut fuzzy langsung
    assert step("NORMAL") == "NORMAL"                                      # padam


@needs_files
def test_alarm_hold_is_in_seconds(detector_cls):
    """Kamera lambat (15 FPS): alarm tetap menyala setelah ±alarm_hold_s detik, bukan setelah N frame."""
    det = detector_cls(static_image_mode=True)
    hold_s, n = det.alarm_hold_s, 0
    while True:
        det._t += 1.0 / 15
        n += 1
        if det._update_alarm("WARNING") == "WARNING":
            break
    assert abs((n - 1) / 15 - hold_s) <= 1 / 15 + 1e-9                    # ±1 frame dari waktu penahanan
    assert n < det.alarm_hold                                              # lebih sedikit frame daripada versi per frame


def test_app_rule_squint_is_normal():
    """Aplikasi: prob rendah + mata tertutup → NORMAL; fuzzy asli (notebook 11) → WARNING."""
    from drowsiness.fuzzy import FuzzyParams, MamdaniDrowsinessFIS
    from inference import APP_RULES
    prm = FuzzyParams(ear_mode="relative",
                      prob_sets={"RENDAH": (0, 0, 0.4, 0.7), "SEDANG": (0.4, 0.7, 1), "TINGGI": (0.7, 1, 1, 1)},
                      ear_sets={"TERTUTUP": (0, 0, 0.75, 0.85), "SAYU": (0.75, 0.85, 0.95), "TERBUKA": (0.85, 0.95, 1.5, 1.5)})
    assert MamdaniDrowsinessFIS(prm).evaluate(0.2, 0.7, ear_baseline=1.0).label == "WARNING"
    assert MamdaniDrowsinessFIS(prm, rules=APP_RULES).evaluate(0.2, 0.7, ear_baseline=1.0).label == "NORMAL"
    assert MamdaniDrowsinessFIS(prm, rules=APP_RULES).evaluate(0.7, 0.7, ear_baseline=1.0).label == "DANGER"


@needs_files
def test_too_close_pauses_model(detector_cls, frames):
    """Wajah > MAX_FACE_WIDTH_RATIO lebar frame → TOO_CLOSE: model & kalibrasi tidak jalan, level ditahan."""
    import cv2
    from inference import MAX_FACE_WIDTH_RATIO
    from drowsiness.preprocessing import create_face_mesh, to_gray_3ch

    imgs = [cv2.imread(p) for p in frames.frame_path]
    h, w = imgs[0].shape[:2]
    lm = create_face_mesh(static_image_mode=True).process(
        cv2.cvtColor(to_gray_3ch(imgs[0]), cv2.COLOR_BGR2RGB)).multi_face_landmarks[0].landmark
    xs, ys = np.array([p.x * w for p in lm]), np.array([p.y * h for p in lm])
    cw = (xs.max() - xs.min()) / (MAX_FACE_WIDTH_RATIO + 0.1)        # wajah ±75% lebar setelah diperbesar
    ch = cw * h / w
    x0, y0 = int(max(0, (xs.min() + xs.max() - cw) / 2)), int(max(0, (ys.min() + ys.max() - ch) / 2))

    def zoom(img):
        return cv2.resize(img[y0:y0 + int(ch), x0:x0 + int(cw)], (w, h))

    det = detector_cls(static_image_mode=True)
    for img in imgs[:100]:                                         # kalibrasi + buffer penuh
        det.process_frame(img, draw_mesh=False)
    base, level = det.baseline.value, det.level
    states = [det.process_frame(zoom(img), draw_mesh=False)[1].run_state for img in imgs[100:110]]
    assert states.count("TOO_CLOSE") >= 8
    assert det.baseline.value == base and det.level == level and len(det.feature_buf) == 0
    _, res = det.process_frame(imgs[110], draw_mesh=False)       # kembali normal → buffer diisi ulang
    assert res.run_state in ("MULAI", "PROSES")
