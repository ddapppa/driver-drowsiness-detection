# ============================================================
#  inference.py  —  Pipeline real-time aplikasi (v5, 8 Okt 2026)
#  Sistem deteksi kantuk: Swin Transformer + LSTM + Fuzzy Mamdani
# ============================================================
# Alur per frame (SAMA PERSIS dengan notebook 11, Rencana Bagian 8.6 dan 9):
#   frame BGR → grayscale → MediaPipe FaceMesh → EAR 16 titik kiri/kanan
#     → crop mata persegi 12% → resize 224 LANCZOS → JPEG kualitas 95 (seperti crop training)
#     → Swin (bobot MRL seed 0, dibekukan) → fitur 512 per mata → rata-rata kedua mata
#     → buffer 30 frame → Swin-LSTM Eksperimen B seed 42 → probabilitas kantuk
#     → input fuzzy 1 = rata-rata 30 probabilitas terakhir (1 detik)
#     → input fuzzy 2 = rata-rata EAR dua mata 30 frame ÷ EAR baseline (EARBaseline 90 frame)
#     → MamdaniDrowsinessFIS (models/fuzzy/fuzzy_params.json) → skor 0–100 + NORMAL/WARNING/DANGER
#     → rule base aplikasi: aturan RENDAH + TERTUTUP diubah WARNING → NORMAL (memicingkan mata saja tidak memicu alarm)
#     → penahanan alarm: alarm baru menyala jika WARNING/DANGER bertahan N frame berturut-turut
#     → sensitivitas alarm (pilihan di aplikasi): Tinggi / Sedang (default) / Rendah, dipilih dari data val (notebook 12)
#       (keputusan 8 Okt dari data val; level fuzzy asli tetap tersedia di DetectionResult.fuzzy_level)
#
# Semua model, preprocessing, dan fuzzy diambil dari src/drowsiness/ (sama dengan notebook).
# Versi lama (v4: SWIN_LSTM_EXP_K, ambang 23/30, gate EAR, rapid-clear) ada di riwayat Git.
# ============================================================
from __future__ import annotations

import io
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

# Paket drowsiness (src/) terpasang editable; cadangan jika belum terpasang
try:
    import drowsiness  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drowsiness.config import MODELS_DIR
from drowsiness.fuzzy import RULES, EARBaseline, FuzzyParams, MamdaniDrowsinessFIS
from drowsiness.models import DROWSY_INDEX, extract_features, load_backbone, load_lstm
from drowsiness.preprocessing import (LEFT_EYE_IDX, RIGHT_EYE_IDX, compute_ear, create_face_mesh,
                                      crop_eye, normalize_eye, to_gray_3ch)

# ============================================================
#  DEVICE — presisi sama dengan notebook (temuan 27: TF32 mati, tanpa AMP)
# ============================================================
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = DEVICE.type == "cuda"
torch.backends.cudnn.benchmark        = False
torch.backends.cudnn.allow_tf32       = False
torch.backends.cuda.matmul.allow_tf32 = False

if USE_CUDA:
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)} | presisi fp32 (sama dengan notebook)")
else:
    print("[WARNING] CUDA tidak tersedia, inferensi berjalan di CPU — akan lebih lambat.")

# ============================================================
#  PATH MODEL (folder models/ proyek, bukan streamlit_app/models/)
# ============================================================
BACKBONE_NAME = "swin"                                    # seed MRL terpilih otomatis (seed 0)
LSTM_PATH  = Path(os.getenv("LSTM_MODEL_PATH", MODELS_DIR / "lstm" / "B" / "SWIN" / "seed_42" / "SWIN_LSTM.pth"))
FUZZY_PATH = Path(os.getenv("FUZZY_PARAMS_PATH", MODELS_DIR / "fuzzy" / "fuzzy_params.json"))          # kalibrasi notebook 11
FUZZY_APP_PATH = Path(os.getenv("FUZZY_APP_PARAMS_PATH", MODELS_DIR / "fuzzy" / "fuzzy_params_app.json"))  # penyetelan notebook 12

# ============================================================
#  KONSTANTA (sama dengan notebook 11)
# ============================================================
SEQ_LEN          = 30            # frame per sekuens LSTM (1 detik @ 30 FPS)
SMOOTH           = 30            # input 1 fuzzy: rata-rata 30 probabilitas terakhir
# Waktu dalam DETIK (10 Okt): rata-rata probabilitas/EAR, penahanan alarm, dan batas wajah hilang dihitung dari
# cap waktu frame, bukan jumlah frame, sehingga tetap "1 detik" walaupun kamera hanya 15–20 FPS (uji webcam
# pengguna: kamera laptop 20 FPS → 30 frame = 1,7 detik, alarm terlambat). Tanpa cap waktu (putar ulang video
# notebook 11/12, tes) setiap frame dianggap 1/30 detik → hasil identik dengan versi per frame.
# Jendela LSTM tetap 30 frame (model dilatih dengan sekuens 30 frame).
NOMINAL_FPS      = 30.0
WINDOW_S         = SMOOTH / NOMINAL_FPS          # 1 detik
BASELINE_FRAMES  = 90            # EARBaseline: median 90 frame berwajah pertama (±3 detik)
BASELINE_VALID   = (0.08, 0.40)  # baseline di luar rentang ini → kalibrasi diulang
JPEG_QUALITY     = 95            # crop training disimpan JPEG kualitas 95 (notebook 06)
FACE_LOSS_DOWNGRADE_FRAMES = 60  # wajah hilang > ±2 detik saat DANGER → turun ke WARNING (temuan 10)
# Dikembalikan dari aplikasi lama (10 Okt; terlupa saat penulisan ulang v5):
MAX_FACE_WIDTH_RATIO  = 0.65     # lebar wajah / lebar frame > 0,65 → TERLALU DEKAT (di luar data latih; maks val/test 0,33)
VRAM_CLEANUP_INTERVAL = 500      # kosongkan cache memori GPU setiap 500 inferensi (cegah fragmentasi di sesi panjang)
# Sensitivitas alarm (penyetelan notebook 12 bagian 5b, data val 104; angka = alarm palsu per menit val):
#   Tinggi : parameter fuzzy notebook 11, tahan 15 frame (0,5 dtk)                     → 6,8/menit, alarm maks 1,5 dtk
#   Sedang : batas prob 0,65/0,85 dan EAR 0,75/0,85 (lebih ketat), tahan 30 frame (1 dtk) → 2,4/menit, alarm maks 3,7 dtk
#            (10 Okt, uji webcam pengguna: tahan 15 frame terasa sama dengan Tinggi, Rendah terlalu lambat;
#             versi 8 Okt = tahan 15 frame → 4,4/menit, alarm maks 1,6 dtk)
#   Rendah : parameter fuzzy notebook 11, tahan 45 frame (1,5 dtk)                      → 1,0/menit, alarm maks 4,2 dtk
SENSITIVITY_PRESETS = {
    "Tinggi": {"params": "nb11", "hold": 15},
    "Sedang": {"params": "app",  "hold": 30},
    "Rendah": {"params": "nb11", "hold": 45},
}
DEFAULT_SENSITIVITY = os.getenv("ALARM_SENSITIVITY", "Sedang")
ALARM_HOLD_FRAMES = SENSITIVITY_PRESETS[DEFAULT_SENSITIVITY]["hold"]   # penahanan alarm default

# Rule base aplikasi (keputusan 8 Okt, dari data val): sama dengan Rencana 8.3 kecuali RENDAH + TERTUTUP → NORMAL,
# agar memicingkan mata tanpa tanda kantuk dari model tidak memicu alarm. notebook 11 memakai 9 aturan asli.
APP_RULES = {**RULES, ("RENDAH", "TERTUTUP"): "NORMAL"}

ALERT_LEVELS = ("NORMAL", "WARNING", "DANGER")
CLASS_NAMES  = {0: "Drowsy", 1: "Not Drowsy"}

_MODEL_CACHE: dict = {}          # model dimuat sekali per proses (kamera dinyalakan ulang lebih cepat)


def _load_models():
    if not _MODEL_CACHE:
        for path in (LSTM_PATH, FUZZY_PATH, FUZZY_APP_PATH):
            if not path.exists():
                raise FileNotFoundError(f"File model tidak ditemukan: {path}")
        print("[INFO] Memuat Swin (MRL) …")
        _MODEL_CACHE["backbone"] = load_backbone(BACKBONE_NAME, device=DEVICE)
        print(f"[INFO] Memuat LSTM: {LSTM_PATH}")
        _MODEL_CACHE["lstm"] = load_lstm(LSTM_PATH, device=DEVICE)
        _MODEL_CACHE["fuzzy_params"] = FuzzyParams.from_json(FUZZY_PATH)
        _MODEL_CACHE["fuzzy_params_app"] = FuzzyParams.from_json(FUZZY_APP_PATH)
        info = _MODEL_CACHE["lstm"].info
        print(f"[INFO] LSTM {info.get('backbone')} Eksperimen {info.get('experiment')} seed {info.get('seed')} | "
              f"fuzzy EAR {_MODEL_CACHE['fuzzy_params'].ear_mode}")
    return _MODEL_CACHE["backbone"], _MODEL_CACHE["lstm"], _MODEL_CACHE["fuzzy_params"]


def preset_params(name: str):
    """(FuzzyParams, penahanan frame) untuk satu pilihan sensitivitas."""
    _load_models()
    p = SENSITIVITY_PRESETS[name]
    key = "fuzzy_params_app" if p["params"] == "app" else "fuzzy_params"
    return _MODEL_CACHE[key], p["hold"]


# ============================================================
#  HASIL PER FRAME
# ============================================================
@dataclass
class DetectionResult:
    face_count:     int
    pred_class:     Optional[int]   # prediksi LSTM (ambang 0,5 pada rata-rata 1 detik), hanya informasi
    pred_label:     str
    confidence:     float
    status_level:   str             # NORMAL / WARNING / DANGER yang ditampilkan + memicu alarm (setelah penahanan)
    run_state:      str             # KALIBRASI / MULAI / PROSES / MATI
    min_ear:        float           # EAR rata-rata dua mata, 1 detik (nama lama dipertahankan untuk app.py)
    prob_drowsy:    float           # probabilitas kantuk rata-rata 1 detik (input 1 fuzzy)
    processing_fps: float
    buffer_fill:    int             # 0–30
    infer_ms:       float
    alert_score:    float = 0.0     # skor kewaspadaan fuzzy 0–100
    ear_relative:   float = float("nan")   # input 2 fuzzy
    ear_baseline:   float = float("nan")
    calib_progress: float = 0.0     # 0–1 selama kalibrasi
    p_raw:          float = float("nan")   # probabilitas window terakhir (notebook 12)
    ear_frame:      float = float("nan")   # EAR dua mata frame ini
    ear_min_frame:  float = float("nan")   # EAR mata yang lebih tertutup frame ini (simulasi sistem ambang lama, notebook 12)
    decision:       bool = False    # True jika fuzzy dievaluasi pada frame ini
    fuzzy_level:    str = "NORMAL"  # level fuzzy asli frame ini (sebelum penahanan alarm)


# ============================================================
#  UTILITAS
# ============================================================
def _jpeg_roundtrip(rgb: np.ndarray) -> np.ndarray:
    """Tiru crop training: disimpan JPEG kualitas 95 lalu dibaca lagi (notebook 06 → 07_B)."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=JPEG_QUALITY)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def _draw_text_bg(img, text, org, fg=(255, 255, 255), bg=(20, 35, 60), scale=0.55, thick=2):
    x, y = org
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 10, y + bl - 2), bg, -1)
    cv2.putText(img, text, (x + 5, y - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)


# ============================================================
#  DETEKTOR
# ============================================================
class DrowsinessDetector:
    """
    Pipeline real-time Swin-LSTM + fuzzy Mamdani.

    static_image_mode : False untuk webcam/video (MediaPipe tracking); True meniru notebook 06
                        (dipakai untuk uji kesetaraan dengan notebook 11).
    """

    def __init__(self, static_image_mode: bool = False, sensitivity: str = DEFAULT_SENSITIVITY):
        self.device = DEVICE
        self.backbone, self.lstm, self.fuzzy_params = _load_models()
        self.set_sensitivity(sensitivity)
        self.static_image_mode = static_image_mode
        self.face_mesh = create_face_mesh(static_image_mode=static_image_mode)

        import mediapipe as mp
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._mp_mesh = mp.solutions.face_mesh

        self.baseline = EARBaseline(BASELINE_FRAMES)
        self.feature_buf: deque = deque(maxlen=SEQ_LEN)
        self.prob_buf: deque = deque()             # (waktu, probabilitas) 1 detik terakhir
        self.ear_buf: deque = deque()              # (waktu, EAR) 1 detik terakhir
        self._t = -1.0 / NOMINAL_FPS               # cap waktu frame terakhir (detik)
        self._recalib_requested = False
        self._infer_count = 0
        self._reset_state()

    # ── State ────────────────────────────────────────────────
    def _reset_state(self):
        self.level = "NORMAL"           # level fuzzy terakhir
        self.alarm_level = "NORMAL"     # level yang ditampilkan/memicu alarm (setelah penahanan)
        self._alarm_on = False
        self._alarm_run = 0             # jumlah keputusan berturut-turut dengan level fuzzy ≥ WARNING
        self._alarm_run_t0 = None       # waktu keputusan pertama dalam rangkaian ≥ WARNING
        self._lost_t0 = None            # waktu frame pertama tanpa wajah/crop
        self.score = 0.0
        self.p_smooth = 0.0
        self.ear_smooth = float("nan")
        self.p_raw = float("nan")
        self._lost_frames = 0
        self.reset_sequence()

    def reset_sequence(self):
        """Putus segmen (sama dengan notebook 08/11): buffer fitur, probabilitas, dan EAR dikosongkan.
        Level terakhir dan EAR baseline TIDAK direset."""
        self.feature_buf.clear()
        self.prob_buf.clear()
        self.ear_buf.clear()

    def reset(self):
        """Reset penuh (tombol Reset Camera): termasuk kalibrasi EAR baseline."""
        self.baseline.reset()
        self._reset_state()
        if USE_CUDA:
            torch.cuda.empty_cache()

    def set_sensitivity(self, name: str):
        """Ganti sensitivitas alarm (Tinggi/Sedang/Rendah); aman dipanggil dari thread UI."""
        params, hold = preset_params(name)
        self.fuzzy_params = params
        self.fis = MamdaniDrowsinessFIS(params, rules=APP_RULES)
        self.alarm_hold = hold
        self.sensitivity = name

    def load_custom_lstm(self, pth_path, npz_path=None) -> dict:
        """Ganti LSTM dengan model hasil halaman Pelatihan (format save_lstm, strict=True).
        npz_path diabaikan: mean/std normalisasi sudah tersimpan di dalam model. Swin dan fuzzy tetap sama."""
        model = load_lstm(pth_path, device=self.device)
        self.lstm = model
        self.reset_sequence()
        return model.info

    def use_default_lstm(self):
        """Kembali ke LSTM skripsi (SWIN_LSTM.pth)."""
        self.lstm = _MODEL_CACHE["lstm"]
        self.reset_sequence()

    @property
    def alarm_hold_s(self) -> float:
        """Penahanan alarm dalam detik: alarm_hold keputusan pada 30 FPS (15 → 0,47 dtk; 30 → 0,97 dtk)."""
        return (self.alarm_hold - 1) / NOMINAL_FPS

    def _update_alarm(self, fuzzy_level: str) -> str:
        """Penahanan alarm: mulai menyala jika level fuzzy ≥ WARNING bertahan alarm_hold_s detik berturut-turut
        (pada 30 FPS = alarm_hold keputusan, sama dengan versi per frame); selama menyala, level mengikuti fuzzy
        langsung; padam saat fuzzy kembali NORMAL."""
        if fuzzy_level == "NORMAL":
            self._alarm_run, self._alarm_on, self._alarm_run_t0 = 0, False, None
        else:
            self._alarm_run += 1
            if self._alarm_run_t0 is None:
                self._alarm_run_t0 = self._t
            if self._t - self._alarm_run_t0 >= self.alarm_hold_s - 1e-6:
                self._alarm_on = True
        self.alarm_level = fuzzy_level if self._alarm_on else "NORMAL"
        return self.alarm_level

    def _window(self, buf: deque) -> np.ndarray:
        """Buang isi buffer yang lebih tua dari 1 detik; kembalikan nilainya (pada 30 FPS = 30 nilai terakhir)."""
        while buf and self._t - buf[0][0] > WINDOW_S - 1 / NOMINAL_FPS + 1e-6:
            buf.popleft()
        return np.array([v for _, v in buf], dtype=float)

    def request_recalibration(self):
        """Dipanggil dari thread UI; dijalankan di frame berikutnya (aman antar thread)."""
        self._recalib_requested = True

    # ── Satu frame ───────────────────────────────────────────
    @torch.no_grad()
    def process_frame(self, frame_bgr: np.ndarray, draw_mesh: bool = True,
                      flip_frame: bool = False, mirror_display: bool = False,
                      timestamp: Optional[float] = None) -> Tuple[np.ndarray, DetectionResult]:
        """flip_frame membalik INPUT model (biarkan False agar sama dengan training);
        mirror_display hanya membalik gambar yang DITAMPILKAN (efek cermin), tulisan overlay tetap terbaca.
        timestamp: cap waktu frame dalam detik (webcam); None = frame berikutnya 1/30 detik setelah sebelumnya."""
        t_start = time.perf_counter()
        self._t = self._t + 1.0 / NOMINAL_FPS if timestamp is None else float(timestamp)
        if flip_frame:
            frame_bgr = cv2.flip(frame_bgr, 1)
        if self._recalib_requested:
            self._recalib_requested = False
            self.baseline.reset()
            self.level, self.score = "NORMAL", 0.0
            self._update_alarm("NORMAL")

        h, w = frame_bgr.shape[:2]
        gray = to_gray_3ch(frame_bgr)
        mp_res = self.face_mesh.process(cv2.cvtColor(gray, cv2.COLOR_BGR2RGB))

        face_lm, crops, ear_frame, ear_min_frame = None, [], float("nan"), float("nan")
        too_close = False
        if mp_res.multi_face_landmarks:
            face_lm = mp_res.multi_face_landmarks[0]
            points = np.array([[p.x * w, p.y * h] for p in face_lm.landmark], dtype=np.float32)
            ears = [e for e in (compute_ear(points, LEFT_EYE_IDX), compute_ear(points, RIGHT_EYE_IDX)) if np.isfinite(e)]
            ear_frame = float(np.mean(ears)) if ears else float("nan")
            ear_min_frame = float(min(ears)) if ears else float("nan")
            # Wajah terlalu dekat = di luar data latih → model dan kalibrasi tidak dijalankan (seperti wajah hilang)
            too_close = (points[:, 0].max() - points[:, 0].min()) / max(w, 1) > MAX_FACE_WIDTH_RATIO
            if not too_close:
                self.baseline.update(ear_frame)           # EARBaseline mengabaikan NaN
                for idx in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
                    c = crop_eye(gray, points, idx)
                    if c is not None:
                        crops.append(_jpeg_roundtrip(c))

        # Baseline tidak wajar → kalibrasi ulang
        if self.baseline.is_ready and not (BASELINE_VALID[0] <= self.baseline.value <= BASELINE_VALID[1]):
            print(f"[WARNING] EAR baseline {self.baseline.value:.3f} di luar {BASELINE_VALID}; kalibrasi diulang")
            self.baseline.reset()

        decision = False
        if not crops:
            # Frame tidak valid (tanpa wajah / crop gagal) → segmen putus, level ditahan
            self.reset_sequence()
            self._lost_frames += 1
            self._alarm_run, self._alarm_run_t0 = 0, None
            if self._lost_t0 is None:
                self._lost_t0 = self._t
            lost_s = self._t - self._lost_t0      # FACE_LOSS_DOWNGRADE_FRAMES pada 30 FPS (±2 detik)
            if lost_s >= (FACE_LOSS_DOWNGRADE_FRAMES - 1) / NOMINAL_FPS - 1e-6 and self.level == "DANGER":
                self.level = "WARNING"
                if self._alarm_on:
                    self.alarm_level = "WARNING"
            run_state = "TOO_CLOSE" if too_close else "MATI"
        else:
            self._lost_frames, self._lost_t0 = 0, None
            batch = torch.from_numpy(np.stack([normalize_eye(c) for c in crops])).to(self.device)
            feat = extract_features(self.backbone, batch).float().mean(dim=0)     # rata-rata mata tersedia
            self._infer_count += 1
            if self._infer_count % VRAM_CLEANUP_INTERVAL == 0:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                elif self.device.type == "mps":
                    torch.mps.empty_cache()
            self.feature_buf.append(feat)
            self.ear_buf.append((self._t, ear_frame))
            ear_vals = self._window(self.ear_buf)

            if len(self.feature_buf) == SEQ_LEN:
                seq = torch.stack(list(self.feature_buf), dim=0).unsqueeze(0)
                self.p_raw = float(self.lstm.predict_proba(seq)[0])
                self.prob_buf.append((self._t, self.p_raw))
                self.p_smooth = float(np.mean(self._window(self.prob_buf)))
                self.ear_smooth = float(np.nanmean(ear_vals)) if np.isfinite(ear_vals).any() else float("nan")

            if not self.baseline.is_ready:
                run_state = "KALIBRASI"
                self.level, self.score = "NORMAL", 0.0
                self._update_alarm("NORMAL")
            elif len(self.feature_buf) < SEQ_LEN or not np.isfinite(self.ear_smooth):
                run_state = "MULAI"                     # buffer belum penuh, level ditahan
            else:
                run_state = "PROSES"
                base = self.baseline.value if self.fuzzy_params.ear_mode == "relative" else None
                res = self.fis.evaluate(self.p_smooth, self.ear_smooth, ear_baseline=base)
                self.level, self.score = res.label, res.score
                self._update_alarm(self.level)
                decision = True

        if draw_mesh and face_lm is not None:
            self._mp_drawing.draw_landmarks(
                image=frame_bgr, landmark_list=face_lm, connections=self._mp_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=self._mp_styles.get_default_face_mesh_tesselation_style())

        ear_rel = (self.ear_smooth / self.baseline.value
                   if self.baseline.is_ready and np.isfinite(self.ear_smooth) else float("nan"))
        calib = 1.0 if self.baseline.is_ready else len(self.baseline._values) / BASELINE_FRAMES
        pred_class = (DROWSY_INDEX if self.p_smooth >= 0.5 else 1 - DROWSY_INDEX) if self.prob_buf else None

        if mirror_display:
            frame_bgr = cv2.flip(frame_bgr, 1)        # hanya tampilan; deteksi di atas memakai frame asli

        # ── Overlay (warna BGR) ──────────────────────────────
        color = {"NORMAL": (94, 197, 34), "WARNING": (36, 191, 251), "DANGER": (68, 68, 239)}[self.alarm_level]
        _draw_text_bg(frame_bgr, f"Status : {run_state}", (10, 28), bg=(60, 30, 15))
        if run_state == "KALIBRASI":
            _draw_text_bg(frame_bgr, f"Kalibrasi EAR {calib * 100:.0f}% - lihat ke depan", (10, 58), bg=(120, 80, 20))
        else:
            waiting = self.alarm_level == "NORMAL" and self.level != "NORMAL" and run_state == "PROSES"
            held = self._t - self._alarm_run_t0 if self._alarm_run_t0 is not None else 0.0
            label = f"{self.level} menunggu {held:.1f}/{self.alarm_hold_s:.1f} dtk" if waiting else self.alarm_level
            _draw_text_bg(frame_bgr, f"Alert  : {label} ({self.score:.0f})", (10, 58), fg=color, bg=(60, 30, 15))
        pred_txt = f" (pred: {CLASS_NAMES[pred_class]})" if pred_class is not None else ""
        _draw_text_bg(frame_bgr, f"Prob   : {self.p_smooth * 100:.1f}%{pred_txt}", (10, 88), bg=(60, 30, 15))
        _draw_text_bg(frame_bgr, f"EAR rel: {ear_rel:.2f}" if np.isfinite(ear_rel) else "EAR rel: -", (10, 118), bg=(60, 30, 15))
        _draw_text_bg(frame_bgr, f"Buffer : {len(self.feature_buf)}/{SEQ_LEN}", (10, 148), bg=(60, 30, 15))
        if too_close:
            _draw_text_bg(frame_bgr, "TERLALU DEKAT - mundur dari kamera", (10, 178), bg=(0, 100, 200))

        elapsed = (time.perf_counter() - t_start) * 1000.0
        result = DetectionResult(
            face_count=int(face_lm is not None),
            pred_class=pred_class,
            pred_label=CLASS_NAMES.get(pred_class, "-") if pred_class is not None else "-",
            confidence=(self.p_smooth if pred_class == DROWSY_INDEX else 1 - self.p_smooth) if pred_class is not None else 0.0,
            status_level=self.alarm_level,
            run_state=run_state,
            min_ear=self.ear_smooth if np.isfinite(self.ear_smooth) else 0.0,
            prob_drowsy=self.p_smooth,
            processing_fps=1000.0 / max(elapsed, 1e-6),
            buffer_fill=len(self.feature_buf),
            infer_ms=elapsed,
            alert_score=self.score,
            ear_relative=ear_rel,
            ear_baseline=self.baseline.value if self.baseline.is_ready else float("nan"),
            calib_progress=calib,
            p_raw=self.p_raw if crops and len(self.feature_buf) == SEQ_LEN else float("nan"),
            ear_frame=ear_frame,
            ear_min_frame=ear_min_frame,
            decision=decision,
            fuzzy_level=self.level,
        )
        return frame_bgr, result
