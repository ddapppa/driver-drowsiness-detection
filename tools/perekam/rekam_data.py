# ============================================================
#  rekam_data.py  —  Program Perekam Data Kantuk (format NTHU-DDD)
# ============================================================
# Mengikuti panduan: docs/Panduan_Perekaman_Data.md
#
# CARA PAKAI:
#   python tools/perekam/rekam_data.py --subjek 101
#   python tools/perekam/rekam_data.py --subjek 102 --kamera 1
#
# TOMBOL (di jendela program):
#   Menu      : 1-4 pilih skenario | K ganti kacamata | L latihan 20 detik
#               SPASI mulai rekam  | F paksa mulai    | Q keluar
#   Merekam   : ESC batalkan video ini
#   Ringkasan : Y terima | U rekam ulang | P paksa terima (jika QC gagal)
#
# HASIL (default: data/raw/self_recorded/):
#   raw_video/{subjek}_{kacamata}_{skenario}.avi   video berwarna 640x480 (uji real-time)
#   labels/{subjek}_{kacamata}_{skenario}.csv      label per frame
#   frames/{drowsy|notdrowsy}/{subjek}_{kacamata}_{skenario}_{frame}_{label}.jpg
#                                                  grayscale 640x480, sama dengan NTHU
#   sessions/{subjek}_session.json                 catatan sesi + hasil QC
#
# ALUR:
#   CameraThread membaca kamera terus-menerus → crop 4:3 → resize 640x480.
#   Saat merekam, setiap frame langsung ditulis ke video + diberi label
#   berdasarkan waktu tangkap (bukan kecepatan tampilan), sehingga tidak
#   ada frame yang hilang walaupun jendela tampilan melambat.
#   Setelah video selesai, video dibaca ulang untuk QC (MediaPipe) dan
#   frame grayscale diekspor ke folder frames/.
# ============================================================

import argparse
import csv
import json
import re
import shutil
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    print("[ERROR] MediaPipe tidak ditemukan. Jalankan: pip install mediapipe")
    sys.exit(1)

try:
    import winsound
except ImportError:
    winsound = None


# ============================================================
#  KONSTANTA
# ============================================================
PROJECT_ROOT   = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "self_recorded"

FRAME_W, FRAME_H = 640, 480        # sama dengan NTHU
FPS_TARGET       = 30
FPS_MIN, FPS_MAX = 29.0, 31.0
FACE_RATE_MIN    = 0.95            # wajah terdeteksi minimal 95% frame
TRANSITION_S     = 0.5             # frame setelah label berganti → tidak diekspor
COUNTDOWN_S      = 3               # hitung mundur sebelum rekaman (tidak direkam)
NEXT_PREVIEW_S   = 3               # aba-aba "Berikutnya" sebelum instruksi berganti
JPEG_QUALITY     = 95
MIN_FREE_MB      = 500

# Kotak panduan wajah — diukur dari 300 frame NTHU dengan MediaPipe:
#   lebar wajah/lebar frame p5–p95 = 0.26–0.34 (median 0.30)
#   tinggi wajah/tinggi frame median 0.48
#   pusat wajah median (x=0.53, y=0.55), kecerahan wajah p5–p95 = 75–122
GUIDE_CX, GUIDE_CY = 0.53, 0.55
GUIDE_W,  GUIDE_H  = 0.30, 0.48
FACE_W_MIN, FACE_W_MAX = 0.24, 0.38
FACE_CX_RANGE = (0.40, 0.66)
FACE_CY_RANGE = (0.42, 0.68)
BRIGHT_RANGE  = (70, 170)          # webcam berwarna cenderung lebih terang dari IR

LABELS = ("drowsy", "notdrowsy")
GLASSES_CONDITIONS = ("noglasses", "glasses")
SCENARIO_ORDER = (                 # dari yang ringan ke yang berat (Panduan 8.5)
    "nonsleepyCombination",
    "yawning",
    "slowBlinkWithNodding",
    "sleepyCombination",
)


# ============================================================
#  NASKAH SKENARIO (Panduan Bagian 8)
# ============================================================
@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    label: str
    eyes_closed: bool = False


SCRIPTS = {
    "nonsleepyCombination": [
        Segment(0,  10, "Lihat ke depan, kedip seperti biasa",                 "notdrowsy"),
        Segment(10, 18, "Menoleh pelan ke kiri dan kanan (cek spion)",          "notdrowsy"),
        Segment(18, 28, "Berbicara, seperti mengobrol dengan penumpang",       "notdrowsy"),
        Segment(28, 36, "Tersenyum dan tertawa kecil",                         "notdrowsy"),
        Segment(36, 45, "Lihat ke depan, kedip seperti biasa",                 "notdrowsy"),
    ],
    "sleepyCombination": [
        Segment(0,  5,  "Lihat ke depan, normal",                              "notdrowsy"),
        Segment(5,  17, "Mata sayu, kedip pelan",                              "drowsy"),
        Segment(17, 22, "Tutup mata, tahan (tunggu 2 bip)",                    "drowsy", True),
        Segment(22, 33, "Mata berat, kepala perlahan turun",                   "drowsy"),
        Segment(33, 38, "Tutup mata, tahan (tunggu 2 bip)",                    "drowsy", True),
        Segment(38, 45, "Kedip lambat, mata sayu",                             "drowsy"),
    ],
    "slowBlinkWithNodding": [
        Segment(0,  6,  "Lihat ke depan, normal",                              "notdrowsy"),
        Segment(6,  20, "Kedip sangat lambat sambil kepala mengangguk pelan",  "drowsy"),
        Segment(20, 26, "Tersadar, duduk tegak, lihat ke depan",               "notdrowsy"),
        Segment(26, 45, "Kedip sangat lambat sambil kepala mengangguk pelan",  "drowsy"),
    ],
    "yawning": [
        Segment(0,  6,  "Lihat ke depan, normal",                              "notdrowsy"),
        Segment(6,  18, "Menguap dua kali, mata ikut menyipit",                "drowsy"),
        Segment(18, 25, "Kembali normal, lihat ke depan",                      "notdrowsy"),
        Segment(25, 45, "Menguap berulang, mata sayu di antara kuapan",        "drowsy"),
    ],
}

PRACTICE_SCRIPT = [
    Segment(0,  5,  "LATIHAN: Lihat ke depan, normal",                         "notdrowsy"),
    Segment(5,  10, "LATIHAN: Mata sayu, kedip pelan",                         "drowsy"),
    Segment(10, 14, "LATIHAN: Tutup mata, tahan (tunggu 2 bip)",               "drowsy", True),
    Segment(14, 20, "LATIHAN: Kembali normal, lihat ke depan",                 "notdrowsy"),
]


def segment_at(script, elapsed):
    for i, seg in enumerate(script):
        if seg.start <= elapsed < seg.end:
            return i
    return len(script) - 1


def label_change_times(script):
    return [seg.start for i, seg in enumerate(script)
            if i > 0 and seg.label != script[i - 1].label]


def beep_count_for(script, idx):
    """1 bip = instruksi baru; 2 bip = buka mata / kembali normal (Panduan 7)."""
    if idx == 0:
        return 1
    prev, cur = script[idx - 1], script[idx]
    if prev.eyes_closed or (prev.label == "drowsy" and cur.label == "notdrowsy"):
        return 2
    return 1


def drowsy_target_pct(script):
    total = script[-1].end
    drowsy = sum(s.end - s.start for s in script if s.label == "drowsy")
    return 100.0 * drowsy / total


# ============================================================
#  BUNYI BIP
# ============================================================
def _beep_worker(n):
    for _ in range(n):
        if winsound is not None:
            winsound.Beep(1000, 180)
        else:
            print("\a", end="", flush=True)
            time.sleep(0.18)
        time.sleep(0.12)


def beep(n):
    threading.Thread(target=_beep_worker, args=(n,), daemon=True).start()


# ============================================================
#  KAMERA (thread terpisah agar FPS rekaman stabil)
# ============================================================
def to_nthu_frame(frame):
    """Crop tengah ke rasio 4:3, lalu resize ke 640x480 (rasio NTHU)."""
    h, w = frame.shape[:2]
    target_ratio = FRAME_W / FRAME_H
    if w / h > target_ratio:
        new_w = int(round(h * target_ratio))
        x0 = (w - new_w) // 2
        frame = frame[:, x0:x0 + new_w]
    elif w / h < target_ratio:
        new_h = int(round(w / target_ratio))
        y0 = (h - new_h) // 2
        frame = frame[y0:y0 + new_h, :]
    if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
        frame = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    return frame


class CameraThread(threading.Thread):
    def __init__(self, index, req_w, req_h, backend):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"Kamera index {index} tidak bisa dibuka.")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
        self.cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)
        self.native_size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

        self._lock     = threading.Lock()
        self._latest   = None
        self._latest_t = 0.0
        self._times    = deque(maxlen=90)
        self._recorder = None
        self.running   = True

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            t = time.perf_counter()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            frame = to_nthu_frame(frame)
            with self._lock:
                self._latest, self._latest_t = frame, t
                self._times.append(t)
                rec = self._recorder
            if rec is not None:
                rec.add(frame, t)
        self.cap.release()

    def latest(self):
        with self._lock:
            return self._latest, self._latest_t

    def fps(self):
        with self._lock:
            if len(self._times) < 10:
                return 0.0
            span = self._times[-1] - self._times[0]
            return (len(self._times) - 1) / span if span > 0 else 0.0

    def attach(self, recorder):
        with self._lock:
            self._recorder = recorder

    def detach(self):
        with self._lock:
            self._recorder = None

    def stop(self):
        self.running = False


# ============================================================
#  PEREKAM SATU VIDEO
# ============================================================
class Recorder:
    """Menerima frame dari CameraThread, menulis video, dan memberi label per frame."""

    def __init__(self, video_path, script, t0):
        self.script   = script
        self.duration = script[-1].end
        self.t0       = t0
        self.changes  = label_change_times(script)
        self.rows     = []
        self.done     = threading.Event()
        self._lock    = threading.Lock()
        self.video_path = video_path
        self._writer = None
        if video_path is not None:
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            self._writer = cv2.VideoWriter(str(video_path), fourcc, FPS_TARGET, (FRAME_W, FRAME_H))
            if not self._writer.isOpened():
                raise RuntimeError(f"Gagal membuat file video: {video_path}")

    def add(self, frame, t):
        with self._lock:
            if self.done.is_set():
                return
            elapsed = t - self.t0
            if elapsed < 0:
                return                          # masih hitung mundur
            if elapsed >= self.duration:
                self._finish_locked()
                return
            idx = segment_at(self.script, elapsed)
            seg = self.script[idx]
            transisi = any(0 <= elapsed - c < TRANSITION_S for c in self.changes)
            if self._writer is not None:
                self._writer.write(frame)
            self.rows.append({
                "frame_num": len(self.rows),
                "waktu_s":   round(elapsed, 4),
                "t_abs":     t,
                "segmen":    idx,
                "instruksi": seg.text,
                "label":     seg.label,
                "transisi":  int(transisi),
            })

    def _finish_locked(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self.done.set()

    def finish(self):
        with self._lock:
            self._finish_locked()

    def cancel(self):
        self.finish()
        if self.video_path is not None and Path(self.video_path).exists():
            Path(self.video_path).unlink()


# ============================================================
#  PATH OUTPUT & SESI
# ============================================================
class OutputPaths:
    def __init__(self, root):
        self.root     = Path(root)
        self.raw      = self.root / "raw_video"
        self.labels   = self.root / "labels"
        self.frames   = self.root / "frames"
        self.sessions = self.root / "sessions"
        for d in (self.raw, self.labels, self.sessions,
                  self.frames / "drowsy", self.frames / "notdrowsy"):
            d.mkdir(parents=True, exist_ok=True)

    def video(self, subj, gl, sc):
        return self.raw / f"{subj}_{gl}_{sc}.avi"

    def label_csv(self, subj, gl, sc):
        return self.labels / f"{subj}_{gl}_{sc}.csv"

    def frame(self, subj, gl, sc, n, label):
        return self.frames / label / f"{subj}_{gl}_{sc}_{n}_{label}.jpg"

    def session(self, subj):
        return self.sessions / f"{subj}_session.json"

    def delete_video(self, subj, gl, sc):
        for p in (self.video(subj, gl, sc), self.label_csv(subj, gl, sc)):
            if p.exists():
                p.unlink()
        for label in LABELS:
            for f in (self.frames / label).glob(f"{subj}_{gl}_{sc}_*.jpg"):
                f.unlink()


class Session:
    def __init__(self, path, subj, camera_info):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {"subjek": subj, "dibuat": _now(), "video": {}}
        self.data["kamera_terakhir"] = camera_info

    def status(self, gl, sc):
        return self.data["video"].get(f"{gl}_{sc}", {}).get("status")

    def set_video(self, gl, sc, summary, status):
        entry = dict(summary)
        entry.update({"status": status, "waktu": _now()})
        self.data["video"][f"{gl}_{sc}"] = entry
        self.save()

    def save(self):
        self.data["diperbarui"] = _now()
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")


def _now():
    return datetime.now().isoformat(timespec="seconds")


def is_accepted(status):
    return status in ("diterima", "diterima_paksa")


# ============================================================
#  PEMERIKSAAN WAJAH (preview menu)
# ============================================================
class FaceChecker:
    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5,
        )
        self.hist = deque(maxlen=30)
        self.last = None

    def update(self, frame_bgr):
        res = self.mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            self.hist.append(False)
            self.last = None
            return
        lm = res.multi_face_landmarks[0].landmark
        xs = [p.x for p in lm]
        ys = [p.y for p in lm]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        roi = gray[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
        self.hist.append(True)
        self.last = {
            "bbox":   (x1, y1, x2, y2),
            "w":      x2 - x1,
            "cx":     (x1 + x2) / 2,
            "cy":     (y1 + y2) / 2,
            "bright": float(roi.mean()) if roi.size else 0.0,
        }

    def face_rate(self):
        return sum(self.hist) / len(self.hist) if self.hist else 0.0

    def close(self):
        self.mesh.close()


def evaluate_checks(fps, checker, free_mb):
    """Return list of (nama, lulus, nilai, saran)."""
    checks = []
    fps_ok = FPS_MIN <= fps <= FPS_MAX
    checks.append(("FPS kamera", fps_ok, f"{fps:.1f}",
                   "" if fps_ok else "Tutup aplikasi lain / tambah cahaya"))

    rate = checker.face_rate()
    rate_ok = rate >= FACE_RATE_MIN and len(checker.hist) >= 15
    checks.append(("Wajah terdeteksi", rate_ok, f"{rate * 100:.0f}%",
                   "" if rate_ok else "Hadap kamera, tambah cahaya"))

    f = checker.last
    if f is None:
        for name in ("Ukuran wajah", "Posisi wajah", "Pencahayaan"):
            checks.append((name, False, "-", "Wajah tidak terlihat"))
    else:
        size_ok = FACE_W_MIN <= f["w"] <= FACE_W_MAX
        hint = "" if size_ok else ("Terlalu jauh, maju" if f["w"] < FACE_W_MIN else "Terlalu dekat, mundur")
        checks.append(("Ukuran wajah", size_ok, f"{f['w'] * 100:.0f}%", hint))

        pos_ok = (FACE_CX_RANGE[0] <= f["cx"] <= FACE_CX_RANGE[1]
                  and FACE_CY_RANGE[0] <= f["cy"] <= FACE_CY_RANGE[1])
        checks.append(("Posisi wajah", pos_ok, "pas" if pos_ok else "geser",
                       "" if pos_ok else "Posisikan wajah di kotak"))

        b = f["bright"]
        light_ok = BRIGHT_RANGE[0] <= b <= BRIGHT_RANGE[1]
        hint = "" if light_ok else ("Terlalu gelap" if b < BRIGHT_RANGE[0] else "Terlalu terang/silau")
        checks.append(("Pencahayaan", light_ok, f"{b:.0f}", hint))

    disk_ok = free_mb >= MIN_FREE_MB
    checks.append(("Ruang disk", disk_ok, f"{free_mb / 1024:.1f} GB",
                   "" if disk_ok else "Kosongkan disk"))
    return checks


# ============================================================
#  QC + EKSPOR FRAME (setelah satu video selesai)
# ============================================================
def postprocess(video_path, rows, subj, gl, sc, paths, script, progress_cb=None):
    """
    Baca ulang video → cek wajah (MediaPipe, sama seperti notebook 06 pada
    gambar grayscale) → ekspor frame grayscale non-transisi → tulis CSV label.
    """
    mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5,
    )
    cap = cv2.VideoCapture(str(video_path))
    n_decoded, n_face, n_export = 0, 0, 0
    while n_decoded < len(rows):
        ok, frame = cap.read()
        if not ok:
            break
        row = rows[n_decoded]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = mesh.process(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
        found = bool(res.multi_face_landmarks)
        row["wajah"] = int(found)
        row["kecerahan"] = round(float(gray.mean()), 1)
        n_face += found
        if not row["transisi"]:
            cv2.imwrite(str(paths.frame(subj, gl, sc, row["frame_num"], row["label"])),
                        gray, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            n_export += 1
        n_decoded += 1
        if progress_cb and n_decoded % 30 == 0:
            progress_cb(n_decoded, len(rows))
    cap.release()
    mesh.close()

    with open(paths.label_csv(subj, gl, sc), "w", newline="", encoding="utf-8") as fh:
        fields = ["frame_num", "waktu_s", "segmen", "instruksi", "label", "transisi", "wajah", "kecerahan"]
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows[:n_decoded])

    times = [r["t_abs"] for r in rows]
    span = times[-1] - times[0] if len(times) > 1 else 0.0
    fps = (len(times) - 1) / span if span > 0 else 0.0
    dropped = sum(1 for a, b in zip(times, times[1:]) if (b - a) > 1.5 / FPS_TARGET)
    non_trans = [r for r in rows if not r["transisi"]]
    drowsy_pct = 100.0 * sum(r["label"] == "drowsy" for r in non_trans) / max(len(non_trans), 1)
    face_rate = n_face / max(n_decoded, 1)

    alasan = []
    if not (FPS_MIN <= fps <= FPS_MAX):
        alasan.append(f"FPS {fps:.1f} di luar {FPS_MIN:.0f}-{FPS_MAX:.0f}")
    if face_rate < FACE_RATE_MIN:
        alasan.append(f"Wajah terdeteksi {face_rate * 100:.1f}% < {FACE_RATE_MIN * 100:.0f}%")
    if n_decoded != len(rows):
        alasan.append(f"Frame video ({n_decoded}) != frame label ({len(rows)})")

    return {
        "frame":           len(rows),
        "durasi_s":        round(span, 2),
        "fps":             round(fps, 2),
        "frame_terlambat": dropped,
        "wajah_pct":       round(face_rate * 100, 1),
        "transisi":        len(rows) - len(non_trans),
        "diekspor":        n_export,
        "kantuk_pct":      round(drowsy_pct, 1),
        "kantuk_target":   round(drowsy_target_pct(script), 1),
        "lulus":           not alasan,
        "alasan":          alasan,
    }


# ============================================================
#  UTILITAS GAMBAR
# ============================================================
FONT      = cv2.FONT_HERSHEY_SIMPLEX
WHITE     = (255, 255, 255)
GREEN     = (80, 200, 80)
RED       = (70, 70, 230)
YELLOW    = (60, 210, 240)
GREY      = (170, 170, 170)
CANVAS_W, CANVAS_H = 1280, 720
PREV_W,   PREV_H   = 960, 720          # preview 640x480 diperbesar 1.5x
PANEL_X            = PREV_W + 15


def put(img, text, org, scale=0.55, color=WHITE, thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def wrap(text, scale, thick, max_w):
    lines, cur = [], ""
    for word in text.split():
        test = f"{cur} {word}".strip()
        if cv2.getTextSize(test, FONT, scale, thick)[0][0] <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def shade(img, x1, y1, x2, y2, alpha=0.6):
    roi = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = (roi * (1 - alpha)).astype(np.uint8)


def to_preview(x, y):
    """Koordinat normal (frame asli) → piksel preview yang dicerminkan."""
    return int((1 - x) * PREV_W), int(y * PREV_H)


# ============================================================
#  APLIKASI UTAMA
# ============================================================
class App:
    WIN = "Perekam Data Kantuk"

    def __init__(self, args):
        self.subj  = args.subjek
        self.paths = OutputPaths(args.output)

        backend = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "auto": cv2.CAP_ANY}[args.backend]
        self.camera = CameraThread(args.kamera, args.lebar, args.tinggi, backend)
        self.camera.start()

        camera_info = {"index": args.kamera, "backend": args.backend,
                       "resolusi_asli": list(self.camera.native_size),
                       "resolusi_simpan": [FRAME_W, FRAME_H]}
        self.session = Session(self.paths.session(self.subj), self.subj, camera_info)
        self.session.save()

        self.checker  = FaceChecker()
        self.gl_idx   = 0
        self.sc_idx   = 0
        self.state    = "menu"
        self.message  = ("", 0.0)
        self.recorder = None
        self.script   = None
        self.practice = False
        self.forced   = False
        self.confirm_overwrite = False
        self.last_seg = -1
        self.summary  = None
        self.checks   = []
        self._last_checked_t = 0.0
        self.quit = False

    # ── properti bantu ───────────────────────────────────────
    @property
    def gl(self):
        return GLASSES_CONDITIONS[self.gl_idx]

    @property
    def sc(self):
        return SCENARIO_ORDER[self.sc_idx]

    def say(self, text):
        self.message = (text, time.perf_counter())

    # ── loop utama ───────────────────────────────────────────
    def run(self):
        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN, CANVAS_W, CANVAS_H)
        try:
            while not self.quit:
                frame, t_frame = self.camera.latest()
                if self.state == "menu" and frame is not None and t_frame != self._last_checked_t:
                    self.checker.update(frame)
                    self._last_checked_t = t_frame
                    free_mb = shutil.disk_usage(self.paths.root).free / 1e6
                    self.checks = evaluate_checks(self.camera.fps(), self.checker, free_mb)

                canvas = self.draw(frame)
                cv2.imshow(self.WIN, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    self.on_key(key)
                self.tick()

                if cv2.getWindowProperty(self.WIN, cv2.WND_PROP_VISIBLE) < 1:
                    if self.state in ("countdown", "recording"):
                        self.cancel_recording()
                    self.quit = True
        finally:
            self.shutdown()

    def tick(self):
        """Perpindahan state berbasis waktu (hitung mundur, bip, selesai)."""
        now = time.perf_counter()
        if self.state == "countdown" and now >= self.recorder.t0:
            self.state = "recording"
            self.last_seg = 0
            beep(beep_count_for(self.script, 0))

        elif self.state == "recording":
            elapsed = now - self.recorder.t0
            idx = segment_at(self.script, elapsed)
            if idx != self.last_seg and elapsed < self.recorder.duration:
                beep(beep_count_for(self.script, idx))
                self.last_seg = idx
            # Pengaman: kalau kamera macet, hentikan 2 detik setelah durasi habis
            if self.recorder.done.is_set() or elapsed > self.recorder.duration + 2:
                self.recorder.finish()
                self.camera.detach()
                beep(3)
                if self.practice:
                    self.state = "menu"
                    self.say("Latihan selesai. Data latihan tidak disimpan.")
                else:
                    self.state = "processing"
                    self.run_postprocess()

    # ── tombol ───────────────────────────────────────────────
    def on_key(self, key):
        if self.state == "menu":
            if key in (ord("q"), ord("Q")):
                self.quit = True
            elif ord("1") <= key <= ord("4"):
                self.sc_idx = key - ord("1")
                self.confirm_overwrite = False
            elif key in (ord("k"), ord("K")):
                self.gl_idx = 1 - self.gl_idx
                self.confirm_overwrite = False
                self.say(f"Kondisi diganti: {self.gl}. Pastikan subjek "
                         f"{'MEMAKAI' if self.gl == 'glasses' else 'MELEPAS'} kacamata.")
            elif key in (ord("l"), ord("L")):
                self.start_recording(practice=True)
            elif key == 32:
                self.start_recording(force=False)
            elif key in (ord("f"), ord("F")):
                self.start_recording(force=True)

        elif self.state in ("countdown", "recording"):
            if key == 27:
                self.cancel_recording()

        elif self.state == "summary":
            if key in (ord("y"), ord("Y")):
                if self.summary["lulus"]:
                    self.accept("diterima")
                else:
                    self.say("QC gagal. Tekan U untuk rekam ulang, atau P untuk paksa terima.")
            elif key in (ord("p"), ord("P")) and not self.summary["lulus"]:
                self.accept("diterima_paksa")
            elif key in (ord("u"), ord("U")):
                self.paths.delete_video(self.subj, self.gl, self.sc)
                self.session.set_video(self.gl, self.sc, self.summary, "ditolak")
                self.state = "menu"
                self.say(f"Data {self.sc} dihapus. Tekan SPASI untuk rekam ulang.")

    # ── aksi ─────────────────────────────────────────────────
    def start_recording(self, practice=False, force=False):
        checks_ok = bool(self.checks) and all(ok for _, ok, _, _ in self.checks)
        if not practice and not force and not checks_ok:
            self.say("Pemeriksaan belum lulus semua. Perbaiki, atau tekan F untuk paksa.")
            return

        video_path = None
        if not practice:
            if is_accepted(self.session.status(self.gl, self.sc)) and not self.confirm_overwrite:
                self.confirm_overwrite = True
                self.say("Video ini SUDAH DITERIMA. Tekan SPASI lagi untuk rekam ulang (data lama dihapus).")
                return
            self.paths.delete_video(self.subj, self.gl, self.sc)
            video_path = self.paths.video(self.subj, self.gl, self.sc)

        self.confirm_overwrite = False
        self.practice = practice
        self.forced   = force and not checks_ok
        self.script   = PRACTICE_SCRIPT if practice else SCRIPTS[self.sc]
        self.recorder = Recorder(video_path, self.script, time.perf_counter() + COUNTDOWN_S)
        self.camera.attach(self.recorder)
        self.state = "countdown"

    def cancel_recording(self):
        self.camera.detach()
        self.recorder.cancel()
        if not self.practice:
            self.paths.delete_video(self.subj, self.gl, self.sc)
        self.state = "menu"
        self.say("Rekaman dibatalkan, data video ini dihapus.")

    def run_postprocess(self):
        rows = self.recorder.rows
        if len(rows) < 2:
            self.state = "menu"
            self.paths.delete_video(self.subj, self.gl, self.sc)
            self.say("Tidak ada frame terekam. Periksa kamera.")
            return

        def progress(done, total):
            canvas = self.draw(self.camera.latest()[0])
            put(canvas, f"Memproses video... {done}/{total} frame", (30, 60), 0.9, YELLOW, 2)
            cv2.imshow(self.WIN, canvas)
            cv2.waitKey(1)

        self.summary = postprocess(self.recorder.video_path, rows, self.subj, self.gl,
                                   self.sc, self.paths, self.script, progress)
        self.summary["dipaksa_mulai"] = self.forced
        self.state = "summary"

    def accept(self, status):
        self.session.set_video(self.gl, self.sc, self.summary, status)
        self.state = "menu"
        remaining = [i for i, sc in enumerate(SCENARIO_ORDER)
                     if not is_accepted(self.session.status(self.gl, sc))]
        if remaining:
            self.sc_idx = remaining[0]
            self.say(f"Tersimpan. Berikutnya: {self.sc}. Istirahat dulu bila perlu.")
        else:
            self.say(f"Semua skenario {self.gl} selesai. Tekan K untuk ganti kondisi kacamata.")

    # ── tampilan ─────────────────────────────────────────────
    def draw(self, frame):
        canvas = np.full((CANVAS_H, CANVAS_W, 3), 28, np.uint8)
        if frame is not None:
            view = cv2.resize(cv2.flip(frame, 1), (PREV_W, PREV_H))
            canvas[:PREV_H, :PREV_W] = view
        else:
            put(canvas, "Menunggu kamera...", (30, 60), 1.0)

        if self.state == "menu":
            self.draw_guide(canvas)
            self.draw_menu_panel(canvas)
        elif self.state == "countdown":
            remain = max(0.0, self.recorder.t0 - time.perf_counter())
            n = int(np.ceil(remain))
            put(canvas, "Bersiap...", (PREV_W // 2 - 110, PREV_H // 2 - 120), 1.4, YELLOW, 3)
            put(canvas, str(max(n, 1)), (PREV_W // 2 - 40, PREV_H // 2 + 40), 5.0, WHITE, 10)
            self.draw_record_panel(canvas, 0.0)
        elif self.state == "recording":
            elapsed = time.perf_counter() - self.recorder.t0
            self.draw_instruction(canvas, elapsed)
            self.draw_record_panel(canvas, elapsed)
        elif self.state == "summary":
            self.draw_summary_panel(canvas)

        text, t_msg = self.message
        if text and time.perf_counter() - t_msg < 8:
            shade(canvas, 0, PREV_H - 50, PREV_W, PREV_H, 0.7)
            put(canvas, text, (15, PREV_H - 18), 0.6, YELLOW, 1)
        return canvas

    def draw_guide(self, canvas):
        size_pos_ok = all(ok for name, ok, _, _ in self.checks
                          if name in ("Ukuran wajah", "Posisi wajah")) if self.checks else False
        color = GREEN if size_pos_ok else YELLOW
        x1, y1 = to_preview(GUIDE_CX + GUIDE_W / 2, GUIDE_CY - GUIDE_H / 2)
        x2, y2 = to_preview(GUIDE_CX - GUIDE_W / 2, GUIDE_CY + GUIDE_H / 2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        put(canvas, "Posisikan wajah di dalam kotak", (x1, max(25, y1 - 10)), 0.6, color)
        f = self.checker.last
        if f is not None:
            bx1, by1 = to_preview(f["bbox"][2], f["bbox"][1])
            bx2, by2 = to_preview(f["bbox"][0], f["bbox"][3])
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), GREY, 1)

    def draw_menu_panel(self, canvas):
        x, y = PANEL_X, 35
        put(canvas, f"SUBJEK {self.subj}", (x, y), 0.8, WHITE, 2); y += 35
        put(canvas, f"Kacamata: {self.gl}", (x, y), 0.6, YELLOW, 1); y += 22
        put(canvas, "[K] ganti kondisi", (x, y), 0.45, GREY); y += 32

        put(canvas, "Skenario:", (x, y), 0.55); y += 25
        for i, sc in enumerate(SCENARIO_ORDER):
            st = self.session.status(self.gl, sc)
            mark, col = ("OK", GREEN) if is_accepted(st) else (("X", RED) if st == "ditolak" else ("-", GREY))
            prefix = ">" if i == self.sc_idx else " "
            put(canvas, f"{prefix}{i + 1} {sc}", (x, y), 0.45, WHITE if i == self.sc_idx else GREY)
            put(canvas, mark, (x + 265, y), 0.45, col)
            y += 22
        y += 15

        put(canvas, "Pemeriksaan:", (x, y), 0.55); y += 25
        for name, ok, val, hint in self.checks:
            put(canvas, f"{'OK' if ok else 'X '} {name}: {val}", (x, y), 0.45, GREEN if ok else RED)
            y += 20
            if hint:
                put(canvas, f"   {hint}", (x, y), 0.4, YELLOW)
                y += 18
        y += 15

        for line in ("[SPASI] mulai rekam", "[L] latihan 20 detik",
                     "[F] paksa mulai", "[1-4] pilih skenario", "[Q] keluar"):
            put(canvas, line, (x, y), 0.45, GREY)
            y += 20

    def draw_instruction(self, canvas, elapsed):
        idx = segment_at(self.script, elapsed)
        seg = self.script[idx]
        remain = max(0.0, seg.end - elapsed)

        # Aba-aba instruksi berikutnya
        if idx + 1 < len(self.script) and remain <= NEXT_PREVIEW_S:
            nxt = self.script[idx + 1]
            shade(canvas, 0, 0, PREV_W, 70, 0.6)
            put(canvas, f"Berikutnya ({int(np.ceil(remain))}): {nxt.text}", (15, 45), 0.8, YELLOW, 2)

        # Instruksi sekarang (besar, bagian bawah preview)
        lines = wrap(seg.text, 1.3, 3, PREV_W - 40)
        top = PREV_H - 60 - 55 * len(lines) - 40
        shade(canvas, 0, top, PREV_W, PREV_H, 0.65)
        y = top + 50
        for line in lines:
            put(canvas, line, (20, y), 1.3, WHITE, 3)
            y += 55
        put(canvas, f"{remain:4.1f} dtk", (20, y), 0.8, GREY, 2)

        # Progres video
        frac = min(1.0, elapsed / self.recorder.duration)
        cv2.rectangle(canvas, (0, PREV_H - 8), (int(PREV_W * frac), PREV_H), RED, -1)

    def draw_record_panel(self, canvas, elapsed):
        x, y = PANEL_X, 35
        title = "LATIHAN" if self.practice else "MEREKAM"
        cv2.circle(canvas, (x + 8, y - 7), 8, RED, -1)
        put(canvas, title, (x + 25, y), 0.8, RED, 2); y += 35
        put(canvas, f"Subjek  : {self.subj}", (x, y), 0.5); y += 22
        put(canvas, f"Kacamata: {self.gl}", (x, y), 0.5); y += 22
        if not self.practice:
            put(canvas, f"Skenario: {self.sc}", (x, y), 0.45); y += 22
        put(canvas, f"Waktu   : {max(0.0, elapsed):4.1f} / {self.recorder.duration:.0f} dtk", (x, y), 0.5); y += 22
        put(canvas, f"FPS     : {self.camera.fps():.1f}", (x, y), 0.5); y += 22
        put(canvas, f"Frame   : {len(self.recorder.rows)}", (x, y), 0.5); y += 35

        if self.state == "recording":
            seg = self.script[segment_at(self.script, elapsed)]
            col = RED if seg.label == "drowsy" else GREEN
            put(canvas, f"Label   : {seg.label}", (x, y), 0.55, col, 2); y += 35

        put(canvas, "Bip: 1 = instruksi baru", (x, y), 0.45, GREY); y += 20
        put(canvas, "     2 = buka mata/normal", (x, y), 0.45, GREY); y += 20
        put(canvas, "     3 = selesai", (x, y), 0.45, GREY); y += 30
        put(canvas, "[ESC] batalkan", (x, y), 0.45, GREY)

    def draw_summary_panel(self, canvas):
        s = self.summary
        shade(canvas, 0, 0, PREV_W, PREV_H, 0.55)
        x, y = 40, 60
        put(canvas, f"RINGKASAN: {self.subj}_{self.gl}_{self.sc}", (x, y), 0.8, WHITE, 2); y += 50
        status_col = GREEN if s["lulus"] else RED
        put(canvas, "LULUS QC" if s["lulus"] else "GAGAL QC", (x, y), 1.1, status_col, 3); y += 50

        rows = [
            ("Frame terekam",      f"{s['frame']}"),
            ("Durasi",             f"{s['durasi_s']} dtk"),
            ("FPS rata-rata",      f"{s['fps']}  (syarat {FPS_MIN:.0f}-{FPS_MAX:.0f})"),
            ("Frame terlambat",    f"{s['frame_terlambat']}"),
            ("Wajah terdeteksi",   f"{s['wajah_pct']}%  (syarat >= {FACE_RATE_MIN * 100:.0f}%)"),
            ("Frame transisi",     f"{s['transisi']} (tidak diekspor)"),
            ("Frame diekspor",     f"{s['diekspor']}"),
            ("Porsi kantuk",       f"{s['kantuk_pct']}%  (target {s['kantuk_target']}%)"),
        ]
        for name, val in rows:
            put(canvas, f"{name:18s}: {val}", (x, y), 0.65)
            y += 32
        for reason in s["alasan"]:
            put(canvas, f"- {reason}", (x, y), 0.6, RED)
            y += 28
        y += 20
        put(canvas, "Apakah subjek mengikuti instruksi dengan benar?", (x, y), 0.65, YELLOW); y += 40
        put(canvas, "[Y] terima    [U] rekam ulang" + ("    [P] paksa terima" if not s["lulus"] else ""),
            (x, y), 0.7, WHITE, 2)

    # ── penutupan ────────────────────────────────────────────
    def shutdown(self):
        self.camera.detach()
        self.camera.stop()
        self.camera.join(timeout=2)
        self.checker.close()
        self.session.save()
        cv2.destroyAllWindows()

        print("\n================ RINGKASAN SESI ================")
        print(f"Subjek : {self.subj}")
        for gl in GLASSES_CONDITIONS:
            for sc in SCENARIO_ORDER:
                st = self.session.status(gl, sc) or "belum direkam"
                print(f"  {gl:10s} {sc:22s} : {st}")
        print(f"Hasil  : {self.paths.root}")
        print("================================================")


# ============================================================
#  MAIN
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description="Perekam data kantuk dengan format NTHU-DDD.")
    p.add_argument("--subjek", required=True,
                   help="Nomor subjek 3 digit, mulai 101 (NTHU memakai 001-036).")
    p.add_argument("--kamera", type=int, default=0, help="Index kamera (default 0).")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Folder hasil rekaman.")
    p.add_argument("--lebar",  type=int, default=1280, help="Lebar resolusi yang diminta ke kamera.")
    p.add_argument("--tinggi", type=int, default=720,  help="Tinggi resolusi yang diminta ke kamera.")
    p.add_argument("--backend", choices=("dshow", "msmf", "auto"),
                   default="dshow" if sys.platform == "win32" else "auto",
                   help="Backend kamera OpenCV.")
    args = p.parse_args()

    if not re.fullmatch(r"\d{3}", args.subjek):
        p.error("--subjek harus 3 digit, contoh 101.")
    if int(args.subjek) < 100:
        p.error("--subjek 001-099 dipakai NTHU. Gunakan 101 ke atas.")
    return args


def main():
    args = parse_args()
    try:
        app = App(args)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        print("Coba --kamera 1 atau --backend msmf.")
        sys.exit(1)
    app.run()


if __name__ == "__main__":
    main()
