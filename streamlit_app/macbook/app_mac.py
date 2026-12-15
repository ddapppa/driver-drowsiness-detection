# ============================================================
# app_mac.py — Pembuka aplikasi untuk MacBook (Apple Silicon, mis. MacBook Pro M1)
# ============================================================
# File lama (app.py, inference.py, training_pipeline.py) TIDAK diubah. File ini hanya:
#   1. memilih perangkat: GPU NVIDIA (CUDA) → GPU Apple (MPS) → CPU
#   2. memberi tahu inference.py & training_pipeline.py untuk memakai perangkat itu (dari luar)
#   3. menjalankan app.py yang asli (label sidebar disesuaikan)
#
# Cara menjalankan (dari folder streamlit_app, supaya .streamlit/config.toml terbaca):
#     streamlit run macbook/app_mac.py
# Paksa CPU (tombol darurat jika GPU Apple bermasalah):
#     DROWSY_DEVICE=cpu streamlit run macbook/app_mac.py
#
# Catatan: angka skripsi (notebook 10–12) tetap dari PC (CUDA). Di MPS hasil bisa berbeda sangat kecil
# (pembulatan GPU berbeda), tidak memengaruhi hasil yang dilaporkan.
# ============================================================
import os
import sys
from pathlib import Path

# Operasi yang belum didukung GPU Apple otomatis dijalankan di CPU (harus diset sebelum torch diimpor)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

APP_DIR = Path(__file__).resolve().parents[1]          # .../streamlit_app
APP_FILE = APP_DIR / "app.py"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def pick_device() -> torch.device:
    """Urutan: DROWSY_DEVICE (paksa) → CUDA → MPS → CPU."""
    forced = os.getenv("DROWSY_DEVICE", "").strip().lower()
    if forced in ("cuda", "mps", "cpu"):
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = pick_device()
LABEL = {"cuda": "GPU · CUDA", "mps": "GPU · Apple MPS", "cpu": "CPU"}[DEVICE.type]

# ── 1. inference.py memakai perangkat terpilih ─────────────────────────────
# DEVICE dibaca saat model dimuat dan saat detektor dibuat, jadi cukup diganti sebelum keduanya.
import inference  # noqa: E402

if inference.DEVICE != DEVICE:
    inference.DEVICE = DEVICE
    inference.USE_CUDA = DEVICE.type == "cuda"
    inference._MODEL_CACHE.clear()                     # model dimuat ulang di perangkat baru
    print(f"[INFO] app_mac: perangkat = {DEVICE} ({LABEL})")

# ── 2. Halaman Pelatihan ──────────────────────────────────────────────────
# Ekstraksi fitur Swin memakai perangkat terpilih; training & evaluasi LSTM di Mac memakai CPU
# (pengacakan dengan generator di GPU Apple belum tentu didukung; LSTM kecil cukup cepat di CPU).
try:
    import training_pipeline as tp  # noqa: E402
except ImportError as e:            # sama dengan app.py: halaman Pelatihan opsional
    tp = None
    print(f"[INFO] app_mac: training_pipeline tidak dimuat ({e})")

if tp is not None:
    tp.DEVICE, tp.USE_CUDA = DEVICE, DEVICE.type == "cuda"
    if DEVICE.type == "mps" and not getattr(tp, "_mac_patched", False):
        def _on_cpu(fn):
            def wrapper(*args, **kwargs):
                old = tp.DEVICE
                tp.DEVICE = torch.device("cpu")
                try:
                    return fn(*args, **kwargs)
                finally:
                    tp.DEVICE = old
            return wrapper
        tp.train_lstm_model = _on_cpu(tp.train_lstm_model)
        tp.evaluate_model = _on_cpu(tp.evaluate_model)
        tp._mac_patched = True

# ── 3. Jalankan app.py asli ───────────────────────────────────────────────
# __file__ diarahkan ke app.py agar folder logs/, temp_dataset/, models/custom/ tetap di streamlit_app/.
source = APP_FILE.read_text(encoding="utf-8-sig")
OLD_LABEL = 'gpu_text = "GPU · CUDA" if USE_CUDA else "CPU · Fallback"'
if OLD_LABEL in source:
    source = source.replace(OLD_LABEL, f'gpu_text = "{LABEL}"')
exec(compile(source, str(APP_FILE), "exec"), {"__name__": "__main__", "__file__": str(APP_FILE)})
