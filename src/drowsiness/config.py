# ============================================================
#  config.py  —  Semua path dan pengaturan proyek di satu tempat
# ============================================================
# Cara pakai (di notebook, aplikasi, atau skrip):
#   from drowsiness.config import MRL_RAW_DIR, SEED
#
# Cek semua path:
#   python -m drowsiness.config
# ============================================================

from pathlib import Path

# src/drowsiness/config.py → naik 2 tingkat = folder proyek
ROOT = Path(__file__).resolve().parents[2]

# ── Data ─────────────────────────────────────────────────────
DATA_DIR      = ROOT / "data"
RAW_DIR       = DATA_DIR / "raw"           # data mentah (tidak pernah diubah)
PROCESSED_DIR = DATA_DIR / "processed"     # hasil olahan (bisa dibuat ulang)

MRL_RAW_DIR           = RAW_DIR / "mrl"
NTHU_RAW_DIR          = RAW_DIR / "nthu_ddd2"
SELF_RECORDED_RAW_DIR = RAW_DIR / "self_recorded"

MRL_SPLIT_DIR  = PROCESSED_DIR / "mrl_split"     # train/val/test MRL
NTHU_SPLIT_DIR = PROCESSED_DIR / "nthu_split"    # train/val/test frame NTHU + rekaman sendiri
EYE_CROP_DIR   = PROCESSED_DIR / "eye_crop"      # crop mata hasil MediaPipe
EAR_DIR        = PROCESSED_DIR / "ear"           # nilai EAR per frame

# ── Model ────────────────────────────────────────────────────
MODELS_DIR      = ROOT / "models"
MRL_MODELS_DIR  = MODELS_DIR / "mrl"             # Swin, VGG19, MobileNet
FEATURES_DIR    = MODELS_DIR / "features"        # fitur per frame
SEQUENCES_DIR   = MODELS_DIR / "sequences"       # sekuens 30 frame
LSTM_MODELS_DIR = MODELS_DIR / "lstm"            # hasil tuning LSTM

# ── Hasil penelitian ─────────────────────────────────────────
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"            # grafik untuk skripsi
TABLES_DIR  = RESULTS_DIR / "tables"             # tabel CSV hasil

# ── Folder lain ──────────────────────────────────────────────
NOTEBOOKS_DIR        = ROOT / "notebooks"
DOCS_DIR             = ROOT / "docs"
STREAMLIT_DIR        = ROOT / "streamlit_app"
STREAMLIT_MODELS_DIR = STREAMLIT_DIR / "models"

# ── Pengaturan umum ──────────────────────────────────────────
SEED = 42


def make_dirs():
    """Buat semua folder output yang belum ada."""
    for d in (PROCESSED_DIR, MRL_MODELS_DIR, FEATURES_DIR, SEQUENCES_DIR,
              LSTM_MODELS_DIR, FIGURES_DIR, TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def show_paths():
    """Cetak semua path beserta statusnya (ADA / belum ada)."""
    for name, value in globals().items():
        if name.isupper() and isinstance(value, Path):
            status = "ADA" if value.exists() else "belum ada"
            print(f"{name:22s} {status:10s} {value}")


if __name__ == "__main__":
    make_dirs()
    show_paths()
