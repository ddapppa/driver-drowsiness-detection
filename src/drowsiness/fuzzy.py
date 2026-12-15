"""
Sistem pakar fuzzy Mamdani untuk menentukan tingkat kewaspadaan pengemudi.

Input 1 : probabilitas kantuk dari LSTM (0-1), rata-rata 1 detik terakhir.
Input 2 : EAR, dalam salah satu dari dua mode:
          - "absolute": EAR apa adanya (batas Dixith dkk. 2025: 0,21 dan 0,25)
          - "relative": EAR dibagi EAR normal orang itu (baseline), lihat EARBaseline
Output  : skor kewaspadaan 0-100 dan label NORMAL / WARNING / DANGER.

Langkah Mamdani:
    1. Fuzzifikasi   : hitung derajat keanggotaan setiap input.
    2. Implikasi     : kekuatan aturan = min(prob, EAR); himpunan output dipotong setinggi kekuatan itu.
    3. Agregasi      : gabungkan semua himpunan output yang terpotong dengan max.
    4. Defuzzifikasi : centroid (titik berat) dari hasil agregasi -> skor 0-100.
    5. Label         : himpunan output dengan keanggotaan tertinggi pada skor tersebut.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import skfuzzy as fuzz

# Urutan dari paling aman ke paling berbahaya
PROB_LABELS = ("RENDAH", "SEDANG", "TINGGI")
EAR_LABELS = ("TERTUTUP", "SAYU", "TERBUKA")
ALERT_LABELS = ("NORMAL", "WARNING", "DANGER")

# Rule base 9 aturan (Rencana Bagian 8.3): (prob, EAR) -> kewaspadaan
RULES = {
    ("RENDAH", "TERBUKA"): "NORMAL",
    ("RENDAH", "SAYU"): "NORMAL",
    ("RENDAH", "TERTUTUP"): "WARNING",
    ("SEDANG", "TERBUKA"): "NORMAL",
    ("SEDANG", "SAYU"): "WARNING",
    ("SEDANG", "TERTUTUP"): "DANGER",
    ("TINGGI", "TERBUKA"): "WARNING",
    ("TINGGI", "SAYU"): "DANGER",
    ("TINGGI", "TERTUTUP"): "DANGER",
}

# Rentang nilai (semesta) tiap variabel
EAR_UNIVERSE_MAX = {"absolute": 0.5, "relative": 1.5}
UNIVERSE_STEP = {"prob": 0.001, "ear": 0.001, "alert": 0.1}


def ear_sets_from_thresholds(low: float, high: float, universe_max: float) -> dict:
    """
    Membuat 3 himpunan EAR dari 2 batas.
    Titik silang (keanggotaan 0,5) tepat di `low` (TERTUTUP/SAYU) dan `high` (SAYU/TERBUKA).
    Contoh Dixith: low=0,21, high=0,25 -> TERTUTUP (0;0;0,19;0,23), SAYU (0,19;0,23;0,27), TERBUKA (0,23;0,27;...).
    """
    w = (high - low) / 2
    return {
        "TERTUTUP": (0.0, 0.0, low - w, low + w),
        "SAYU": (low - w, (low + high) / 2, high + w),
        "TERBUKA": (high - w, high + w, universe_max, universe_max),
    }


def default_ear_sets(ear_mode: str) -> dict:
    if ear_mode == "absolute":
        # Batas Dixith dkk. (2025)
        return ear_sets_from_thresholds(0.21, 0.25, EAR_UNIVERSE_MAX["absolute"])
    if ear_mode == "relative":
        # Dugaan awal (temuan 18: EAR kantuk +-0,73-0,95 x EAR normal). Dikalibrasi di notebook 11.
        return ear_sets_from_thresholds(0.75, 0.90, EAR_UNIVERSE_MAX["relative"])
    raise ValueError(f"ear_mode harus 'absolute' atau 'relative', bukan {ear_mode!r}")


@dataclass
class FuzzyParams:
    """
    Semua parameter fungsi keanggotaan. 3 angka = segitiga, 4 angka = trapesium.
    Nilai awal dari Rencana Bagian 8.2; diganti hasil kalibrasi notebook 11 lewat JSON.
    """
    ear_mode: str = "absolute"
    prob_sets: dict = field(default_factory=lambda: {
        "RENDAH": (0.0, 0.0, 0.30, 0.45),
        "SEDANG": (0.35, 0.50, 0.65),
        "TINGGI": (0.55, 0.70, 1.0, 1.0),
    })
    ear_sets: dict | None = None  # None -> otomatis dari ear_mode
    alert_sets: dict = field(default_factory=lambda: {
        "NORMAL": (0.0, 0.0, 25.0, 40.0),
        "WARNING": (30.0, 50.0, 70.0),
        "DANGER": (60.0, 75.0, 100.0, 100.0),
    })

    def __post_init__(self):
        if self.ear_sets is None:
            self.ear_sets = default_ear_sets(self.ear_mode)
        # JSON menyimpan list; ubah kembali ke tuple
        for sets in (self.prob_sets, self.ear_sets, self.alert_sets):
            for name, points in sets.items():
                sets[name] = tuple(float(p) for p in points)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "FuzzyParams":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class FuzzyResult:
    score: float                 # skor kewaspadaan 0-100
    label: str                   # NORMAL / WARNING / DANGER
    rule_strengths: dict         # kekuatan tiap aturan (prob, EAR) -> 0-1
    prob_memberships: dict       # derajat keanggotaan input 1
    ear_memberships: dict        # derajat keanggotaan input 2
    ear_input: float             # nilai EAR yang benar-benar dipakai (mutlak atau relatif)


def _membership(x: np.ndarray, points: tuple) -> np.ndarray:
    """Segitiga (3 titik) atau trapesium (4 titik)."""
    if len(points) == 3:
        return fuzz.trimf(x, list(points))
    if len(points) == 4:
        return fuzz.trapmf(x, list(points))
    raise ValueError(f"Fungsi keanggotaan harus 3 atau 4 titik, bukan {points}")


class MamdaniDrowsinessFIS:
    """Sistem inferensi fuzzy Mamdani: (probabilitas kantuk, EAR) -> skor dan label kewaspadaan."""

    def __init__(self, params: FuzzyParams | None = None, rules: dict | None = None):
        """rules: pengganti rule base (default RULES, 9 aturan Rencana 8.3). Harus berisi
        ke-9 kombinasi (prob, EAR) dengan keluaran NORMAL/WARNING/DANGER."""
        self.params = params or FuzzyParams()
        self.rules = dict(RULES) if rules is None else dict(rules)
        expected = {(p, e) for p in PROB_LABELS for e in EAR_LABELS}
        if set(self.rules) != expected or not set(self.rules.values()) <= set(ALERT_LABELS):
            raise ValueError("rules harus berisi 9 kombinasi (prob, EAR) dengan keluaran NORMAL/WARNING/DANGER")
        ear_max = EAR_UNIVERSE_MAX[self.params.ear_mode]

        self.prob_universe = np.arange(0.0, 1.0 + UNIVERSE_STEP["prob"], UNIVERSE_STEP["prob"])
        self.ear_universe = np.arange(0.0, ear_max + UNIVERSE_STEP["ear"], UNIVERSE_STEP["ear"])
        self.alert_universe = np.arange(0.0, 100.0 + UNIVERSE_STEP["alert"], UNIVERSE_STEP["alert"])

        self.prob_mf = {k: _membership(self.prob_universe, v) for k, v in self.params.prob_sets.items()}
        self.ear_mf = {k: _membership(self.ear_universe, v) for k, v in self.params.ear_sets.items()}
        self.alert_mf = {k: _membership(self.alert_universe, v) for k, v in self.params.alert_sets.items()}

    def _fuzzify(self, universe: np.ndarray, mfs: dict, value: float) -> dict:
        # Nilai di luar semesta dipotong ke tepi (misalnya EAR 0,6 dianggap 0,5)
        value = float(np.clip(value, universe[0], universe[-1]))
        return {k: float(fuzz.interp_membership(universe, mf, value)) for k, mf in mfs.items()}

    def evaluate(self, drowsy_prob: float, ear: float, ear_baseline: float | None = None) -> FuzzyResult:
        """
        drowsy_prob  : probabilitas kantuk LSTM (0-1), rata-rata 1 detik.
        ear          : EAR mutlak saat ini, rata-rata 1 detik.
        ear_baseline : EAR normal orang itu. Wajib jika ear_mode = "relative".
        """
        if self.params.ear_mode == "relative":
            if ear_baseline is None or ear_baseline <= 0:
                raise ValueError("Mode 'relative' membutuhkan ear_baseline > 0 (lihat EARBaseline).")
            ear_input = ear / ear_baseline
        else:
            ear_input = ear

        # 1. Fuzzifikasi
        mu_prob = self._fuzzify(self.prob_universe, self.prob_mf, drowsy_prob)
        mu_ear = self._fuzzify(self.ear_universe, self.ear_mf, ear_input)

        # 2-3. Implikasi (min) dan agregasi (max)
        aggregated = np.zeros_like(self.alert_universe)
        strengths = {}
        for (p_set, e_set), out_set in self.rules.items():
            strength = min(mu_prob[p_set], mu_ear[e_set])
            strengths[(p_set, e_set)] = strength
            clipped = np.fmin(strength, self.alert_mf[out_set])
            aggregated = np.fmax(aggregated, clipped)

        # 4. Defuzzifikasi centroid
        if aggregated.sum() == 0:
            # Tidak ada aturan aktif (hanya terjadi jika himpunan tidak menutupi semesta).
            # Pilih tengah (WARNING) demi keamanan.
            score = 50.0
        else:
            score = float(fuzz.defuzz(self.alert_universe, aggregated, "centroid"))

        # 5. Label = keanggotaan tertinggi pada skor; jika seri, pilih yang lebih berbahaya
        mu_out = self._fuzzify(self.alert_universe, self.alert_mf, score)
        label = max(reversed(ALERT_LABELS), key=lambda k: mu_out[k])

        return FuzzyResult(score, label, strengths, mu_prob, mu_ear, float(ear_input))


class EARBaseline:
    """
    EAR normal seseorang, diambil dari beberapa detik pertama saat pengemudi sadar.
    Memakai median agar kedipan (EAR turun sesaat) tidak menarik nilai baseline.
    Asumsi: selama kalibrasi, pengemudi dalam kondisi normal (tidak mengantuk).
    """

    def __init__(self, n_frames: int = 90):  # 90 frame = 3 detik pada 30 FPS
        self.n_frames = n_frames
        self._values: list[float] = []
        self.value: float | None = None

    @property
    def is_ready(self) -> bool:
        return self.value is not None

    def update(self, ear: float | None) -> bool:
        """Tambahkan satu nilai EAR. Frame tanpa wajah (None/NaN) diabaikan. Return True jika baseline siap."""
        if self.is_ready:
            return True
        if ear is None or not np.isfinite(ear) or ear <= 0:
            return False
        self._values.append(float(ear))
        if len(self._values) >= self.n_frames:
            self.value = float(np.median(self._values))
        return self.is_ready

    def reset(self) -> None:
        self._values.clear()
        self.value = None
