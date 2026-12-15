"""Tes otomatis untuk sistem fuzzy Mamdani (src/drowsiness/fuzzy.py). Jalankan: pytest -v"""
import numpy as np
import pytest

from drowsiness.fuzzy import (
    RULES,
    EARBaseline,
    FuzzyParams,
    MamdaniDrowsinessFIS,
)

# Titik puncak tiap himpunan (keanggotaan = 1 di satu himpunan, 0 di himpunan lain)
PROB_PEAK = {"RENDAH": 0.10, "SEDANG": 0.50, "TINGGI": 0.90}
EAR_ABS_PEAK = {"TERTUTUP": 0.15, "SAYU": 0.23, "TERBUKA": 0.35}
LEVEL = {"NORMAL": 0, "WARNING": 1, "DANGER": 2}


@pytest.fixture
def fis():
    return MamdaniDrowsinessFIS(FuzzyParams(ear_mode="absolute"))


@pytest.mark.parametrize("rule", list(RULES.items()))
def test_each_rule_gives_expected_label(fis, rule):
    """Di titik puncak, hanya satu aturan aktif penuh, jadi label harus sama dengan aturan itu."""
    (p_set, e_set), expected = rule
    result = fis.evaluate(PROB_PEAK[p_set], EAR_ABS_PEAK[e_set])
    assert result.label == expected
    assert result.rule_strengths[(p_set, e_set)] == pytest.approx(1.0)


def test_extremes(fis):
    assert fis.evaluate(0.95, 0.10).label == "DANGER"
    assert fis.evaluate(0.05, 0.40).label == "NORMAL"


def test_score_range(fis):
    """Centroid Mamdani tidak pernah tepat 0 atau 100 (Rencana 8.1: +-16,5 sampai 83,5)."""
    for p in np.linspace(0, 1, 21):
        for e in np.linspace(0, 0.5, 21):
            score = fis.evaluate(p, e).score
            assert 16.0 <= score <= 84.0


def test_label_never_goes_down_when_more_drowsy(fis):
    """
    Probabilitas kantuk naik atau mata makin tertutup -> label tidak boleh turun level.
    Catatan: SKOR boleh turun sedikit (maks. +-6 poin) di daerah dua himpunan input
    yang memetakan ke output yang sama (efek potong-min + centroid Mamdani), tapi LABEL tidak.
    """
    for e in np.linspace(0, 0.5, 26):
        levels = [LEVEL[fis.evaluate(p, e).label] for p in np.linspace(0, 1, 101)]
        assert all(b >= a for a, b in zip(levels, levels[1:]))
    for p in np.linspace(0, 1, 26):
        levels = [LEVEL[fis.evaluate(p, e).label] for e in np.linspace(0.5, 0, 101)]
        assert all(b >= a for a, b in zip(levels, levels[1:]))


def test_score_trend(fis):
    """Dari ujung ke ujung, skor naik: lebih kantuk / mata lebih tertutup -> skor lebih tinggi."""
    for e in (0.15, 0.23, 0.35):
        assert fis.evaluate(1.0, e).score > fis.evaluate(0.0, e).score
    for p in (0.1, 0.5, 0.9):
        assert fis.evaluate(p, 0.05).score > fis.evaluate(p, 0.45).score


def test_out_of_range_input_is_clipped(fis):
    assert fis.evaluate(1.5, -0.1).label == fis.evaluate(1.0, 0.0).label
    assert fis.evaluate(-0.2, 0.9).label == fis.evaluate(0.0, 0.5).label


def test_absolute_crossover_at_dixith_thresholds(fis):
    """Batas Dixith: keanggotaan 0,5 tepat di EAR 0,21 dan 0,25."""
    mu_021 = fis.evaluate(0.5, 0.21).ear_memberships
    mu_025 = fis.evaluate(0.5, 0.25).ear_memberships
    assert mu_021["TERTUTUP"] == pytest.approx(0.5) and mu_021["SAYU"] == pytest.approx(0.5)
    assert mu_025["SAYU"] == pytest.approx(0.5) and mu_025["TERBUKA"] == pytest.approx(0.5)


def test_relative_mode_requires_baseline():
    fis = MamdaniDrowsinessFIS(FuzzyParams(ear_mode="relative"))
    with pytest.raises(ValueError):
        fis.evaluate(0.5, 0.20)


def test_relative_mode_uses_ratio():
    """Orang bermata sipit (baseline 0,11): EAR 0,11 = normal untuknya, bukan TERTUTUP."""
    fis = MamdaniDrowsinessFIS(FuzzyParams(ear_mode="relative"))
    result = fis.evaluate(0.10, 0.11, ear_baseline=0.11)
    assert result.ear_input == pytest.approx(1.0)
    assert result.label == "NORMAL"
    # Di mode mutlak, EAR 0,11 dianggap mata tertutup
    assert MamdaniDrowsinessFIS().evaluate(0.10, 0.11).label == "WARNING"


def test_invalid_ear_mode():
    with pytest.raises(ValueError):
        FuzzyParams(ear_mode="lainnya")


def test_params_json_roundtrip(tmp_path):
    params = FuzzyParams(ear_mode="relative")
    path = tmp_path / "fuzzy_params.json"
    params.to_json(path)
    loaded = FuzzyParams.from_json(path)
    assert loaded == params
    assert MamdaniDrowsinessFIS(loaded).evaluate(0.7, 0.2, ear_baseline=0.25).score == pytest.approx(
        MamdaniDrowsinessFIS(params).evaluate(0.7, 0.2, ear_baseline=0.25).score)


def test_baseline_median_ignores_blinks_and_missing_face():
    baseline = EARBaseline(n_frames=10)
    values = [0.25] * 8 + [0.05, 0.05]  # 2 kedipan
    for v in [None, float("nan")] + values:  # 2 frame tanpa wajah diabaikan
        baseline.update(v)
    assert baseline.is_ready
    assert baseline.value == pytest.approx(0.25)


def test_baseline_not_ready_before_enough_frames():
    baseline = EARBaseline(n_frames=90)
    for _ in range(89):
        assert baseline.update(0.25) is False
    assert baseline.update(0.25) is True
    baseline.reset()
    assert not baseline.is_ready


def test_custom_rules():
    """Rule base bisa diganti; default tetap 9 aturan asli; rule base tidak lengkap ditolak."""
    import pytest
    from drowsiness.fuzzy import RULES, MamdaniDrowsinessFIS
    assert MamdaniDrowsinessFIS().rules == RULES
    custom = {**RULES, ("RENDAH", "TERTUTUP"): "NORMAL"}
    assert MamdaniDrowsinessFIS(rules=custom).evaluate(0.05, 0.10).label == "NORMAL"
    assert MamdaniDrowsinessFIS().evaluate(0.05, 0.10).label == "WARNING"
    with pytest.raises(ValueError):
        MamdaniDrowsinessFIS(rules={("RENDAH", "TERBUKA"): "NORMAL"})
