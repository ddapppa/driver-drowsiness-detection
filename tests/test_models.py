"""
Tes src/drowsiness/models.py.

Jalankan dari folder SKRIPSI:  pytest tests/test_models.py -v
Tes yang butuh checkpoint (models/mrl/) atau data MRL (data/processed/mrl_split/)
otomatis dilewati (skip) jika file tidak ada.
"""

import cv2
import numpy as np
import pytest
import torch

from drowsiness.config import MRL_MODELS_DIR, MRL_SPLIT_DIR
from drowsiness.models import (BACKBONE_NAMES, CLASS_NAMES, DROWSY_INDEX, FEATURE_DIM,
                               SELECTED_SEEDS, DrowsinessLSTM, build_backbone, checkpoint_path,
                               extract_features, load_backbone, load_lstm, save_lstm)
from drowsiness.preprocessing import normalize_eye

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _random_images(n=2):
    torch.manual_seed(0)
    return torch.randn(n, 3, 224, 224)


def _last_layer(model):
    head = model.classifier if hasattr(model, "classifier") else model.model.classifier
    return head[-1]


# ── Arsitektur (tanpa checkpoint) ────────────────────────────
@pytest.mark.parametrize("name", BACKBONE_NAMES)
def test_output_shapes(name):
    """Keluaran klasifikasi [B, 2] dan fitur [B, 512]."""
    model = build_backbone(name).eval()
    x = _random_images()
    with torch.no_grad():
        assert model(x).shape == (2, 2)
    assert extract_features(model, x).shape == (2, FEATURE_DIM)


@pytest.mark.parametrize("name", BACKBONE_NAMES)
def test_features_are_input_of_last_layer(name):
    """Fitur 512 = input lapisan terakhir: Linear terakhir(fitur) harus sama dengan logits."""
    model = build_backbone(name).eval()
    x = _random_images()
    with torch.no_grad():
        logits = model(x)
        feats = model.forward_features(x)
        torch.testing.assert_close(_last_layer(model)(feats), logits)
    assert (feats >= 0).all(), "Fitur diambil setelah ReLU, jadi tidak boleh negatif"


def test_extract_features_requires_eval_mode():
    model = build_backbone("cnn_basic").train()
    with pytest.raises(RuntimeError):
        extract_features(model, _random_images())


def test_unknown_backbone_rejected():
    with pytest.raises(ValueError):
        build_backbone("resnet")
    with pytest.raises(ValueError):
        checkpoint_path("resnet")


# ── Checkpoint ───────────────────────────────────────────────
def test_checkpoint_path_uses_selected_seed():
    assert checkpoint_path("swin") == MRL_MODELS_DIR / "SWIN" / "seed_0" / "SWIN_BEST.pth"
    assert checkpoint_path("mobilenet").parent.name == f"seed_{SELECTED_SEEDS['mobilenet']}"
    assert checkpoint_path("vgg19", seed=42).parent.name == "seed_42"


def test_strict_load_rejects_mismatched_weights(tmp_path):
    """Bobot yang tidak cocok harus error, bukan diam-diam diisi acak (masalah strict=False)."""
    state = build_backbone("cnn_basic").state_dict()
    del state["classifier.4.bias"]
    bad = tmp_path / "bad.pth"
    torch.save(state, bad)
    with pytest.raises(RuntimeError):
        load_backbone("cnn_basic", checkpoint=bad)


@pytest.mark.parametrize("name", BACKBONE_NAMES)
def test_selected_checkpoint_loads_strict(name):
    path = checkpoint_path(name)
    if not path.exists():
        pytest.skip(f"Checkpoint tidak ada: {path}")
    model = load_backbone(name)
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())


def _mrl_test_batch(per_class=20):
    """Gambar test MRL, diproses sama dengan val_test_transform notebook 03 (Resize 224 + Normalize)."""
    images, labels = [], []
    for label, cls in enumerate(CLASS_NAMES):
        files = sorted((MRL_SPLIT_DIR / "test" / cls).glob("*.png"))
        step = max(1, len(files) // per_class)
        for f in files[::step][:per_class]:  # tersebar ke banyak subjek, selalu sama
            rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
            images.append(normalize_eye(rgb))
            labels.append(label)
    return torch.from_numpy(np.stack(images)), torch.tensor(labels)


@pytest.mark.parametrize("name", BACKBONE_NAMES)
def test_selected_checkpoint_classifies_mrl_test(name):
    """Bukti bobot termuat benar: model terpilih mengenali mata terbuka/tertutup (≥ 85% dari 40 gambar)."""
    path = checkpoint_path(name)
    if not path.exists() or not (MRL_SPLIT_DIR / "test").exists():
        pytest.skip("Checkpoint atau data test MRL tidak ada")
    images, labels = _mrl_test_batch()
    model = load_backbone(name, device=DEVICE)
    with torch.no_grad():
        pred = model(images.to(DEVICE)).argmax(dim=1).cpu()
    accuracy = (pred == labels).float().mean().item()
    assert accuracy >= 0.85, f"{name}: akurasi {accuracy:.2%} — bobot mungkin tidak termuat benar"


# ── LSTM kantuk (notebook 09) ────────────────────────────────
def _random_sequences(n=4, t=30):
    torch.manual_seed(1)
    return torch.randn(n, t, FEATURE_DIM) * 2 + 0.5


@pytest.mark.parametrize("num_layers,use_attention", [(1, True), (2, True), (2, False)])
def test_lstm_output_shapes(num_layers, use_attention):
    model = DrowsinessLSTM(hidden_dim=64, num_layers=num_layers, use_attention=use_attention).eval()
    x = _random_sequences()
    logits, weights = model(x, return_attention=True)
    assert logits.shape == (4, 2)
    if use_attention:
        assert weights.shape == (4, 30)
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(4))
    else:
        assert weights is None


def test_lstm_is_unidirectional():
    """BiLSTM tidak dipakai (keputusan 7 Okt)."""
    assert not DrowsinessLSTM(hidden_dim=32).lstm.bidirectional


def test_lstm_predict_proba_is_drowsy_probability():
    model = DrowsinessLSTM(hidden_dim=32).eval()
    x = _random_sequences()
    p = model.predict_proba(x)
    torch.testing.assert_close(p, torch.softmax(model(x), dim=1)[:, DROWSY_INDEX])
    assert ((p >= 0) & (p <= 1)).all()


def test_lstm_predict_proba_requires_eval_mode():
    with pytest.raises(RuntimeError):
        DrowsinessLSTM(hidden_dim=32).train().predict_proba(_random_sequences())


def test_lstm_normalization_is_inside_model():
    """Model dengan mean/std tersimpan = model tanpa normalisasi yang diberi input sudah dinormalisasi."""
    torch.manual_seed(0)
    model = DrowsinessLSTM(hidden_dim=32).eval()
    x = _random_sequences()
    mean, std = x.reshape(-1, FEATURE_DIM).mean(0), x.reshape(-1, FEATURE_DIM).std(0)
    plain = DrowsinessLSTM(hidden_dim=32).eval()
    plain.load_state_dict(model.state_dict())          # mean 0, std 1
    model.set_normalization(mean, std)
    torch.testing.assert_close(model(x), plain((x - mean) / std))


def test_lstm_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = DrowsinessLSTM(hidden_dim=48, num_layers=1, fc_activation="gelu").eval()
    model.set_normalization(torch.full((FEATURE_DIM,), 0.3), torch.full((FEATURE_DIM,), 2.0))
    path = tmp_path / "lstm.pth"
    save_lstm(model, path, backbone="swin", experiment="B", seed=42, val_f1_macro=0.81)
    loaded = load_lstm(path)
    x = _random_sequences()
    torch.testing.assert_close(loaded(x), model(x))
    assert loaded.config == model.config
    assert loaded.info["backbone"] == "swin" and loaded.info["seed"] == 42
    assert not any(p.requires_grad for p in loaded.parameters())


def test_lstm_unknown_activation_rejected():
    with pytest.raises(ValueError):
        DrowsinessLSTM(fc_activation="tanh")
