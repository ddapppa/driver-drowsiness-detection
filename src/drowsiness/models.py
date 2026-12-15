"""
models.py — Arsitektur model yang WAJIB sama di notebook dan aplikasi.

Isi:
1. Empat backbone klasifikasi mata (MRL), disalin PERSIS dari notebook
   `03_Model_MRL_V2.ipynb` agar nama bobot (state_dict) cocok 100% dan bisa
   dimuat dengan strict=True (tidak ada bobot yang diam-diam terlewat).
     - SimpleCNN            (CNN Basic)
     - MobileNetDrowsiness  (MobileNet V3 Small)
     - VGG19Drowsiness      (VGG19-BN)
     - SwinDrowsiness       (Swin Tiny)
2. Fitur per frame untuk LSTM (notebook 07): vektor 512 angka dari kepala
   klasifikasi = Linear(→512) + ReLU (Dropout tidak aktif saat eval).
   Diambil lewat `forward_features`, sama untuk keempat backbone.
3. Pemuat checkpoint hasil notebook 03: `models/mrl/{MODEL}/seed_{s}/{MODEL}_BEST.pth`,
   dengan seed terpilih dari val loss terendah (Rencana, log 4 Okt).

4. LSTM kantuk (notebook 09): `DrowsinessLSTM` satu arah + Additive Attention,
   mean/std normalisasi tersimpan di dalam model; `save_lstm` / `load_lstm`.

Contoh:
    from drowsiness.models import load_backbone, extract_features, load_lstm
    model = load_backbone("swin", device="cuda")      # seed terpilih otomatis
    feats = extract_features(model, images)           # [B, 512]
    lstm = load_lstm("models/lstm/.../SWIN_LSTM.pth")
    p_drowsy = lstm.predict_proba(seq)                # seq [B, 30, 512] → [B]
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

FEATURE_DIM = 512                      # panjang vektor fitur per mata (input LSTM)
CLASS_NAMES = ("Open-Eyes", "Close-Eyes")  # konvensi MRL: 0 = terbuka, 1 = tertutup

BACKBONE_NAMES = ("cnn_basic", "mobilenet", "vgg19", "swin")

# Nama folder checkpoint di models/mrl/
CHECKPOINT_DIRNAMES = {
    "cnn_basic": "CNN_BASIC",
    "mobilenet": "MOBILENET",
    "vgg19": "VGG19",
    "swin": "SWIN",
}

# Seed terpilih per backbone: val loss terendah, BUKAN dari test (Rencana, log 4 Okt)
SELECTED_SEEDS = {
    "cnn_basic": 0,
    "mobilenet": 1,
    "vgg19": 0,
    "swin": 0,
}


def _head_features(classifier: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """Kepala 'Fair 512': Dropout → Linear(→512) → ReLU → Dropout. Return [B, 512]."""
    return classifier[3](classifier[2](classifier[1](classifier[0](x))))


# ── 1. CNN BASIC ─────────────────────────────────────────────
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x

    def forward_features(self, x):
        """Vektor 512: Flatten → Linear(128→512) → ReLU → Dropout."""
        x = self.gap(self.features(x))
        return self.classifier[3](self.classifier[2](self.classifier[1](self.classifier[0](x))))


# ── 2. MOBILENET V3 SMALL ────────────────────────────────────
class MobileNetDrowsiness(nn.Module):
    def __init__(self, num_classes=2, pretrained=False):
        super(MobileNetDrowsiness, self).__init__()
        from torchvision import models
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.model = models.mobilenet_v3_small(weights=weights)

        n_features = self.model.classifier[0].in_features  # 576

        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(n_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)

    def forward_features(self, x):
        x = torch.flatten(self.model.avgpool(self.model.features(x)), 1)
        return _head_features(self.model.classifier, x)


# ── 3. VGG19-BN ──────────────────────────────────────────────
class VGG19Drowsiness(nn.Module):
    def __init__(self, num_classes=2, pretrained=False):
        super(VGG19Drowsiness, self).__init__()
        from torchvision import models
        weights = models.VGG19_BN_Weights.DEFAULT if pretrained else None
        self.model = models.vgg19_bn(weights=weights)

        n_features = self.model.classifier[0].in_features  # 512 * 7 * 7 = 25088

        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(n_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)

    def forward_features(self, x):
        x = torch.flatten(self.model.avgpool(self.model.features(x)), 1)
        return _head_features(self.model.classifier, x)


# ── 4. SWIN TRANSFORMER (TINY) ───────────────────────────────
class SwinDrowsiness(nn.Module):
    def __init__(self, num_classes=2, pretrained=False):
        super(SwinDrowsiness, self).__init__()
        import timm
        self.backbone = timm.create_model('swin_tiny_patch4_window7_224', pretrained=pretrained, num_classes=0)
        n_features = self.backbone.num_features  # 768
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(n_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output

    def forward_features(self, x):
        return _head_features(self.classifier, self.backbone(x))


_BACKBONE_CLASSES = {
    "cnn_basic": SimpleCNN,
    "mobilenet": MobileNetDrowsiness,
    "vgg19": VGG19Drowsiness,
    "swin": SwinDrowsiness,
}


def build_backbone(name: str, pretrained: bool = False) -> nn.Module:
    """
    Buat arsitektur kosong. pretrained=False: bobot ImageNet tidak diunduh,
    karena bobot MRL dimuat dari checkpoint (lihat load_backbone).
    """
    if name not in _BACKBONE_CLASSES:
        raise ValueError(f"Backbone '{name}' tidak dikenal. Pilihan: {BACKBONE_NAMES}")
    if name == "cnn_basic":
        return SimpleCNN()
    return _BACKBONE_CLASSES[name](pretrained=pretrained)


def checkpoint_path(name: str, seed: int | None = None, models_dir: str | Path | None = None) -> Path:
    """Path checkpoint MRL. seed=None → seed terpilih (SELECTED_SEEDS)."""
    if name not in CHECKPOINT_DIRNAMES:
        raise ValueError(f"Backbone '{name}' tidak dikenal. Pilihan: {BACKBONE_NAMES}")
    if models_dir is None:
        from drowsiness.config import MRL_MODELS_DIR
        models_dir = MRL_MODELS_DIR
    seed = SELECTED_SEEDS[name] if seed is None else seed
    dirname = CHECKPOINT_DIRNAMES[name]
    return Path(models_dir) / dirname / f"seed_{seed}" / f"{dirname}_BEST.pth"


def load_backbone(name: str, seed: int | None = None, checkpoint: str | Path | None = None,
                  device: str | torch.device = "cpu") -> nn.Module:
    """
    Muat backbone + bobot MRL, mode eval, semua parameter dibekukan.
    strict=True: kalau ada satu saja bobot yang tidak cocok, langsung error
    (tidak seperti strict=False yang diam-diam mengisi bobot acak).
    """
    path = Path(checkpoint) if checkpoint is not None else checkpoint_path(name, seed)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}")

    model = build_backbone(name, pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)

    for p in model.parameters():
        p.requires_grad = False
    return model.to(device).eval()


@torch.no_grad()
def extract_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """
    Fitur 512 per gambar mata. images: [B, 3, 224, 224] yang sudah dinormalisasi
    (preprocessing.normalize_eye). Return [B, 512] di device yang sama.
    """
    if model.training:
        raise RuntimeError("Model harus dalam mode eval (model.eval()) agar Dropout tidak aktif")
    return model.forward_features(images)


# ============================================================
#  LSTM KANTUK (notebook 09)
# ============================================================
# Input: sekuens 30 frame × 512 fitur (rata-rata mata kiri + kanan, notebook 08).
# LSTM satu arah (BiLSTM tidak dipakai, keputusan 7 Okt).
# Label: 0 = drowsy, 1 = notdrowsy (sama dengan notebook 07_B/08).

DROWSY_INDEX = 0
LSTM_LABEL_MAP = {"drowsy": 0, "notdrowsy": 1}

_ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "elu": nn.ELU}


class AdditiveAttention(nn.Module):
    """
    Additive (Bahdanau) attention: skor e_t = v^T tanh(W h_t), bobot = softmax(e),
    konteks = Σ bobot_t × h_t. Input [B, T, H] → konteks [B, H], bobot [B, T].
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, lstm_out: torch.Tensor):
        scores = self.v(torch.tanh(self.attn(lstm_out))).squeeze(-1)    # [B, T]
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)  # [B, H]
        return context, weights


class DrowsinessLSTM(nn.Module):
    """
    Z-score (mean/std data train, disimpan di dalam model) → LayerNorm → LSTM (satu arah; dua arah
    hanya sebagai opsi halaman Pelatihan aplikasi) → Additive Attention (atau output frame terakhir)
    → kepala klasifikasi.

    Mean/std normalisasi disimpan sebagai buffer, sehingga ikut tersimpan di checkpoint
    dan aplikasi tidak mungkin lupa menormalisasi.
    """

    def __init__(self, input_dim: int = FEATURE_DIM, hidden_dim: int = 256, num_layers: int = 2,
                 num_classes: int = 2, use_attention: bool = True, lstm_dropout: float = 0.3,
                 fc_dropout: float = 0.5, fc_hidden: int = 128, fc_activation: str = "relu",
                 bidirectional: bool = False):
        super().__init__()
        if fc_activation not in _ACTIVATIONS:
            raise ValueError(f"Aktivasi '{fc_activation}' tidak dikenal. Pilihan: {list(_ACTIVATIONS)}")
        self.config = dict(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers,
                           num_classes=num_classes, use_attention=use_attention,
                           lstm_dropout=lstm_dropout, fc_dropout=fc_dropout,
                           fc_hidden=fc_hidden, fc_activation=fc_activation)
        if bidirectional:   # hanya disimpan jika dipakai → checkpoint lama tetap identik
            self.config["bidirectional"] = True
        out_dim = hidden_dim * (2 if bidirectional else 1)

        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))

        self.input_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers,
                            batch_first=True, dropout=lstm_dropout if num_layers > 1 else 0.0,
                            bidirectional=bidirectional)
        self.attention = AdditiveAttention(out_dim) if use_attention else None
        self.classifier = nn.Sequential(
            nn.Dropout(fc_dropout),
            nn.Linear(out_dim, fc_hidden),
            _ACTIVATIONS[fc_activation](),
            nn.Dropout(fc_dropout * 0.5),
            nn.Linear(fc_hidden, num_classes),
        )

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor):
        """Isi mean/std z-score dari data TRAIN saja (std dijaga minimal 1e-8)."""
        self.feat_mean.copy_(mean.to(self.feat_mean))
        self.feat_std.copy_(std.to(self.feat_std).clamp(min=1e-8))

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """x: [B, T, 512] fitur mentah (belum dinormalisasi). Return logits [B, 2]."""
        x = (x - self.feat_mean) / self.feat_std
        lstm_out, _ = self.lstm(self.input_norm(x))
        if self.attention is not None:
            context, weights = self.attention(lstm_out)
        else:
            context, weights = lstm_out[:, -1, :], None
        logits = self.classifier(context)
        return (logits, weights) if return_attention else logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Probabilitas kantuk [B] (input 1 fuzzy). Model harus mode eval."""
        if self.training:
            raise RuntimeError("Model harus dalam mode eval (model.eval()) agar Dropout tidak aktif")
        return torch.softmax(self(x), dim=1)[:, DROWSY_INDEX]


def save_lstm(model: DrowsinessLSTM, path: str | Path, **info):
    """Simpan konfigurasi + bobot (termasuk mean/std normalisasi) + info tambahan (angka/teks)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), "info": info}, path)


def load_lstm(path: str | Path, device: str | torch.device = "cpu") -> DrowsinessLSTM:
    """Muat LSTM dari save_lstm (strict=True), mode eval, parameter dibekukan."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = DrowsinessLSTM(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    for p in model.parameters():
        p.requires_grad = False
    model.info = ckpt.get("info", {})
    return model.to(device).eval()
