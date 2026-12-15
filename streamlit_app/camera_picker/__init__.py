"""Menu "Jenis kamera" di halaman Demo: membaca daftar kamera di browser lalu memilih kamera bawaan / webcam eksternal.

Komponen dideklarasikan di modul ini (bukan di app.py) karena app_mac.py menjalankan app.py lewat exec(),
dan declare_component() butuh modul Python yang nyata.
"""
import os

import streamlit.components.v1 as components

_component = components.declare_component(
    "camera_picker", path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend"))

_CAM_BUILTIN = ("facetime", "built-in", "builtin", "integrated", "internal", "truevision", "bawaan")
_CAM_SKIP = ("virtual", "obs", "desk view", "iphone", "ipad", "continuity", "snap camera")


def list_cameras(key: str = "camera_picker"):
    """Daftar kamera dari browser: {'ok': bool, 'cameras': [{'id', 'label'}]}; None sebelum browser menjawab."""
    return _component(key=key, default=None)


def pick_camera(choice: str, cameras: list):
    """Pilih kamera dari daftar browser. Kamera bawaan dikenali dari namanya (mis. 'FaceTime HD Camera');
    jika tidak ada nama khas, kamera pertama di daftar dianggap bawaan (urutan browser di laptop).
    Kembali: dict {'id', 'label'} atau None (pakai kamera bawaan browser)."""
    cams = [c for c in cameras if c.get("label") and not any(k in c["label"].lower() for k in _CAM_SKIP)]
    if not cams:
        return None
    builtin = [c for c in cams if any(k in c["label"].lower() for k in _CAM_BUILTIN)]
    if not builtin and len(cams) >= 2:
        builtin = cams[:1]
    external = [c for c in cams if c not in builtin]
    if choice == "Webcam eksternal":
        return external[0] if external else None
    return builtin[0] if builtin else cams[0]
