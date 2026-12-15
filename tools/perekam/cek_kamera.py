# ============================================================
#  cek_kamera.py  —  Mencari pengaturan kamera yang memberi 30 FPS
# ============================================================
# CARA PAKAI (tutup EMEET Studio / aplikasi kamera lain dulu):
#   python tools/perekam/cek_kamera.py
#   python tools/perekam/cek_kamera.py --kamera 1
#
# Setiap kombinasi backend × resolusi dibuka ±4 detik, lalu FPS asli
# diukur dari waktu tangkap frame. Kombinasi dengan FPS 29–31 bisa
# langsung dipakai di rekam_data.py (perintahnya dicetak di akhir).
# ============================================================

import argparse
import sys
import time

import cv2

BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
RESOLUTIONS = [(640, 480), (1280, 720), (1920, 1080)]
MEASURE_S = 3.0
WARMUP_S = 1.0


def measure(index, backend_name, w, h, mjpg):
    cap = cv2.VideoCapture(index, BACKENDS[backend_name])
    if not cap.isOpened():
        return None
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, 30)
    actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    t_end_warm = time.perf_counter() + WARMUP_S
    while time.perf_counter() < t_end_warm:
        cap.read()

    times = []
    t_end = time.perf_counter() + MEASURE_S
    while time.perf_counter() < t_end:
        ok, _ = cap.read()
        if ok:
            times.append(time.perf_counter())
    cap.release()
    if len(times) < 2:
        return actual, 0.0
    return actual, (len(times) - 1) / (times[-1] - times[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kamera", type=int, default=0)
    args = p.parse_args()

    print("Mengukur FPS asli. Pastikan wajah di depan kamera dan ruangan terang.\n")
    print(f"{'backend':8s} {'MJPG':5s} {'diminta':>11s} {'didapat':>11s} {'FPS':>6s}")
    print("-" * 46)
    good = []
    for backend in BACKENDS:
        for mjpg in (True, False):
            for w, h in RESOLUTIONS:
                res = measure(args.kamera, backend, w, h, mjpg)
                if res is None:
                    print(f"{backend:8s} {'ya' if mjpg else '-':5s} {w}x{h:<6d} {'gagal buka':>11s}")
                    continue
                (aw, ah), fps = res
                mark = "  <-- OK" if 29 <= fps <= 31 else ""
                print(f"{backend:8s} {'ya' if mjpg else '-':5s} {w}x{h:<6d} {aw}x{ah:<6d} {fps:6.1f}{mark}")
                if mark:
                    good.append((backend, w, h, mjpg))

    print()
    if not good:
        print("Tidak ada kombinasi yang mencapai 30 FPS.")
        print("Coba: tambah cahaya ruangan, matikan backlight compensation di EMEET Studio,")
        print("lalu jalankan skrip ini lagi.")
        sys.exit(1)

    backend, w, h, mjpg = good[0]
    print("Pengaturan yang bisa dipakai:")
    for b, gw, gh, gm in good:
        print(f"  - {b} {gw}x{gh}{'' if gm else ' (tanpa MJPG)'}")
    print("\nJalankan perekam dengan:")
    print(f"  python tools/perekam/rekam_data.py --subjek 101 --backend {backend} --lebar {w} --tinggi {h}")
    if not mjpg:
        print("  (catatan: kombinasi ini OK tanpa MJPG — kabari saya, perekam perlu disesuaikan)")


if __name__ == "__main__":
    main()
