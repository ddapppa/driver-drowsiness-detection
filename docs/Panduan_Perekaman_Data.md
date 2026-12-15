# Panduan Perekaman Data Kantuk

Panduan ini dipakai oleh **operator** (yang menjalankan laptop) dan **subjek** (orang yang direkam). Tujuannya agar semua orang direkam dengan cara yang sama, dan hasilnya memiliki format yang sama dengan data NTHU-DDD.

> **Menjalankan program** (dari folder `SKRIPSI`, dengan environment `skripsi_env` aktif):
>
> ```
> python tools/perekam/rekam_data.py --subjek 101
> ```
>
> Kalau kamera tidak terbuka, coba `--kamera 1` atau `--backend msmf`. Hasil tersimpan di data\raw\self_recorded
>
> | Layar | Tombol |
> |---|---|
> | Menu | **1–4** pilih skenario · **K** ganti kondisi kacamata · **L** latihan 20 detik · **SPASI** mulai rekam · **F** paksa mulai (lewati pemeriksaan) · **Q** keluar |
> | Saat merekam | **ESC** batalkan video ini |
> | Ringkasan | **Y** terima · **U** rekam ulang · **P** paksa terima (hanya jika QC gagal) |
>
> Status semua video tersimpan di `sessions/{subjek}_session.json`, jadi sesi yang terputus bisa dilanjutkan dengan menjalankan program lagi memakai nomor subjek yang sama.

---

## 1. Tujuan Perekaman

1. **Menambah data latih** dengan orang-orang baru. Data NTHU yang dimiliki hanya berasal dari 4 orang.
2. **Menguji sistem real-time secara kuantitatif.** Rekaman dari subjek uji diputar ulang ke sistem, lalu dihitung akurasi, recall, jumlah alarm palsu, dan waktu sampai alarm berbunyi.

---

## 2. Target Data

| Hal | Nilai |
|---|---|
| Durasi per orang | **7 menit** (6 menit isi + 1 menit cadangan untuk rekam ulang) |
| Jumlah video per orang | 8 video (4 skenario × 2 kondisi kacamata) |
| Durasi per video | **45 detik** |
| Jumlah orang | 4 orang pasti (operator + 3 teman), maksimal 6 |
| Nomor subjek | **101, 102, 103, …** (NTHU memakai 001–036, jadi tidak tertukar) |

Perkiraan hasil:

| Jumlah orang | Frame | Sekuens (stride 10) | Dibanding NTHU |
|---|---|---|---|
| 4 | ±43.200 | ±4.300 | ±0,65 : 1 |
| 6 | ±64.800 | ±6.500 | ±1 : 1 |

---

## 3. Peralatan

- Laptop dengan program perekam
- Webcam **EMEET C60E** (kamera yang sama dengan saat demo)
- Kabel USB webcam
- Kacamata biasa (bukan kacamata hitam). Kalau subjek tidak punya kacamata, pinjamkan kacamata lain.
- Meja, kursi, dan lampu ruangan
- Ruang disk kosong minimal **±1 GB per orang**

---

## 4. Persiapan Tempat

```
          [lampu dari depan / atas]
                    ↓
   ┌──────────────────────┐
   │  EMEET di atas layar │  ← sejajar atau sedikit di bawah mata
   │       LAPTOP         │
   └──────────────────────┘
            ↑
       50–70 cm
            ↓
        [ SUBJEK ]  duduk tegak seperti menyetir
```

- **Jarak wajah ke kamera ±50–70 cm.** Program menampilkan kotak panduan di layar; wajah harus berada di dalam kotak itu.
- **Cahaya dari depan atau atas.** Jangan duduk membelakangi jendela atau lampu terang, karena wajah akan gelap.
- **Latar belakang polos** kalau memungkinkan, dan tidak ada orang lain yang terlihat di kamera.
- **Tidak ada topi, masker, atau rambut yang menutupi mata.**

---

## 5. Pembagian Peran

| Peran | Tugas |
|---|---|
| **Operator** | Menyiapkan tempat, mengisi data subjek di program, menekan tombol mulai, memantau layar, memutuskan rekam ulang |
| **Subjek** | Duduk menghadap kamera dan mengikuti instruksi di layar serta bunyi bip |

Operator boleh ikut **membacakan instruksi dengan suara** sebagai bantuan. Suara tidak ikut direkam; yang disimpan hanya gambar.

---

## 6. Alur Satu Sesi (±20 menit per orang)

| Langkah | Kegiatan | Waktu |
|---|---|---|
| 1 | Menyiapkan tempat dan memasang webcam | 3 menit |
| 2 | Menjelaskan tujuan dan arti bunyi bip ke subjek; menunjukkan contoh gambar NTHU tiap skenario | 3 menit |
| 3 | Pemeriksaan otomatis program (kamera, wajah, cahaya) dan latihan 20 detik (tidak disimpan) | 2 menit |
| 4 | **Rekam 4 video tanpa kacamata** (`noglasses`) | ±3 menit + istirahat |
| 5 | Subjek memakai kacamata, lalu pemeriksaan otomatis ulang | 1 menit |
| 6 | **Rekam 4 video dengan kacamata** (`glasses`) | ±3 menit + istirahat |
| 7 | Cek ringkasan kualitas, rekam ulang video yang gagal | ±5 menit |

**Di antara video, rekaman berhenti.** Subjek boleh istirahat selama yang diperlukan. Video berikutnya baru dimulai saat subjek siap dan operator menekan tombol mulai.

---

## 7. Arti Tampilan Layar dan Bunyi Bip

**Di layar:**
- Instruksi yang sedang berjalan (huruf besar)
- Hitungan mundur sisa waktu instruksi
- Aba-aba **"Berikutnya: … 3, 2, 1"** muncul 3 detik sebelum instruksi berganti

**Bunyi bip** (penting saat mata diminta tertutup, karena subjek tidak bisa melihat layar):

| Bunyi | Arti |
|---|---|
| **1 bip** | Instruksi baru dimulai. Lihat layar (kalau mata terbuka) |
| **2 bip** | Boleh membuka mata / kembali normal |
| **3 bip** | Video selesai, rekaman berhenti |

**Tidak ada jeda di tengah video.** Subjek langsung berganti ke instruksi berikutnya saat bip berbunyi. Setengah detik pertama setelah label berganti akan dibuang otomatis oleh program, jadi tidak apa-apa kalau reaksi subjek sedikit terlambat.

---

## 8. Naskah Empat Skenario

Setiap skenario berdurasi **45 detik**. Porsi label disamakan dengan data NTHU.

### 8.1 `nonsleepyCombination`: berkendara normal (target 0% kantuk)

| Detik | Instruksi | Label |
|---|---|---|
| 0–10 | Lihat ke depan, kedip seperti biasa | notdrowsy |
| 10–18 | Menoleh pelan ke kiri dan kanan, seperti melihat spion | notdrowsy |
| 18–28 | Berbicara, seperti mengobrol dengan penumpang | notdrowsy |
| 28–36 | Tersenyum dan tertawa kecil | notdrowsy |
| 36–45 | Lihat ke depan, kedip seperti biasa | notdrowsy |

Porsi kantuk: **0%**.

### 8.2 `sleepyCombination`: mengantuk berat (target ±88% kantuk)

| Detik | Instruksi | Label |
|---|---|---|
| 0–5 | Lihat ke depan, normal | notdrowsy |
| 5–17 | Mata sayu, kedip pelan | drowsy |
| 17–22 | Tutup mata, tahan (tunggu 2 bip) | drowsy |
| 22–33 | Mata berat, kepala perlahan turun | drowsy |
| 33–38 | Tutup mata, tahan (tunggu 2 bip) | drowsy |
| 38–45 | Kedip lambat, mata sayu | drowsy |

Porsi kantuk: 40 dari 45 detik = **±89%**.

### 8.3 `slowBlinkWithNodding`: kedip lambat sambil mengangguk (target ±72% kantuk)

| Detik | Instruksi | Label |
|---|---|---|
| 0–6 | Lihat ke depan, normal | notdrowsy |
| 6–20 | Kedip sangat lambat sambil kepala mengangguk pelan | drowsy |
| 20–26 | Tersadar, duduk tegak, lihat ke depan | notdrowsy |
| 26–45 | Kedip sangat lambat sambil kepala mengangguk pelan | drowsy |

Porsi kantuk: 33 dari 45 detik = **±73%**.

### 8.4 `yawning`: menguap (target ±71% kantuk)

| Detik | Instruksi | Label |
|---|---|---|
| 0–6 | Lihat ke depan, normal | notdrowsy |
| 6–18 | Menguap dua kali, mata ikut menyipit | drowsy |
| 18–25 | Kembali normal, lihat ke depan | notdrowsy |
| 25–45 | Menguap berulang, mata sayu di antara kuapan | drowsy |

Porsi kantuk: 32 dari 45 detik = **±71%**.

### 8.5 Urutan rekaman per kondisi kacamata

1. `nonsleepyCombination`
2. `yawning`
3. `slowBlinkWithNodding`
4. `sleepyCombination`

Urutan ini dari yang paling ringan ke yang paling berat, supaya subjek tidak cepat lelah di awal.

---

## 9. Tips Akting untuk Subjek

- **Lihat contoh gambar NTHU** untuk tiap skenario sebelum merekam, lalu tiru gayanya.
- **Jangan berlebihan.** Kantuk sungguhan terlihat pelan dan berat, bukan dramatis.
- **Kedip lambat** berarti kelopak turun perlahan (±1 detik), tertutup sebentar, lalu naik perlahan.
- **Mata sayu** berarti kelopak setengah turun, pandangan kosong.
- **Anggukan** berarti kepala turun perlahan seperti tertidur, lalu tersentak naik sedikit.
- **Tetap menghadap kamera.** Menoleh hanya saat instruksi memintanya.
- **Saat "lihat ke depan", pandang lensa kamera, jangan layar laptop.** Layar ada di bawah kamera, jadi membaca layar membuat pandangan menunduk dan mata terlihat setengah tertutup, padahal labelnya "normal". Supaya subjek tidak perlu membaca layar, **operator membacakan setiap instruksi dengan suara** (lihat Bagian 5). Subjek cukup melirik layar sesekali.

---

## 10. Pemeriksaan Kualitas

**Sebelum merekam**, program memeriksa hal berikut dan tidak akan mulai kalau ada yang gagal:

| Pemeriksaan | Syarat |
|---|---|
| Kecepatan kamera | 29–31 FPS |
| Wajah terdeteksi | Lebih dari 95% frame |
| Posisi wajah | Di dalam kotak panduan |
| Pencahayaan | Wajah tidak terlalu gelap atau silau |

**Setelah setiap video**, program menampilkan ringkasan. **Rekam ulang video itu** jika:
- FPS rata-rata di bawah 29
- Wajah terdeteksi kurang dari 95%
- Subjek salah mengikuti instruksi (misalnya tertawa saat diminta menutup mata)
- Ada orang lain masuk ke kamera

Rekam ulang hanya untuk video yang gagal, bukan seluruh sesi.

---

## 11. Hasil Rekaman

Program menyimpan hasil ke folder berikut:

```
self_recorded/
├── raw_video/      ← video asli berwarna, untuk uji real-time
│   └── 101_noglasses_sleepyCombination.avi
├── labels/         ← label setiap frame
│   └── 101_noglasses_sleepyCombination.csv
├── frames/         ← format sama dengan NTHU, untuk training
│   ├── drowsy/
│   │   └── 101_noglasses_sleepyCombination_452_drowsy.jpg
│   └── notdrowsy/
│       └── 101_noglasses_sleepyCombination_0_notdrowsy.jpg
└── sessions/       ← catatan sesi (kamera, FPS, tanggal)
    └── 101_session.json
```

**Format nama frame** sama persis dengan NTHU:

```
{subjek}_{kacamata}_{skenario}_{nomorframe}_{label}.jpg
```

| Bagian | Isi |
|---|---|
| subjek | 101, 102, … |
| kacamata | `glasses` atau `noglasses` |
| skenario | `nonsleepyCombination`, `sleepyCombination`, `slowBlinkWithNodding`, `yawning` |
| nomorframe | Mulai dari 0, berurutan |
| label | `drowsy` atau `notdrowsy` |

**Format gambar** sama dengan NTHU: 640 × 480 piksel, hitam-putih (grayscale).

---

## 12. Setelah Sesi Selesai

1. Pastikan ringkasan kualitas semua 8 video berstatus lulus.
2. **Salin folder `self_recorded/` ke hard disk lain atau cloud** sebagai cadangan.
3. Isi tabel daftar subjek di bawah.
4. Data tidak diubah manual. Folder ini langsung dipakai notebook pemrosesan (split, crop mata, fitur, sekuens).

---

## 13. Daftar Subjek

| ID | Inisial | Punya kacamata sendiri? | Tanggal rekam | Lokasi | Kamera | Status | Catatan |
|---|---|---|---|---|---|---|---|
| 101 | | | | | EMEET C60E | | |
| 102 | | | | | EMEET C60E | | |
| 103 | | | | | EMEET C60E | | |
| 104 | | | | | EMEET C60E | | |
| 105 | | | | | | | opsional |
| 106 | | | | | | | opsional |

Pembagian subjek untuk training, validasi, dan pengujian ditentukan setelah semua rekaman terkumpul. **Satu orang hanya boleh masuk satu kelompok.**

---

## 14. Merekam di Rumah (khusus subjek opsional)

Untuk subjek yang tidak bisa didatangi:

- Program dikirim dalam bentuk **file `.exe`**, jadi tidak perlu menginstal Python.
- Subjek mengikuti panduan ini sendiri, termasuk menyiapkan tempat (Bagian 4).
- Pemeriksaan FPS otomatis tetap berjalan. Kalau kamera tidak mencapai 29–31 FPS, rekaman tidak bisa dimulai.
- Data dari kamera selain EMEET **hanya dipakai untuk training**, bukan untuk pengujian real-time.

---

## 15. Masalah Umum

| Masalah | Solusi |
|---|---|
| FPS di bawah 29 | Tutup aplikasi lain, pakai port USB 3.0, tambah cahaya ruangan (kamera melambat di tempat gelap) |
| Wajah tidak terdeteksi | Majukan atau mundurkan kursi sampai wajah masuk kotak panduan, tambah cahaya dari depan |
| Kacamata memantulkan cahaya | Ubah sudut lampu atau miringkan sedikit layar laptop |
| Subjek tertawa atau salah instruksi | Rekam ulang video itu saja |
| Disk hampir penuh | Pindahkan hasil sesi sebelumnya ke penyimpanan lain |
