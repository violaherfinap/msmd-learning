# Handoff MSMD: Preprocessing + Training

Panduan ini untuk teman yang akan memakai artefak preprocessing, lalu menjalankan
metodologi **Training Task 1 dan Task 2 sampai evaluasi**. Kode training ada di
repo ini:

- `notebooks/05_task1_experiments.ipynb` — Task 1 C1-C4.
- `notebooks/06_task2_experiments.ipynb` — Task 2 C1-C4.
- `scripts/run_task2_configs.py` — runner Task 2 C1-C4 satu perintah.
- `reports/experiments/` — laporan dan artefak hasil acuan.

> Penting: file tensor `data/processed/*.npy` / `*.npz` dan folder
> `checkpoints/` **tidak** masuk Git. Artefak data diambil dari GitHub Release
> atau folder `dist/`. Checkpoint dibuat ulang dengan notebook training.

## 1. Yang diterima

Dataset pilot:

- 25 piece terpilih.
- 24 piece usable.
- 96 performance usable.
- 18.813 crop notehead.
- 46.522 window audio.
- 232.610 pair Task 1.
- 186.088 window Task 2.

Data besar ada di `data/processed/`, tetapi file `.npy`/`.npz` tidak masuk Git.
Distribusinya lewat GitHub Release atau folder `dist/`.

Hasil training acuan (berkas kecil) ada di `reports/experiments/`:

- `T1-C1_seed42/` … `T1-C4_seed42/` — metrik, history, config, figure.
- `T2-C1_seed42/` … `T2-C4_seed42/` — metrik, history, config, figure.
- `task1_comparison.md`, `task2_config_comparison.md`, `EXPERIMENT_REPORT.md`.

Checkpoint `best.pt` **tidak** ikut Git; buat ulang lewat notebook (bagian 13-15).

Yang **tidak** diperlukan:

- dataset mentah 18 GB,
- regenerate preprocessing (kecuali memang ingin mengulang pipeline),
- notebook/HTML lama (arsip di branch `01-preprocessing`).

## 2. Prasyarat

- Python 3.11 (dipakai untuk hasil acuan; pipeline preprocessing juga diuji di
  Python 3.14).
- Git.
- Ruang disk sekitar 5 GB jika zip dan hasil ekstrak disimpan bersamaan.
- GPU opsional; CPU masih bisa untuk model kecil pada 25 piece. Task 1 acuan
  dijalankan di CPU (±28 menit untuk C1). Task 2 C2-C4 memakai GPU.
- PyTorch/torchvision belum ada di `requirements.txt`; training perlu
  memasangnya terpisah.
- Runner notebook butuh `nbformat` dan `nbclient` (plus kernel Jupyter).

## 3. Ambil source code

```powershell
git clone https://github.com/violaherfinap/msmd-learning.git
cd msmd-learning
```

Pakai branch yang memuat notebook training dan runner:

```powershell
git checkout main
```

Kalau branch `main` belum memuat `notebooks/05_task1_experiments.ipynb`,
`notebooks/06_task2_experiments.ipynb`, dan `scripts/run_task2_configs.py`,
minta branch kerja terbaru ke pemilik repo (mis. `feature/final-config`).
Kalau repo private, minta akses collaborator.

## 4. Download artefak

Kalau Release sudah diupload:

```text
https://github.com/violaherfinap/msmd-learning/releases/tag/preproc-v1
```

Asset:

- `preproc-v1-core.zip`
- `preproc-v1-task1.zip`
- `preproc-v1-task2.zip`
- `preproc-v1-meta.zip`
- `SHA256SUMS.txt`

Kalau Release belum ada, minta folder `dist/` dari pemilik repo.

## 5. Extract

Cara yang disarankan: jalankan dari root repo.

```powershell
.\scripts\extract_release.ps1 -DryRun
.\scripts\extract_release.ps1
```

Kalau zip ada di folder lain:

```powershell
.\scripts\extract_release.ps1 -SourceDir "D:\path\ke\zip"
```

Kalau hanya ingin extract tanpa validasi:

```powershell
.\scripts\extract_release.ps1 -SkipVerify
```

Jangan extract ke dalam `data/processed`. Script ini sudah mengarahkan ke root repo
dan akan menolak folder tujuan yang salah.

Struktur yang benar:

```text
msmd-learning\
  data\processed\audio_windows_train.npy
  data\processed\score_crops_train.npy
  data\processed\system_crops_train.npy
  data\processed\error_windows_train.npy
```

Struktur yang salah:

```text
msmd-learning\data\processed\data\processed\audio_windows_train.npy
```

## 6. Install dependency

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install nbformat nbclient jupyter
```

Pasang PyTorch sesuai mesin:

```powershell
python -m pip install torch torchvision
```

Ikuti instruksi resmi PyTorch jika butuh versi CUDA tertentu:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 7. Verifikasi

```powershell
python scripts\run_preprocessing.py --verify-only
```

Harus muncul:

```json
"ok": true
```

dan:

```text
Validation passed
```

Jangan jalankan:

```powershell
python scripts\run_preprocessing.py --stage all
```

Itu membutuhkan dataset mentah dan akan menulis ulang artefak.

## 8. Cek QA visual

Buka:

```text
reports/qa_v2/
```

File penting:

- `01_notehead_page_overlay.png`: overlay notehead di halaman.
- `02_notehead_crops.png`: contoh crop notehead.
- `03_audio_windows.png`: spectrogram dan onset.
- `04_task1_system_overlay.png`: system positif/negatif di halaman.
- `05_task1_system_crops.png`: kandidat Task 1.
- `06_task2_class_grid.png`: clean/wrong_pitch/delete/insert.
- `07_task2_diff_examples.png`: difference map Task 2.
- `qa_summary.json`: ringkasan check.
- `trace_samples.json`: trace 3 sampel raw ke artifact.

QA visual ini sudah diperiksa. Kalau ada yang aneh di lingkungan baru, laporkan
sebelum training.

## 9. Skema data untuk training

### Core

| File | Isi |
|---|---|
| `score_crops_{split}.npy` | `uint8 [N,200,160,1]`, crop gambar mentah |
| `audio_windows_{split}.npy` | `float16 [N,42,92]`, sudah normalized |
| `noteheads_{split}.parquet` | metadata crop + `crop_row` |
| `windows_{split}.parquet` | metadata window + `window_row` |
| `pairs_note_{split}.parquet` | pair note-level |

### Task 1

| File | Isi |
|---|---|
| `score_pages_{split}.npy` | `uint8 [N,256,256,1]` |
| `system_crops_{split}.npy` | `uint8 [N,128,512,1]` |
| `pages_{split}.parquet` | metadata halaman |
| `systems_{split}.parquet` | metadata system + bbox + `crop_row` |
| `notehead_systems_{split}.parquet` | assignment notehead ke system |
| `pairs_system_{split}.parquet` | 5 kandidat per query |

### Task 2

| File | Isi |
|---|---|
| `error_windows_{split}.npy` | `float16 [N,42,92]` |
| `task2_windows_{split}.parquet` | metadata varian + `class_id` |
| `task2_class_map.json` | mapping kelas |
| `templates_task2.npz` | hanya untuk generasi, bukan training |

## 10. Normalisasi

- `score_crops`: `(pixel / 255 - 0.8936307) / 0.2651336`.
- `system_crops`: `(pixel / 255 - 0.9099208) / 0.2053268`.
- `score_pages`: `(pixel / 255 - 0.9429144) / 0.1269404`.
- `audio_windows`: sudah normalized; jangan normalisasi ulang.
- `error_windows`: sudah normalized; jangan normalisasi ulang.

Gunakan `norm_stats_note.json` dan `norm_stats_task1.json` sebagai acuan angka.

## 11. Loader Task 1

```python
from pathlib import Path
import numpy as np
import pandas as pd

PROC = Path("data/processed")
split = "train"

audio = np.load(PROC / f"audio_windows_{split}.npy", mmap_mode="r")
systems = np.load(PROC / f"system_crops_{split}.npy", mmap_mode="r")
pairs = pd.read_parquet(PROC / f"pairs_system_{split}.parquet")

a = audio[pairs["window_row"].to_numpy()]
s = systems[pairs["candidate_crop_row"].to_numpy()]
y = pairs["label"].to_numpy()
```

Aturan:

- 5 baris per `query_id`: 1 positif dan 4 negatif.
- `label=1` adalah system yang cocok.
- `audio_windows` sudah normalized.
- `system_crops` masih `uint8` mentah; normalisasi dengan
  `norm_stats_task1.json`:
  - page mean/std `0.9429144 / 0.1269404`,
  - system mean/std `0.9099208 / 0.2053268`.
- Jangan split ulang secara acak; gunakan split yang tersedia.
- Untuk evaluasi retrieval, ranking kandidat per `query_id`.

## 12. Loader Task 2

```python
from pathlib import Path
import numpy as np
import pandas as pd

PROC = Path("data/processed")
split = "train"

errors = np.load(PROC / f"error_windows_{split}.npy", mmap_mode="r")
meta = pd.read_parquet(PROC / f"task2_windows_{split}.parquet")

x = errors[meta["error_row"].to_numpy()]
y = meta["class_id"].to_numpy()
```

Aturan:

- `class_id`: `0=clean`, `1=wrong_pitch`, `2=delete`, `3=insert`.
- Setiap source window punya 4 varian.
- `error_windows` sudah normalized.
- Jangan split baris secara acak; gunakan split piece yang sudah ada.
- `templates_task2.npz` tidak perlu untuk training classifier.

## 13. Training Task 1 (C1-C4)

Notebook: `notebooks/05_task1_experiments.ipynb`.

1. Buka notebook dari root repo (atau folder `notebooks/`).
2. Jalankan sel import, lalu sel konfigurasi.
3. Set parameter di sel `VARIANT`:

   ```python
   VARIANT = "C1"  # C1 | C2 | C3 | C4
   SEED = 42
   OVERWRITE = False
   RUN_SUFFIX = ""  # mis. "-gpu" untuk run GPU tanpa menimpa hasil lama
   ```

4. Jalankan semua sel sampai selesai. Notebook menulis:
   - `reports/experiments/T1-<VARIANT>_seed<SEED>/`
   - `checkpoints/T1-<VARIANT>_seed<SEED>/best.pt`

**Wajib jalankan C1 lebih dulu.** Checkpoint `T1-C1_seed42/best.pt` adalah
backbone untuk semua eksperimen Task 2. C2-C4 opsional untuk perbandingan.

Catatan:

- Default notebook memakai CPU agar hasil Gate A reproducible (±28 menit C1).
- Untuk GPU, set `device="cuda"` di `BASE_CONFIG` dan `RUN_SUFFIX="-gpu"`.
- Jangan ubah CCA (`alpha=0.05`, `warmup_steps=200`, `r1=r2=rT=1e-3`); notebook
  punya assertion untuk ini.

## 14. Training Task 2 (C1-C4)

Prasyarat: `checkpoints/T1-C1_seed42/best.pt` sudah ada.

### Cara cepat (satu perintah)

```powershell
python scripts\run_task2_configs.py
```

Runner menjalankan C1, C2, C3, C4 berurutan:

- `C1` memakai ulang `checkpoints/T2-baseline_seed42/best.pt` bila ada; kalau
  tidak ada, C1 dilatih ulang dari backbone Task 1.
- `C2` frozen encoder, `C3` basic fusion, `C4` pitch-holdout.
- Log per config dan notebook hasil eksekusi ditulis ke `logs/training/`.

Opsi berguna:

```powershell
# Hanya sebagian config
python scripts\run_task2_configs.py --configs C2 C3 C4

# Paksa retrain C1 (tidak memakai baseline lama)
python scripts\run_task2_configs.py --configs C1 --no-reuse-c1

# Smoke test kecil sebelum sweep penuh
python scripts\run_task2_configs.py --configs C4 --mode smoke

# Lihat rencana tanpa menjalankan
python scripts\run_task2_configs.py --dry-run

# Ganti nama kernel Jupyter bila bukan python311
python scripts\run_task2_configs.py --kernel python3
```

Mode:

- `full` (default): pertahankan run yang sudah ada; error bila output sudah ada.
- `overwrite`: latih ulang dan timpa output.
- `smoke`: `fast_dev`, menimpa output, untuk cek pipeline.

### Cara manual (lewat notebook)

Buka `notebooks/06_task2_experiments.ipynb`, set sel parameter:

```python
CONFIG_ID = "C1"  # C1 | C2 | C3 | C4
SEED = 42
FAST_DEV = False
OVERWRITE = False
REUSE_C1 = True   # C1 saja; set False untuk retrain
```

Jalankan sel pipeline C1-C4 (jangan jalankan sel "GPU Training Inline" kecuali
memang ingin eksperimen tambahan). Ulangi untuk setiap `CONFIG_ID`.

Estimasi waktu (GPU, data pilot):

| Config | Estimasi |
|---|---:|
| T2-C1 (retrain) | ±15-25 menit |
| T2-C2 | ±15 menit |
| T2-C3 | ±20 menit |
| T2-C4 | ±20-30 menit |

## 15. Daftar checkpoint dan output

Checkpoint yang dibuat (semua di `checkpoints/`, tidak masuk Git):

| Checkpoint | Dibuat oleh | Wajib? |
|---|---|---|
| `T1-C1_seed42/best.pt` | Notebook 05, `VARIANT="C1"` | **Ya** (backbone Task 2) |
| `T1-C2_seed42/best.pt` … `T1-C4_seed42/best.pt` | Notebook 05, C2-C4 | Opsional |
| `T2-C1_seed42/best.pt` | Runner tanpa baseline, atau notebook 06 `REUSE_C1=False` | Ya untuk C1 retrain |
| `T2-C2_seed42/best.pt` … `T2-C4_seed42/best.pt` | Runner / notebook 06 | Ya untuk C2-C4 |
| `T2-baseline_seed42/best.pt` | Baseline Task 2 (opsional, untuk reuse C1) | Opsional |

Output evaluasi:

| Item | Path |
|---|---|
| Metrik Task 1 | `reports/experiments/T1-C*_seed42/metrics.json` |
| Metrik Task 2 | `reports/experiments/T2-C*_seed42/metrics.json` |
| Perbandingan Task 1 | `reports/experiments/task1_comparison.md` |
| Perbandingan Task 2 | `reports/experiments/task2_config_comparison.md` |
| Laporan gabungan | `reports/experiments/EXPERIMENT_REPORT.md` |

## 16. Urutan eksekusi end-to-end

Ringkasan dari clone sampai hasil:

1. Clone repo dan checkout branch yang memuat notebook 05/06 + runner.
2. Download empat zip Release (atau terima `dist/`).
3. Extract ke root repo, lalu `python scripts\run_preprocessing.py --verify-only`.
4. Install `requirements.txt`, `nbformat`, `nbclient`, `jupyter`, dan PyTorch.
5. Jalankan notebook 05 dengan `VARIANT="C1"`, `SEED=42` → checkpoint Task 1.
6. (Opsional) Jalankan notebook 05 untuk C2, C3, C4.
7. Jalankan `python scripts\run_task2_configs.py` → T2-C1..C4 + perbandingan.
8. Buka `reports/experiments/EXPERIMENT_REPORT.md` dan
   `task2_config_comparison.md` untuk menulis laporan.
9. Tulis batasan pilot (bagian 17) di laporan akhir.

## 17. Batasan yang harus ditulis di laporan

- Pilot 25 piece, 24 usable; test hanya 3 piece.
- Hasil belum bisa diklaim untuk seluruh MSMD 697 piece.
- Task 1 hanya level system, bukan bar.
- Task 2 memakai error sintetis, bukan label human.
- Tidak ada audio mentah; hanya spektrogram dan MIDI.
- `delete` bisa halus secara energi.
- `insert` bisa menambah pitch yang sudah ada.
- `norm_stats_note.json` punya field legacy `segment_frames=100`; artifact window
  sekarang 42 frame. Field itu tidak dipakai loader.
- Semua hasil acuan memakai satu seed (42); variansi antar-seed belum diukur.

## 18. Troubleshooting

### `audio_windows_train.npy` tidak ditemukan

Zip belum diekstrak ke root repo, atau ekstraksi terjadi di folder yang salah.

### `Validation failed`

```powershell
python scripts\run_preprocessing.py --verify-only
```

Pastikan semua zip diekstrak dan tidak ada file yang terpotong.

### Runner gagal karena kernel tidak ditemukan

Cek kernel yang tersedia:

```powershell
jupyter kernelspec list
```

Jalankan ulang dengan nama kernel yang benar:

```powershell
python scripts\run_task2_configs.py --kernel <nama-kernel>
```

### `FileNotFoundError: ...T1-C1_seed42/best.pt`

Backbone Task 1 belum dibuat. Jalankan notebook 05 dengan `VARIANT="C1"`
terlebih dahulu (bagian 13).

### `RuntimeError: Run T2-C* sudah ada`

Output run sudah ada. Pakai `--mode overwrite` untuk menimpa, atau ganti seed.

### GPU tidak terdeteksi

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

Kalau `False`, pakai CPU atau environment Colab/Kaggle.

### Training lambat

- Gunakan model lebih kecil.
- Kurangi `num_workers`.
- Pastikan memakai `mmap_mode="r"` dan tidak menyalin seluruh tensor ke RAM.

### Hasil terlalu bagus

Curigai overfit atau leakage. Cek:

- split tidak diubah,
- test tidak dipakai untuk tuning,
- tidak ada performance dari piece yang sama di dua split.

## 19. Checklist teman

- [ ] Clone branch yang memuat notebook 05/06 dan `scripts/run_task2_configs.py`.
- [ ] Download empat zip Release atau terima folder `dist/`.
- [ ] Extract ke root repo.
- [ ] `Test-Path data\processed\audio_windows_train.npy` bernilai `True`.
- [ ] Install `requirements.txt`, `nbformat`, `nbclient`, `jupyter`, PyTorch.
- [ ] `python scripts\run_preprocessing.py --verify-only` → `ok: true`.
- [ ] Buka `reports/qa_v2/`.
- [ ] Jalankan notebook 05 `VARIANT="C1"` → `checkpoints/T1-C1_seed42/best.pt`.
- [ ] (Opsional) Jalankan notebook 05 untuk C2-C4.
- [ ] Jalankan `python scripts\run_task2_configs.py`.
- [ ] Cek `reports/experiments/task2_config_comparison.md` dan `EXPERIMENT_REPORT.md`.
- [ ] Jangan commit `.npy`/`.npz`/`checkpoints/`.
- [ ] Tulis batasan pilot 25 piece di laporan.

## 20. Dokumen acuan

- `reports/experiments/EXPERIMENT_REPORT.md`
- `reports/experiments/FULL_CONFIG_TASK1_TASK2.md`
- `reports/experiments/RENCANA_TASK1_TASK2.md`
- `reports/preprocessing_report_current.html`
- `reports/PREPROCESSING_SUMMARY.md`
- `reports/qa_v2/qa_summary.json`
- `reports/qa_v2/trace_samples.json`
- `reports/validation_preprocessing.json`
- `data/processed/manifest_preprocessing.json`
- `data/processed/SHA256SUMS.txt`
- `notebooks/05_task1_experiments.ipynb`
- `notebooks/06_task2_experiments.ipynb`
- `scripts/run_task2_configs.py`

Dokumen/HTML lama sudah dihapus dan diarsipkan di branch `01-preprocessing`.
Jangan dipakai sebagai acuan current.
