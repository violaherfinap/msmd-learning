# Rencana Awal Task 1 & Task 2 di Colab

**Status:** siap dieksekusi  
**Tujuan:** membandingkan 4 konfigurasi (C1–C4) dengan batasan Colab.  
**Keputusan utama:** Task 1 memakai hasil `-full` yang sudah ada; Task 2 dijalankan C1–C4 dengan backbone Task 1 C1.

## 1. Task 1 — memakai hasil `-full` yang sudah ada

Task 1 **tidak dilatih ulang**. Hasil C1–C4 yang sudah ada di Google Drive dipakai sebagai dasar perbandingan.

Notebook dikembalikan ke setting awal:

| Parameter | Nilai |
|---|---:|
| `RUN_SUFFIX` | `-full` |
| `batch_size` | `128` |
| `epochs` | `8` |
| `early_stop_patience` | `3` |
| `MAX_EPOCHS_THIS_SESSION` | `8` |
| `VAL_EVAL_MAX` | `20000` |
| CCA `alpha` / `warmup` | `0.05` / `200` |
| Scheduler patience | `2` |
| `VARIANTS_TO_RUN` | `C2, C3, C4` (C1 sudah selesai) |
| `SKIP_COMPLETED` | `True` |

Alur Task 1:
1. C1 sudah selesai; tidak perlu dijalankan lagi.
2. Runner C2–C4 memakai `SKIP_COMPLETED=True`, sehingga run yang sudah ada dilewati.
3. Hasil yang dipakai: `reports/experiments_full/T1-C*_seed42-full/` dan `checkpoints_full/T1-C*_seed42-full/`.

## 2. Task 2 — C1–C4 di Colab

Task 2 dijalankan untuk membandingkan empat konfigurasi T2-C1 sampai T2-C4.

| Parameter | Nilai |
|---|---:|
| `CONFIG_ID` | `C1`, lalu `C2`, `C3`, `C4` |
| `TASK1_VARIANT` | `C1` |
| Backbone | `T1-C1_seed42-full/best.pt` |
| `RUN_SUFFIX` | `-full` |
| `batch_size` | `256` |
| `epochs` | `8` |
| `early_stop_patience` | `3` |
| `MAX_EPOCHS_THIS_SESSION` | `8` |
| `USE_AMP` | `True` |
| `RESUME` / `OVERWRITE` | `True` / `False` |

Cara menjalankan:
1. Jalankan setup, download dataset, dan validasi.
2. Set `CONFIG_ID="C1"`, jalankan training + evaluasi.
3. Ulangi untuk `C2`, `C3`, `C4` dengan mengganti `CONFIG_ID`.
4. Output: `reports/experiments_full/T2-C*_seed42-full/` dan `checkpoints_full/T2-C*_seed42-full/`.

## 3. Perubahan notebook

**Task 1:** `collab/01_task1_full_gpu_colab_huggingface.ipynb`

| Cell | Nilai |
|---|---|
| 15 | `batch_size=128`, `epochs=8`, `early_stop_patience=3`, `MAX_EPOCHS_THIS_SESSION=8`, `VAL_EVAL_MAX=20000`, `RUN_SUFFIX="-full"` |
| 19 | Scheduler `patience=2` |
| 31 | `VARIANTS_TO_RUN=["C2","C3","C4"]`, `SKIP_COMPLETED=True`, setting sama dengan cell 15 |
| 34 | Scheduler `patience=2` |

**Task 2:** `collab/02_task2_full_gpu_colab_huggingface.ipynb`

| Cell | Nilai |
|---|---|
| 0 | Backbone `T1-C1_seed42-full/best.pt` |
| 14 | `_run_name = f"T1-{TASK1_VARIANT}_seed{SEED}-full"` |

## 4. Alasan keputusan

- Batasan utama adalah waktu/compute Colab, sehingga 8 epoch dan patience 3 dipakai kembali.
- Hasil Task 1 `-full` C1–C4 sudah tersedia; tidak perlu mengulang training.
- Task 2 membutuhkan backbone C1; konfigurasi T2-C1 sampai T2-C4 sudah disiapkan sejak awal.
- Dengan begitu, perbandingan 4 konfigurasi tetap bisa dilakukan tanpa menambah beban training Task 1.

## 5. Estimasi waktu

- Task 1: tidak ada training baru; hanya membaca/menjalankan ulang evaluasi jika diperlukan.
- Task 2: 8 epoch per konfigurasi, patience 3; jalankan C1–C4 secara berurutan.
- Pantau `history.csv`; berhenti otomatis jika tidak ada perbaikan selama 3 epoch.

## 6. Checklist

- [x] Task 1 memakai hasil `-full` yang sudah ada
- [x] Notebook Task 1 dikembalikan ke 8 epoch / patience 3 / batch 128
- [x] Task 2 memakai backbone `T1-C1_seed42-full`
- [x] Task 2 dijalankan untuk C1–C4
- [x] Dokumentasi diperbarui ke rencana awal
