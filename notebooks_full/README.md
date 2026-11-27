# notebooks_full — Full-dataset training on Kaggle

Pipeline untuk melatih **seluruh dataset** MSMD (raw ±18 GB, 586 piece lengkap
dengan MuNG), bukan subset 25 piece. Dirancang untuk Kaggle: GPU T4 x2, sesi
maksimal 12 jam, dan resume antar-sesi.

Untuk menjalankan sample/eksperimen lama, tetap gunakan `notebooks/05` dan
`notebooks/06`. Folder ini tidak menimpa hasil sample.

## Isi folder

| Notebook | Fungsi |
|---|---|
| `00_preprocess_full.ipynb` | Split 70/15/15, norm stats, preprocessing `core -> task1 -> task2`, verifikasi, publish dataset |
| `01_task1_full_gpu.ipynb` | Task 1 C1-C4 di data penuh, GPU, resume, evaluasi chunked |
| `02_task2_full_gpu.ipynb` | Task 2 C1-C4 di data penuh, GPU, resume, AMP opsional |

Script pendukung (di root repo):

| File | Fungsi |
|---|---|
| `scripts/build_splits.py` | Membuat `data/*_full.csv` dari inventory, group per `composer__opus` |
| `scripts/compute_norm_stats.py` | Menghitung ulang `spec_mean/spec_std` dari train penuh |
| `scripts/fulltrain_utils.py` | Resolver path/device, resume, evaluasi retrieval chunked |
| `configs/preprocess_kaggle.yaml` | Path dan opsi preprocessing untuk Kaggle |

## Prasyarat Kaggle

Notebook `00`/`01`/`02` bersifat **self-contained**: kode preprocessing dan
training sudah ditanam di cell pertama (payload base64). Jadi **cukup upload
raw dataset**; tidak perlu dataset kode `msmd-code`.

1. Upload raw dataset sebagai Kaggle Dataset, mis. `msmd-uploud`
   (folder yang langsung berisi `<piece>/scores` dan `<piece>/performances`).
2. (Opsional, untuk publish) set secret `KAGGLE_USERNAME` dan `KAGGLE_KEY`.
3. Tiap notebook: accelerator **GPU T4 x2**; `00` butuh **Internet ON**
   (install paket yang kurang + publish dataset).

`00` mempublish hasil preprocessing sebagai dataset `msmd-proc-full`; `01`
mempublish checkpoint Task 1 C1 sebagai `msmd-t1-full`. Notebook training
tinggal attach `msmd-proc-full` (dan `msmd-t1-full` untuk `02`).

Raw dataset dideteksi otomatis dari `MSMD_RAW`, `configs/preprocess_kaggle.yaml`,
`/kaggle/input/msmd-aug-v1-1-no-audio`, dan path dataset Kaggle
`/kaggle/input/datasets/*/*/*`. Set `MSMD_RAW` bila deteksi gagal.

Payload ditanam oleh `scripts/embed_notebook_code.py`. Jalankan ulang skrip itu
setiap kali `scripts/`, `src/`, atau `configs/` berubah:

```bash
python scripts/embed_notebook_code.py
```

## Variabel environment

| Variabel | Default | Fungsi |
|---|---|---|
| `MSMD_WORK` | `/kaggle/working/msmd-learning` | Lokasi ekstrak payload kode |
| `MSMD_RAW` | auto-detect | Folder yang langsung berisi `<piece>/` |
| `MSMD_DATA` | `/kaggle/input/msmd-proc-full/processed` | Artefak hasil preprocessing |
| `MSMD_OUT` | `/kaggle/working` | Tempat `reports/experiments_full` dan `checkpoints_full` |
| `MSMD_PUBLISH_MODE` | `zip` | `--dir-mode` untuk `kaggle datasets create` |
| `MSMD_REBUILD_INVENTORY` | `1` | `0` = pakai inventory yang ada |

`MSMD_CODE`/`MSMD_ROOT` tidak lagi diperlukan karena kode sudah ditanam.

## Alur

### 1. `00_preprocess_full`

- Mengekstrak payload kode ke `/kaggle/working/msmd-learning` (agar writable).
- Auto-detect folder raw; tulis `configs/preprocess_kaggle.local.yaml` (di-ignore).
- `build_splits.py`: 70/15/15 per `work_group`, tanpa leakage.
- `compute_norm_stats.py`: statistik audio dari **train saja**.
- Preprocessing menulis ke `/kaggle/tmp/processed_full` (scratch, ±40-60 GB).
- `--verify-only` lalu `build_manifest.py`.
- Publish menjadi Dataset `msmd-proc-full` (butuh ruang ekstra untuk arsip upload).

Jika publish gagal karena disk, jalankan notebook training di sesi yang sama
dengan `MSMD_DATA=/kaggle/tmp/msmd-proc-full/processed` (atau
`/kaggle/tmp/processed_full` sebelum dipindah).

### 2. `01_task1_full_gpu`

- Set `VARIANT` (`C1`..`C4`); **jalankan C1 dulu**.
- `MAX_EPOCHS_THIS_SESSION` membatasi epoch per sesi.
- `RESUME=True` melanjutkan dari `last.pt`.
- `VAL_EVAL_MAX` membatasi query validasi per epoch (0 = penuh, lebih lambat).
- Output: `reports/experiments_full/T1-<variant>_seed42-full/` dan
  `checkpoints_full/T1-<variant>_seed42-full/`.
- Setelah evaluasi, C1 dipublish sebagai Dataset `msmd-t1-full` (butuh secrets).

### 3. `02_task2_full_gpu`

- Set `CONFIG_ID` (`C1`..`C4`).
- Backbone diambil dari `checkpoints_full/T1-C1_seed42-full/best.pt`
  (atau dataset `msmd-t1-full`).
- `REUSE_C1=False` (baseline subset tidak dipakai).
- `USE_AMP` opsional; resume sama seperti Task 1.
- Output: `reports/experiments_full/T2-<config>_seed42-full/`.

## Catatan dan batasan

- **Kuota**: preprocessing ±2-3 jam; training data penuh bisa melebihi 12 jam per
  konfigurasi, jadi resume per sesi adalah default.
- **Disk**: Kaggle menyediakan 20 GB `/kaggle/working` + scratch `/kaggle/tmp`
  (±60-90 GB, tidak disimpan). `NpyAppendWriter` sudah diperbaiki agar menulis
  `.npy` dengan kebutuhan disk ~1x (bukan 2x).
- **Evaluasi**: Task 1 memakai retrieval chunked (tanpa matriks `N x N`).
  Metrik identifikasi dan per-piece ikut dihitung.
- **Normalisasi**: `norm_stats` dihitung ulang dari train penuh, sehingga angka
  tidak sebanding langsung dengan run subset.
- **`eval_perfs_per_note: 2`** membatasi performance val/test per piece agar
  artefak tidak meledak; set `0` untuk memakai semua performance.
- Full run end-to-end pertama kali harus divalidasi lewat `--verify-only` di `00`.
