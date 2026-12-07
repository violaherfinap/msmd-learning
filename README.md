# MSMD — Audio-Sheet Music Matching

Repo eksperimen **MSMD** (mencocokkan gambar partitur dengan audio piano) pada dataset
MSMD augmented v1.1 (no-audio). Repo memuat pipeline preprocessing (`src/msmd_preprocess`,
`scripts/`), artefak kecil di `data/processed/`, laporan & hasil eksperimen di `reports/`,
demo deployment lokal di `deploy/`, serta notebook final **self-contained** di `notebook/`.

| Task | Input | Output |
|---|---|---|
| **Task 1** | window audio + halaman partitur | lokasi **system** partitur yang cocok |
| **Task 2** | window audio | klasifikasi 4 kelas: **clean, wrong_pitch, delete, insert** |

## Notebook final (self-contained)

| Notebook | Platform | Isi |
|---|---|---|
| [`notebook/00_Prepro_full.ipynb`](notebook/00_Prepro_full.ipynb) | Kaggle | Preprocessing dataset penuh (core → task1 → task2), validasi, lalu publish ke Hugging Face. |
| [`notebook/01_task1_full.ipynb`](notebook/01_task1_full.ipynb) | Colab | Training/evaluasi Task 1 (C1–C4): lokalisasi system partitur. |
| [`notebook/02_task2_full.ipynb`](notebook/02_task2_full.ipynb) | Colab | Training/evaluasi Task 2 (C1–C4): klasifikasi clean / wrong_pitch / delete / insert. |

- Dataset processed: <https://huggingface.co/datasets/LoisRyannareta/msmd-proc-full-v2>
- Output training/checkpoint: <https://drive.google.com/drive/folders/1QyUzkydXNkCz_m4GurkjuET6clygdviu>

## Hasil terbaik (ringkas)

| Task | Konfigurasi | Metrik utama (test) |
|---|---|---|
| Task 1 | **C3** (hard negative mining) | full-collection R@1 **38.27%**, MRR **51.86%**, 5-candidate R@1 **79.71%** |
| Task 2 | **C4** (pitch_holdout) | accuracy **99.96%**, macro-F1 **99.96%**, ECE **0.0001** |

Label Task 2 bersifat **sintetis**, jadi angka tinggi tersebut berlaku sebagai
*synthetic benchmark*, bukan klaim deteksi kesalahan musisi nyata.

## Dokumentasi

- [`reports/PREPROCESSING_SUMMARY.md`](reports/PREPROCESSING_SUMMARY.md) — ringkasan preprocessing core, Task 1, Task 2, validasi, dan artefak.
- [`reports/experiments/EXPERIMENT_REPORT.md`](reports/experiments/EXPERIMENT_REPORT.md) — hasil eksperimen Task 1 & Task 2.
- [`reports/experiments/FULL_CONFIG_TASK1_TASK2.md`](reports/experiments/FULL_CONFIG_TASK1_TASK2.md) — konfigurasi lengkap semua varian.
- [`reports/HANDOFF_TEMAN.md`](reports/HANDOFF_TEMAN.md) — panduan end-to-end: artefak, loader, training.
- [`reports/preprocessing_report_current.html`](reports/preprocessing_report_current.html) — laporan HTML self-contained.
- [`deploy/README.md`](deploy/README.md) — cara menjalankan demo deployment.

## Menjalankan

**Preprocessing** — buka [`notebook/00_Prepro_full.ipynb`](notebook/00_Prepro_full.ipynb) di Kaggle
(Internet ON, secret `HF_TOKEN`, scratch ±55 GB), atau dari dataset mentah:

```powershell
python scripts\run_preprocessing.py --stage all
python scripts\run_preprocessing.py --verify-only
```

**Training** — buka [`notebook/01_task1_full.ipynb`](notebook/01_task1_full.ipynb) lalu
[`notebook/02_task2_full.ipynb`](notebook/02_task2_full.ipynb) di Colab (GPU), atau jalankan
`notebooks/05_task1_experiments.ipynb` + `notebooks/06_task2_experiments.ipynb` /
`python scripts\run_task2_configs.py`.

**Demo deployment** — lihat [`deploy/README.md`](deploy/README.md):

```powershell
.\run_deploy.bat
# atau
docker compose up --build
```

## Struktur repo

```text
notebook/            # notebook final self-contained (00 prepro, 01 task1, 02 task2)
notebooks/           # notebook eksperimen (03-06)
notebooks_full/      # alur Kaggle untuk full dataset
deploy/              # demo lokal (FastAPI + UI) dan inference
src/                 # msmd_preprocess, msmd_models
scripts/             # preprocessing, training, evaluasi, QA
configs/             # konfigurasi preprocessing
data/                # subset, split, dan artefak kecil di data/processed
reports/             # laporan, figur, hasil eksperimen
```

## Branch

- `main`: stable.
- `dev`: integrasi.
- `feature/*`: branch kerja.
- `01-preprocessing`: arsip pipeline lama; **tidak dihapus**.

Alur: branch kerja → `dev` → `main`.
