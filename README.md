# MSMD - Audio-Sheet Music Matching

Repo eksperimen **MSMD** (mencocokkan gambar partitur dengan audio piano) pada dataset
MSMD augmented v1.1 (no-audio). Repo memuat pipeline preprocessing (`src/msmd_preprocess`,
`scripts/`), artefak kecil di `data/processed/`, laporan & hasil eksperimen full dataset
di `reports/`, demo deployment lokal/Azure di `deploy/`, serta notebook final
**self-contained** di `notebook/`.

| Task | Input | Output |
|---|---|---|
| **Task 1** | window audio + halaman partitur | lokasi **system** partitur yang cocok |
| **Task 2** | window audio | klasifikasi 4 kelas: **clean, wrong_pitch, delete, insert** |

## Notebook final (self-contained)

| Notebook | Platform | Isi |
|---|---|---|
| [`notebook/00_Prepro_full.ipynb`](notebook/00_Prepro_full.ipynb) | Kaggle | Preprocessing dataset penuh (core → task1 → task2), validasi, lalu publish ke Hugging Face. |
| [`notebook/01_task1_full.ipynb`](notebook/01_task1_full.ipynb) | Colab | Training/evaluasi Task 1 (C1-C4): lokalisasi system partitur. |
| [`notebook/02_task2_full.ipynb`](notebook/02_task2_full.ipynb) | Colab | Training/evaluasi Task 2 (C1-C4): klasifikasi clean / wrong_pitch / delete / insert. |
| [`notebook/03_end_to_end_full_revisi.ipynb`](notebook/03_end_to_end_full_revisi.ipynb) | Colab | End-to-end full dataset: Drive raw → preprocessing → Task 1 (C1-C4) → Task 2 (C1-C4), termasuk resume training. |

- Dataset processed: <https://huggingface.co/datasets/LoisRyannareta/msmd-proc-full-v2>
- Output training/checkpoint: <https://drive.google.com/drive/folders/1QyUzkydXNkCz_m4GurkjuET6clygdviu>

## Hasil terbaik (full dataset, ringkas)

| Task | Konfigurasi | Metrik utama (test) |
|---|---|---|
| Task 1 | **C3** (hard negative mining) | full-collection R@1 **38.27%**, MRR **51.86%**, 5-candidate R@1 **79.71%** |
| Task 2 | **C4** (pitch_holdout) | accuracy **99.96%**, macro-F1 **99.96%**, ECE **0.0001** |

Label Task 2 bersifat **sintetis**, jadi angka tinggi tersebut berlaku sebagai
*synthetic benchmark*, bukan klaim deteksi kesalahan musisi nyata.

## How to deploy dan requirements

Checkpoint model (`training_outputs/checkpoints_full/*/best.pt`) dan bundel demo
(`deploy/assets/demo`, `deploy/assets/pages`) **tidak masuk Git**. Sediakan artefak
tersebut dari Drive/arsip terpisah atau bangun ulang sesuai `deploy/README.md`
sebelum menjalankan demo.

**Requirements lokal (tanpa Docker):**

```powershell
python -m venv .venv-deploy
.\.venv-deploy\Scripts\python.exe -m pip install --upgrade pip
.\.venv-deploy\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv-deploy\Scripts\pip install -r requirements-deploy.txt
```

`requirements-deploy.txt` berisi torch, numpy, pandas, pyarrow, Pillow, PyYAML,
fastapi, dan uvicorn.

**Jalankan lokal:**

```powershell
.\run_deploy.bat
# alternatif manual
.\.venv-deploy\Scripts\python.exe -m uvicorn deploy.app.main:app --host 127.0.0.1 --port 8000
# atau dengan Docker (requirements dipasang otomatis oleh Dockerfile)
docker compose up --build
```

Buka `http://localhost:8000`.

**Deploy ke Azure Container Apps:** ikuti [`deploy/azure/README.md`](deploy/azure/README.md):
build/push image GHCR, `az deployment group create` dengan `deploy/azure/main.bicep`,
verifikasi HTTPS, dan kontrol biaya (`minReplicas=0`, `maxReplicas=1`,
`1.0 vCPU / 2.0 GiB`).

## Dokumentasi

- [`reports/experiments_full/V2_RESULTS.md`](reports/experiments_full/V2_RESULTS.md) - hasil lengkap Task 1 & Task 2 pada full dataset.
- [`reports/experiments_full/README.md`](reports/experiments_full/README.md) - isi artefak dan cara regenerate hasil full dataset.
- [`reports/Deployment.md`](reports/Deployment.md) - dokumentasi deployment demo (termasuk Azure Container Apps).
- [`deploy/README.md`](deploy/README.md) - cara menjalankan demo deployment lokal.
- [`deploy/azure/README.md`](deploy/azure/README.md) - panduan build dan deploy ke Azure Container Apps.

## Menjalankan

**End-to-end (full dataset)** - buka
[`notebook/03_end_to_end_full_revisi.ipynb`](notebook/03_end_to_end_full_revisi.ipynb)
di Colab. Notebook ini menjalankan preprocessing dari raw Drive, lalu training dan
evaluasi Task 1 dan Task 2.

**Preprocessing** - buka [`notebook/00_Prepro_full.ipynb`](notebook/00_Prepro_full.ipynb) di Kaggle
(Internet ON, secret `HF_TOKEN`), atau dari dataset mentah:

```powershell
python scripts\run_preprocessing.py --stage all
python scripts\run_preprocessing.py --verify-only
```

**Training** - buka [`notebook/01_task1_full.ipynb`](notebook/01_task1_full.ipynb) dan
[`notebook/02_task2_full.ipynb`](notebook/02_task2_full.ipynb) di Colab (GPU), atau gunakan
[`notebook/03_end_to_end_full_revisi.ipynb`](notebook/03_end_to_end_full_revisi.ipynb).

**Demo deployment** - lihat [`deploy/README.md`](deploy/README.md) dan
[`deploy/azure/README.md`](deploy/azure/README.md). Untuk lokal:

```powershell
.\run_deploy.bat
# atau
docker compose up --build
```

## Struktur repo

```text
notebook/            # notebook final self-contained (00 prepro, 01/02 training, 03 end-to-end revisi)
deploy/              # demo lokal (FastAPI + UI), inference, dan deploy/azure/
src/                 # msmd_preprocess, msmd_models
scripts/             # preprocessing, training, evaluasi, plotting
configs/             # konfigurasi preprocessing
data/                # subset, split, dan artefak kecil di data/processed
reports/             # Deployment.md, deployment_azure.png, experiments_full/
```

## Branch

- `main`: stable.
- `dev`: integrasi.
- `feature/*`: branch kerja.
- `01-preprocessing`: arsip pipeline lama; **tidak dihapus**.

Alur: branch kerja → `dev` → `main`.
