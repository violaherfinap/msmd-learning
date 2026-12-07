# MSMD — Audio-Sheet Music Matching (Clean `dev`)

Repo bersih untuk eksperimen MSMD (Audio-Sheet Music Matching). Seluruh kode final
ada di folder [`notebook/`](notebook/) sebagai notebook **self-contained** (tidak
membutuhkan `scripts/`, `src/`, atau `configs/` dari repo). Notebook preprocessing
dijalankan di **Kaggle**, sedangkan Task 1 dan Task 2 dijalankan di **Google Colab**.

| Notebook | Platform | Isi |
|---|---|---|
| [`notebook/00_Prepro_full.ipynb`](notebook/00_Prepro_full.ipynb) | Kaggle | Preprocessing dataset penuh (core → task1 → task2) lalu publish dataset processed ke Hugging Face. |
| [`notebook/01_task1_full.ipynb`](notebook/01_task1_full.ipynb) | Colab | Training/evaluasi Task 1 (C1–C4): lokalisasi system partitur. |
| [`notebook/02_task2_full.ipynb`](notebook/02_task2_full.ipynb) | Colab | Training/evaluasi Task 2 (C1–C4): klasifikasi clean / wrong_pitch / delete / insert. |

## Task

| Task | Input | Output |
|---|---|---|
| **Task 1** | window audio + halaman partitur | lokasi **system** partitur yang cocok |
| **Task 2** | window audio | 4 kelas: **clean, wrong_pitch, delete, insert** |

## Hasil Preprocessing

Notebook `00_Prepro_full` mengubah dataset mentah MSMD menjadi dataset terproses
untuk `core`, **Task 1**, dan **Task 2**, memvalidasinya, lalu mengunggahnya ke
Hugging Face Dataset:

- **Dataset:** https://huggingface.co/datasets/LoisRyannareta/msmd-proc-full-v2
- Semua file berada di folder `processed/` dan dibagi per split `train | val | test`.

### Core (dipakai bersama Task 1 & Task 2)

- `score_crops_{split}.npy` — crop notehead (uint8 grayscale, 255 = putih).
- `audio_windows_{split}.npy` — window spektrogram ternormalisasi (float16, 20 fps).
- `noteheads_{split}.parquet`, `windows_{split}.parquet`,
  `pairs_note_{split}.parquet`, `coverage_{split}.parquet` — metadata dan pasangan.
- `norm_stats.json`, `norm_stats_note.json` — statistik normalisasi (dihitung dari train).

### Hasil preprocessing Task 1 (lokalisasi system partitur)

- `pages_{split}.parquet`, `systems_{split}.parquet`,
  `notehead_systems_{split}.parquet`, `pairs_system_{split}.parquet` — metadata
  halaman, system, penugasan notehead ke system, dan pasangan.
- `score_pages_{split}.npy` — tensor halaman `[N, 256, 256, 1]` uint8.
- `system_crops_{split}.npy` — crop system `[N, 128, 512, 1]` uint8.
- `norm_stats_task1.json`, `preprocess_summary_task1.json` — statistik & ringkasan.
- Setiap query berisi **1 kandidat positif + 4 kandidat negatif** (5 kandidat/query).

### Hasil preprocessing Task 2 (klasifikasi 4 kelas error)

- `task2_windows_{split}.parquet` — metadata window error dan label kelas.
- `error_windows_{split}.npy` — tensor spektrogram error (float16 `[N, 42, 92]`).
- `templates_task2.npz`, `templates_task2.json` — template per kelas untuk sintesis error.
- `task2_class_map.json`, `preprocess_summary_task2.json` — peta kelas & ringkasan.
- Setiap source window dibuat **4 varian**: `clean`, `wrong_pitch`, `delete`, `insert`.

File provenance/validasi juga disertakan: `validation_preprocessing.json`,
`manifest_preprocessing.json`, `SHA256SUMS.txt`, dan `preprocess_config.json`.

## Menjalankan

### 1. Preprocessing (Kaggle)

Buka [`notebook/00_Prepro_full.ipynb`](notebook/00_Prepro_full.ipynb) di **Kaggle**:

1. Attach dataset mentah MSMD.
2. Aktifkan **Internet: ON** dan tambahkan secret `HF_TOKEN` (token Hugging Face
   dengan izin **write**) lewat *Add-ons > Secrets*.
3. Accelerator tidak dibutuhkan (preprocessing berbasis CPU); sediakan scratch
   `~55 GB` atau lebih.
4. Jalankan sampai sel **upload** selesai dalam satu sesi. Dataset processed
   dipublish ke https://huggingface.co/datasets/LoisRyannareta/msmd-proc-full-v2.

### 2. Task 1 & Task 2 (Google Colab)

Buka [`notebook/01_task1_full.ipynb`](notebook/01_task1_full.ipynb) lalu
[`notebook/02_task2_full.ipynb`](notebook/02_task2_full.ipynb) di **Google Colab**:

1. `Runtime → Change runtime type → GPU`.
2. Jalankan sel `drive.mount("/content/drive")` (sudah ada di sel awal).
3. Login HuggingFace (`huggingface_hub`) dengan akun yang punya akses dataset.
4. Notebook mengunduh dataset processed dari `msmd-proc-full-v2`, lalu menjalankan
   training → evaluasi.
5. Output training ditulis ke Google Drive (lihat tautan di bawah).

Dependensi Python: `huggingface_hub`, `numpy`, `pandas`, `PyYAML`, `torch`.
`kaggle_secrets` tersedia di Kaggle dan `google.colab` di Colab.

## Hasil Training

Hasil training/evaluasi Task 1 & Task 2 disimpan di Google Drive:

- **Google Drive:** https://drive.google.com/drive/folders/1QyUzkydXNkCz_m4GurkjuET6clygdviu
- `reports/experiments_full/…` — metrics, history, config, tabel perbandingan.
- `checkpoints_full/…` — checkpoint `best.pt` dan `last.pt`.

## Hasil Terbaik (Best Configuration)

Angka di bawah berasal dari output sel perbandingan di notebook (dataset revision
`0368689e…`).

### Task 1 — Best: C3 (hard negative mining)

Konfigurasi kunci: `mining=hard`, `mining_k=10`, `mining_warmup_epochs=1`,
`use_cca=True`, `embed_dim=32`, `channels=(24, 48, 96, 96)`, `margin=0.7`,
`lr=2e-3`, `batch_size=128`, `epochs=8`, `seed=42`.

| Metrik (test) | Nilai |
|---|---:|
| val MRR | **24.492%** |
| snippet paired A2S R@1 | **10.681%** |
| snippet paired A2S MRR | **21.082%** |
| page-conditioned R@1 | **74.070%** |
| full-collection R@1 | **38.273%** |
| full-collection MRR | **51.864%** |
| 5-candidate R@1 | **79.707%** |

Perbandingan C1–C4 (test, %):

| Config | best epoch | val MRR | snippet R@1 | snippet MRR | page R@1 | full R@1 | full MRR | 5-cand R@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | 7 | 8.354 | 2.283 | 6.417 | 63.520 | 15.418 | 28.346 | 70.528 |
| C2 | 8 | 9.666 | 2.824 | 7.478 | 65.147 | 18.315 | 31.256 | 72.066 |
| **C3** | 8 | **24.492** | **10.681** | **21.082** | **74.070** | **38.273** | **51.864** | **79.707** |
| C4 | 2 | 0.806 | 0.121 | 0.662 | 44.805 | 2.674 | 8.236 | 50.616 |

### Task 2 — Best: C4 (pitch_holdout)

Konfigurasi kunci: `fusion=full`, `freeze_encoders=False`, `data_mode=pitch_holdout`,
`hidden_dim=128`, `dropout=0.2`, `lr_encoder=3e-4`, `lr_head=1e-3`,
`batch_size=256`, backbone **T1-C1 V2** (`best.pt`, epoch 7). Best epoch 7.

| Metrik (test, n=470608) | Nilai |
|---|---:|
| accuracy | **99.963%** |
| macro-F1 | **99.963%** |
| top-2 accuracy | **99.999%** |
| ECE | **0.0001** |
| macro AUC (OvR) | **1.0000** |
| pitch-holdout macro-F1 | **99.963%** |

Perbandingan C1–C4 (test, %):

| Config | best epoch | val macro-F1 | full acc | full macro-F1 | top-2 | ECE | AUC | pitch macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **C4** | 7 | 99.967 | **99.963** | **99.963** | 99.999 | 0.0001 | 1.0000 | **99.963** |
| C1 | 7 | 99.973 | 99.962 | 99.962 | 100.000 | 0.0002 | 1.0000 | 99.962 |
| C3 | 6 | 99.961 | 99.950 | 99.950 | 100.000 | 0.0001 | 1.0000 | 99.949 |
| C2 | 7 | 45.290 | 45.832 | 44.882 | 73.898 | 0.0696 | 0.7327 | 42.031 |

> **Catatan:** label Task 2 bersifat **sintetis**, sehingga hasil sangat tinggi ini
> valid sebagai *synthetic benchmark*, bukan klaim deteksi kesalahan musisi nyata.

## Catatan

- Notebook `notebook/` bersifat self-contained: kode model dan helper disematkan di
  dalam notebook, sehingga branch ini tidak memuat `scripts/`, `src/`, maupun
  artefak besar (`data/`, `dist/`, `checkpoints/`).
- Artefak besar dan hasil training sengaja tidak di-commit (lihat `.gitignore`).
