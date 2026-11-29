# MSMD — Audio-Sheet Music Matching (Clean `dev`)

Repo bersih untuk eksperimen MSMD (Audio-Sheet Music Matching). Seluruh kode final
ada di folder [`collab/`](collab/) sebagai notebook **self-contained** untuk Google
Colab (tidak membutuhkan `scripts/`, `src/`, atau `configs/` dari repo).

| Notebook | Isi |
|---|---|
| [`collab/ml-prepro.ipynb`](collab/ml-prepro.ipynb) | Preprocessing dataset penuh (core → task1 → task2) lalu publish dataset processed. |
| [`collab/01_task1_full_gpu_colab_huggingface.ipynb`](collab/01_task1_full_gpu_colab_huggingface.ipynb) | Training/evaluasi Task 1 (C1–C4): lokalisasi system partitur. |
| [`collab/02_task2_full_gpu_colab_huggingface.ipynb`](collab/02_task2_full_gpu_colab_huggingface.ipynb) | Training/evaluasi Task 2 (C1–C4): klasifikasi clean / wrong_pitch / delete / insert. |
| [`collab/FINAL_TASK1_RERUN_PLAN.md`](collab/FINAL_TASK1_RERUN_PLAN.md) | Rencana eksekusi Task 1 & Task 2. |

## Task

| Task | Input | Output |
|---|---|---|
| **Task 1** | window audio + halaman partitur | lokasi **system** partitur yang cocok |
| **Task 2** | window audio | 4 kelas: **clean, wrong_pitch, delete, insert** |

## Menjalankan di Colab

Urutan: **`ml-prepro` → `01_task1` → `02_task2`**.

1. Buka notebook di Google Colab (GPU).
2. `drive.mount("/content/drive")` (sudah ada di sel awal) dan login HuggingFace
   bila diminta (`huggingface_hub`).
3. Jalankan sel setup → download/preprocessing dataset → training → evaluasi.
4. Output training ditulis ke Google Drive:
   - `reports/experiments_full/…`
   - `checkpoints_full/…`
   - dataset processed dipublish lewat HuggingFace (lihat sel publish di `ml-prepro`).

Dependensi Python: lihat [`requirements-colab.txt`](requirements-colab.txt)
(`huggingface_hub`, `numpy`, `pandas`, `PyYAML`, `torch`). `google.colab` sudah
tersedia bawaan di Colab.

## Catatan

- Notebook `collab/` bersifat self-contained: kode model dan helper disematkan di
  dalam notebook, sehingga branch ini tidak memuat `scripts/`, `src/`, maupun
  artefak besar (`data/`, `dist/`, `checkpoints/`).
- Artefak besar dan hasil training sengaja tidak di-commit (lihat `.gitignore`).
