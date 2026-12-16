# Hasil eksperimen full dataset (v2)

Folder ini berisi artefak ringkas dan figure dari run **full dataset** (586 piece,
dataset revision `0368689`, model v2).

## Skala

| Run | Skala | Contoh C3 val MRR |
|---|---|---:|
| full (folder ini) | full 586 piece | 24,492% |
| sample (arsip terpisah, tidak disertakan) | 25 piece (24 usable) | 2,264% |

Angka pada folder ini adalah hasil full dataset; jangan mencampur dengan hasil
sample 25 piece.

## Isi

- `T1-C*_seed42-full/`: `history.csv`, `config.json`, `figures/training_curves.png`
- `T2-C*_seed42-full/`: `history.csv`, `config.json`, `confusion_test_full.csv`,
  `confusion_test_pitch.csv`, `figures/training_curves.png`, `figures/confusion_*.png`
- `comparison_task1.csv` / `.md`, `comparison_task2_full.csv` / `.md`,
  `best_task2_config.md` / `.json`
- `V2_RESULTS.md`: tabel hasil + confusion matrix + catatan
- `figures/`: ringkasan, perbandingan, grid confusion

## Catatan

- Full run memakai **batch size 128** (config sample memakai 100).
- C3 memakai hard-negative mining setelah 1 epoch warmup. Loss epoch 2 melonjak
  karena objektifnya berubah, bukan karena divergensi.
- C4 Task 1 berhenti di epoch 5 (best epoch 2); C4 Task 2 best epoch 7.
- Label Task 2 sintetis, sehingga angka ~99,96% adalah plafon benchmark.

## Regenerate

```powershell
python scripts\plot_v2_results.py --source "<path>\experiments_full"
```

`--source` hanya diperlukan saat pertama kali menyalin data. Setelah folder ini
lengkap, cukup `python scripts\plot_v2_results.py`. Alternatif: set environment
`MSMD_FULL_SOURCE` ke folder sumber.
