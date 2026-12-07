# Task 2 - Perbandingan 4 Konfigurasi (seed 42)

Dokumen ini membandingkan empat konfigurasi Task 2 pada test set yang sama.

- Seed: `42`; satu seed (eksploratif).
- T2-C1 memakai checkpoint `T2-baseline_seed42` (reuse, tanpa retrain) yang dijalankan di CPU.
- T2-C2, T2-C3, T2-C4 dilatih ulang di GPU (`torch 2.14.1+cu126`) dari backbone `T1-C1_seed42`.
- Label error sintetis; test hanya 3 piece. Angka bukan performa permainan nyata.

## 1. Definisi konfigurasi

| Config | Encoder | Fusion | Data | Fokus |
|---|---|---|---|---|
| T2-C1 | fine-tuned | full 128-d | baseline | baseline pembanding |
| T2-C2 | frozen | full 128-d | baseline | pengaruh fine-tuning |
| T2-C3 | fine-tuned | basic 64-d | baseline | pengaruh fusion |
| T2-C4 | fine-tuned | full 128-d | pitch-holdout | generalisasi interval pitch |

## 2. Hasil full test

| Config | Best epoch | Val macro-F1 | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| T2-C1 | 5 | 97.93 | 99.29 | 99.30 | 99.29 | 99.29 |
| T2-C2 | 7 | 41.68 | 45.47 | 50.10 | 45.47 | 44.45 |
| T2-C3 | 4 | 97.81 | 99.14 | 99.16 | 99.14 | 99.14 |
| T2-C4 | 6 | 98.28 | 99.12 | 99.12 | 99.12 | 99.12 |

### Delta macro-F1 vs C1 (percentage points)

| Config | Full test | Pitch-holdout test |
|---|---:|---:|
| T2-C1 | +0.00 | +0.00 |
| T2-C2 | -54.84 | -58.91 |
| T2-C3 | -0.15 | -0.17 |
| T2-C4 | -0.17 | -0.16 |

## 3. Hasil pitch-holdout test

`wrong_pitch` test hanya interval |pitch_delta| 9-12 (`n=2664`); kelas lain penuh.

| Config | Accuracy | Macro-F1 | wrong_pitch P | wrong_pitch R | wrong_pitch F1 | n |
|---|---:|---:|---:|---:|---:|---:|
| T2-C1 | 99.15 | 99.29 | 100.00 | 99.96 | 99.98 | 26880 |
| T2-C2 | 40.88 | 40.38 | 18.03 | 68.81 | 28.58 | 26880 |
| T2-C3 | 98.98 | 99.12 | 100.00 | 99.70 | 99.85 | 26880 |
| T2-C4 | 98.97 | 99.13 | 99.96 | 99.89 | 99.92 | 26880 |

## 4. Per-class F1 (full test, %)

| Config | correct | wrong_pitch | missing_note | extra_note |
|---|---:|---:|---:|---:|
| T2-C1 | 98.60 | 99.99 | 99.99 | 98.59 |
| T2-C2 | 33.29 | 50.40 | 48.89 | 45.23 |
| T2-C3 | 98.36 | 99.93 | 99.95 | 98.31 |
| T2-C4 | 98.31 | 99.93 | 99.99 | 98.25 |

## 5. Confusion matrix (full test)

Baris = true, kolom = predicted; urutan correct, wrong_pitch, missing_note, extra_note.

**T2-C1**

```
  7997      0      0     75
     0   8071      1      0
     0      0   8072      0
   152      0      0   7920
```

**T2-C2**

```
  2001   1990    200   3881
   187   5526   1001   1358
   324   3974   3054    720
  1436   2368    167   4101
```

**T2-C3**

```
  8044      0      0     28
     1   8061      8      2
     0      0   8072      0
   239      0      0   7833
```

**T2-C4**

```
  7929      0      0    143
     0   8061      1     10
     0      0   8072      0
   129      1      0   7942
```

## 6. Temuan

- **Fine-tuning penting**: C2 (encoder frozen) turun drastis ke 44.45% macro-F1 vs C1 99.29%. Fitur Task 1 yang dibekukan tidak cukup diskriminatif untuk 4 kelas error.
- **Full fusion vs basic fusion**: C3 (99.14%) hampir setara C1 (99.29%), selisih -0.15 pp. Fitur interaksi/diff pada full fusion hanya memberi margin kecil.
- **Generalisasi pitch**: C4 yang tak melihat interval |delta|>8 saat training mencapai 99.12% (full) dan wrong_pitch recall 99.89% (vs C1 99.96% pada interval test). Model tidak bergantung pada besar interval pitch.
- Semua keputusan memakai 1 seed; variansi antar-seed belum diukur.

## 7. Artefak

| Item | Path |
|---|---|
| T2-C1 | `reports/experiments/T2-C1_seed42/` |
| T2-C2 | `reports/experiments/T2-C2_seed42/` |
| T2-C3 | `reports/experiments/T2-C3_seed42/` |
| T2-C4 | `reports/experiments/T2-C4_seed42/` |
| Tabel CSV | `reports/experiments/task2_config_comparison.csv` |
| Figure | `reports/experiments/task2_config_comparison_figures/` |

